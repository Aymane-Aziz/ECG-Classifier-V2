"""Score the classical pipelines on shared patient-grouped training folds."""

import json
from pathlib import Path
from statistics import mean, pstdev
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from .classical_baseline import build_classical_pipelines
from .data.beat_dataset import PROJECT_ROOT
from .data.split import record_splits
from .evaluate import TUNING_LABELS, evaluate_tuning_predictions


def make_grouped_folds(X, y, groups):
    """Materialize one shared split and verify patient and row coverage."""
    folds = list(StratifiedGroupKFold(n_splits=5).split(X, y, groups=groups))
    held_out_count = np.zeros(len(y), dtype=int)
    for number, (fit_idx, held_idx) in enumerate(folds, start=1):
        if set(groups.iloc[fit_idx]) & set(groups.iloc[held_idx]):
            raise ValueError(f"Patient overlap in fold {number}.")
        held_out_count[held_idx] += 1
    if not np.all(held_out_count == 1):
        raise ValueError("Expected each training beat in exactly one held-out fold.")
    return folds


def score_pipeline(name, pipeline, X, y, labels, folds):
    """Fit a fresh pipeline per fold and collect metrics and predictions."""
    predictions = np.empty_like(y.to_numpy(dtype=str))
    probabilities = pd.DataFrame(0.0, index=range(len(y)), columns=labels)
    fold_metrics = []
    for number, (fit_idx, held_idx) in enumerate(folds, start=1):
        fitted = clone(pipeline).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        held = X.iloc[held_idx]
        predictions[held_idx] = fitted.predict(held)
        probabilities.loc[held_idx, fitted.classes_] = fitted.predict_proba(held)
        metrics = evaluate_tuning_predictions(
            y.iloc[held_idx], predictions[held_idx], labels
        )
        fold_metrics.append({"fold": number, **metrics})
        print(f"{name} fold {number}: macro-F1={metrics['macro_f1']:.4f}", flush=True)

    summary = summarize_cv_scores(y, predictions, labels, fold_metrics)
    print(f"{name} pooled: macro-F1={summary['pooled']['macro_f1']:.4f}", flush=True)
    return summary, predictions, probabilities


def summarize_cv_scores(y, predictions, labels, fold_metrics):
    macro_f1 = [metrics["macro_f1"] for metrics in fold_metrics]
    return {
        "pooled": evaluate_tuning_predictions(y, predictions, labels),
        "mean_fold_macro_f1": mean(macro_f1),
        "std_fold_macro_f1": pstdev(macro_f1),
        "fold_metrics": fold_metrics,
    }


def cv_report_row(run, fold, summary, metrics, y_true, predictions):
    """Keep each recall next to its class support, including the separate Q metrics."""
    pooled = fold == "pooled"
    row = {
        **run,
        "fold": fold,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "mean_fold_macro_f1": summary["mean_fold_macro_f1"] if pooled else None,
        "std_fold_macro_f1": summary["std_fold_macro_f1"] if pooled else None,
        "S_correct": int(np.count_nonzero((y_true == "S") & (predictions == "S"))),
    }
    for label, scores in metrics["per_class"].items():
        row[f"{label}_precision"] = scores["precision"]
        row[f"{label}_recall"] = scores["recall"]
        row[f"{label}_f1"] = scores["f1-score"]
        row[f"{label}_support"] = int(scores["support"])
    q = metrics["q"]
    row.update(
        {
            "Q_precision": q["precision"],
            "Q_recall": q["recall"],
            "Q_f1": q["f1-score"],
            "Q_support": q["actual_count"],
            "Q_predicted_count": q["predicted_count"],
            "Q_predicted_as": json.dumps(q["true_q_predicted_as"]),
            "Q_predicted_from": json.dumps(q["predicted_q_from"]),
        }
    )
    return row


def load_grouped_training_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    config_path = PROJECT_ROOT / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    labels = list(dict.fromkeys(config["symbol_to_aami"].values()))
    train = pd.read_parquet(
        PROJECT_ROOT / "data" / "processed" / "features.parquet",
        engine="pyarrow",
        filters=[("split", "==", "train")],
    ).reset_index(drop=True)
    if set(train["record_id"]) != set(record_splits(config)["train"]):
        raise ValueError(
            "Feature table training records differ from the configured training split."
        )

    groups = train["record_id"].replace(config["record_to_patient"])
    return train, groups, labels


def main() -> None:
    root = PROJECT_ROOT
    processed = root / "data" / "processed"
    train, groups, labels = load_grouped_training_data()
    X = train.drop(columns=["label", "record_id", "sample_index", "split"])
    y = train["label"]
    folds = make_grouped_folds(X, y, groups)

    fold_numbers = np.empty(len(train), dtype=int)
    fold_details = []
    for number, (fit_idx, held_idx) in enumerate(folds, start=1):
        fold_numbers[held_idx] = number
        fold_details.append(
            {
                "fold": number,
                "held_out_records": sorted(train["record_id"].iloc[held_idx].unique()),
                "train_support": y.iloc[fit_idx]
                .value_counts()
                .reindex(labels, fill_value=0)
                .to_dict(),
                "held_out_support": y.iloc[held_idx]
                .value_counts()
                .reindex(labels, fill_value=0)
                .to_dict(),
            }
        )

    models = {}
    oof_tables = []
    for name, pipeline in build_classical_pipelines().items():
        summary, predictions, probabilities = score_pipeline(
            name, pipeline, X, y, labels, folds
        )
        models[name] = summary
        identities = train[["record_id", "sample_index", "label"]].assign(
            model=name, fold=fold_numbers, prediction=predictions
        )
        oof_tables.append(
            pd.concat([identities, probabilities.add_prefix("probability_")], axis=1)
        )

    report = root / "reports" / "baseline-cv-tuning.json"
    oof_path = processed / "baseline_oof.parquet"
    with TemporaryDirectory(dir=processed) as directory:
        staged_oof = Path(directory) / oof_path.name
        staged_report = Path(directory) / report.name
        pd.concat(oof_tables, ignore_index=True).to_parquet(
            staged_oof, engine="pyarrow", index=False
        )
        staged_report.write_text(
            json.dumps(
                {
                    "split": "train",
                    "score_labels": TUNING_LABELS,
                    "folds": fold_details,
                    "models": models,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        staged_oof.replace(oof_path)
        staged_report.replace(report)
    print(f"Saved {report.relative_to(root)} and {oof_path.relative_to(root)}")


if __name__ == "__main__":
    main()
