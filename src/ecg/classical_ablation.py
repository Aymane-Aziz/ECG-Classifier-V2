"""Compare the feature groups with the winning classical model fixed."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .classical_baseline import build_classical_pipelines
from .classical_cv import load_grouped_training_data, make_grouped_folds, score_pipeline
from .data.beat_dataset import PROJECT_ROOT
from .evaluate import TUNING_LABELS


FEATURE_SETS = {
    "rr_only": ("rr_",),
    "morphology_and_wavelets": ("morph_", "wav_"),
    "all_features": ("rr_", "morph_", "wav_"),
}


def report_row(run, fold, summary, metrics, y_true, predictions):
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
    row.update({
        "Q_precision": q["precision"],
        "Q_recall": q["recall"],
        "Q_f1": q["f1-score"],
        "Q_support": q["actual_count"],
        "Q_predicted_count": q["predicted_count"],
        "Q_predicted_as": json.dumps(q["true_q_predicted_as"]),
        "Q_predicted_from": json.dumps(q["predicted_q_from"]),
    })
    return row


def main() -> None:
    report_dir = PROJECT_ROOT / "reports" / "baseline"
    with (report_dir / "grid-search.csv").open(encoding="utf-8", newline="") as stream:
        winner = max(csv.DictReader(stream), key=lambda row: float(row["mean_macro_f1"]))
    score_labels = " ".join(TUNING_LABELS)
    if winner["score_labels"] != score_labels:
        raise ValueError("Grid search must use the current tuning score.")
    pipeline = build_classical_pipelines()[winner["model"]].set_params(**json.loads(winner["params"]))

    train, patients, labels = load_grouped_training_data()
    X = train.drop(columns=["label", "record_id", "sample_index", "split"])
    y = train["label"]
    folds = make_grouped_folds(X, y, patients)
    rows = []
    s_recalls = {}
    print(f"Using {winner['model']} with {winner['params']}", flush=True)
    for name, prefixes in FEATURE_SETS.items():
        columns = [column for column in X if column.startswith(prefixes)]
        run = {
            "feature_set": name,
            "model": winner["model"],
            "params": winner["params"],
            "score_labels": score_labels,
            "feature_count": len(columns),
        }
        summary, predictions, _ = score_pipeline(name, pipeline, X[columns], y, labels, folds)
        for metrics, (_, held) in zip(summary["fold_metrics"], folds, strict=True):
            rows.append(report_row(run, metrics["fold"], summary, metrics, y.iloc[held], predictions[held]))
        pooled = report_row(run, "pooled", summary, summary["pooled"], y, predictions)
        rows.append(pooled)
        s_recalls[name] = pooled["S_recall"]
        print(f"{name}: mean macro-F1={summary['mean_fold_macro_f1']:.4f}, "
              f"S recall={pooled['S_recall']:.2%} ({pooled['S_correct']}/{pooled['S_support']})", flush=True)

    report = report_dir / "feature-ablation.csv"
    with TemporaryDirectory(dir=report_dir) as directory:
        staged = Path(directory) / report.name
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(report)
    delta = s_recalls["all_features"] - s_recalls["morphology_and_wavelets"]
    print(f"Adding RR to morphology and wavelets changed S recall by {delta * 100:+.2f} percentage points.")
    print(f"Saved {report.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
