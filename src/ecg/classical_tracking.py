"""Track one grouped-CV run per tuned classical model in local MLflow."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from .classical_baseline import build_classical_pipelines
from .classical_cv import (
    cv_report_row,
    load_grouped_training_data,
    make_grouped_folds,
    score_pipeline,
)
from .classical_tuning import load_grid_winners
from .data.beat_dataset import PROJECT_ROOT
from .evaluate import TUNING_LABELS

EXPERIMENT_NAME = "ecg-classical-baselines"
TRACKING_DIR = PROJECT_ROOT / "mlruns"
TRACKING_URI = f"sqlite:///{(TRACKING_DIR / 'tracking.db').as_posix()}"


def main() -> None:
    report_dir = PROJECT_ROOT / "reports" / "baseline"
    winners = load_grid_winners(report_dir / "grid-search.csv")
    pipelines = build_classical_pipelines()
    score_labels = " ".join(TUNING_LABELS)

    train, patients, labels = load_grouped_training_data()
    X = train.drop(columns=["label", "record_id", "sample_index", "split"])
    y = train["label"]
    folds = make_grouped_folds(X, y, patients)

    TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else mlflow.create_experiment(
            EXPERIMENT_NAME, artifact_location=(TRACKING_DIR / "artifacts").as_uri()
        )
    )
    rows = []
    for name, pipeline in pipelines.items():
        winner = winners[name]
        pipeline.set_params(**json.loads(winner["params"]))
        with mlflow.start_run(experiment_id=experiment_id, run_name=name) as run:
            mlflow.log_params(pipeline.named_steps["model"].get_params(deep=False))
            mlflow.log_params(
                {
                    "feature_set": "all_features",
                    "cv_folds": len(folds),
                    "score_labels": score_labels,
                }
            )
            summary, predictions, _ = score_pipeline(
                name, pipeline, X, y, labels, folds
            )
            context = {
                "model": name,
                "params": winner["params"],
                "feature_set": "all_features",
                "feature_count": X.shape[1],
                "score_labels": score_labels,
                "mlflow_run_id": run.info.run_id,
            }
            run_rows = [
                cv_report_row(
                    context,
                    metrics["fold"],
                    summary,
                    metrics,
                    y.iloc[held],
                    predictions[held],
                )
                for metrics, (_, held) in zip(
                    summary["fold_metrics"], folds, strict=True
                )
            ]
            pooled = cv_report_row(
                context, "pooled", summary, summary["pooled"], y, predictions
            )
            run_rows.append(pooled)
            mlflow.log_metrics(
                {
                    "mean_fold_macro_f1": summary["mean_fold_macro_f1"],
                    "std_fold_macro_f1": summary["std_fold_macro_f1"],
                    "pooled_macro_f1": pooled["macro_f1"],
                    "pooled_accuracy": pooled["accuracy"],
                    **{
                        f"support_{label}": pooled[f"{label}_support"]
                        for label in labels
                    },
                    **{
                        f"recall_{label}": pooled[f"{label}_recall"]
                        for label in labels
                        if pooled[f"{label}_recall"] is not None
                    },
                }
            )
            mlflow.log_dict({"run": context, "scores": summary}, "cv-report.json")
            rows.extend(run_rows)
            print(f"Logged {name} to MLflow run {run.info.run_id}", flush=True)

    report = report_dir / "tuned-cv.csv"
    with TemporaryDirectory(dir=report_dir) as directory:
        staged = Path(directory) / report.name
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(report)
    print(f"Saved {report.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
