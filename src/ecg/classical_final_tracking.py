"""Log the saved frozen DS2 evaluation and calibration reports to MLflow."""

import json
import os
from hashlib import sha256

import mlflow
import yaml
from mlflow.tracking import MlflowClient

from .classical_final import file_sha256
from .data.beat_dataset import PROJECT_ROOT

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_ID = "1"
STAGE = "frozen_ds2"
TEST_SETS = ("ds2", "ds2_subject_disjoint")


def final_metrics(scores, calibration) -> dict:
    """Prepare MLflow metrics for both test populations."""
    metrics = {}
    for subset in TEST_SETS:
        result = scores[subset]
        reliability = calibration[subset]
        for key in ("beats", "accuracy", "macro_f1"):
            metrics[f"{subset}_{key}"] = result[key]
        for key in ("ece", "log_loss", "mean_confidence", "confidence_gap"):
            metrics[f"{subset}_{key}"] = reliability[key]

        by_class = {
            **result["per_class"],
            "Q": {**result["q"], "support": result["q"]["actual_count"]},
        }
        for label, measures in by_class.items():
            for key, name in (
                ("precision", "precision"),
                ("recall", "recall"),
                ("f1-score", "f1"),
                ("support", "support"),
            ):
                if measures[key] is not None:
                    metrics[f"{subset}_{name}_{label}"] = measures[key]
        metrics[f"{subset}_predicted_count_Q"] = result["q"]["predicted_count"]
    return metrics


def main() -> None:
    root = PROJECT_ROOT
    frozen_path = root / "configs" / "baseline-frozen.yaml"
    frozen = yaml.safe_load(frozen_path.read_text(encoding="utf-8"))
    baseline_dir = root / "reports" / "baseline"
    evaluation_path = baseline_dir / "final-ds2.json"
    calibration_path = baseline_dir / "final-ds2-calibration.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    config_hash = file_sha256(frozen_path)
    if (
        evaluation["frozen_config_sha256"] != config_hash
        or calibration["frozen_config_sha256"] != config_hash
    ):
        raise ValueError("The reports must match the frozen baseline configuration.")
    if (
        evaluation["subject_disjoint_excluded_records"]
        != calibration["subject_disjoint_excluded_records"]
    ):
        raise ValueError(
            "The evaluation and calibration reports use different DS2 sensitivity subsets."
        )

    record_report = baseline_dir / "final-ds2-by-record.csv"
    top_label_plot = root / "reports" / "figures" / "ds2_calibration.png"
    class_plot = root / "reports" / "figures" / "ds2_class_calibration.png"
    report_hashes = [
        file_sha256(path)
        for path in (
            evaluation_path,
            calibration_path,
            record_report,
            top_label_plot,
            class_plot,
        )
    ]
    report_id = sha256("".join(report_hashes).encode()).hexdigest()

    # The runner prints run IDs in plain text for redirected Windows consoles.
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    experiment = client.get_experiment(EXPERIMENT_ID)
    if experiment.lifecycle_stage != "active":
        raise ValueError(f"Experiment {EXPERIMENT_ID} must be active.")

    for name, model_params in frozen["models"].items():
        tags = {
            "stage": STAGE,
            "model_key": name,
            "freeze_tag": evaluation["freeze_tag"],
            "report_fingerprint": report_id,
        }
        finished = client.search_runs(
            [EXPERIMENT_ID],
            filter_string=(
                f"tags.stage = '{STAGE}' AND tags.model_key = '{name}' "
                f"AND tags.report_fingerprint = '{report_id}' AND attributes.status = 'FINISHED'"
            ),
            max_results=1,
        )
        if finished:
            print(f"Already logged {name} in run {finished[0].info.run_id}", flush=True)
            continue

        scores = evaluation["models"][name]
        diagnostics = {
            subset: calibration[subset]["models"][name] for subset in TEST_SETS
        }
        details = {
            "model": name,
            "freeze_tag": evaluation["freeze_tag"],
            "class_labels": evaluation["class_labels"],
            "macro_f1_labels": evaluation["macro_f1_labels"],
            "subject_disjoint_excluded_records": evaluation[
                "subject_disjoint_excluded_records"
            ],
            "scores": scores,
            "calibration": diagnostics,
        }
        with mlflow.start_run(
            experiment_id=EXPERIMENT_ID, run_name=f"{name}_final_ds2", tags=tags
        ) as run:
            mlflow.log_params(
                {
                    **model_params,
                    "feature_count": len(frozen["feature_columns"]),
                    "score_labels": " ".join(evaluation["macro_f1_labels"]),
                    "excluded_sensitivity_records": " ".join(
                        evaluation["subject_disjoint_excluded_records"]
                    ),
                }
            )
            mlflow.log_metrics(final_metrics(scores, diagnostics))
            mlflow.log_dict(details, "ds2-report.json")
            mlflow.log_artifact(str(record_report))
            mlflow.log_artifact(str(top_label_plot))
            if name == calibration["class_reliability_model"]:
                mlflow.log_artifact(str(class_plot))
        print(
            f"Logged {name} in experiment {EXPERIMENT_ID}, run {run.info.run_id}",
            flush=True,
        )


if __name__ == "__main__":
    main()
