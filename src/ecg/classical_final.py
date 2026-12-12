"""Evaluate the frozen baseline on DS2 and its patient-disjoint subset."""

import json
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.metrics import confusion_matrix

from .classical_baseline import build_classical_pipelines
from .data.beat_dataset import PROJECT_ROOT
from .data.split import record_splits
from .evaluate import TUNING_LABELS, evaluate_tuning_predictions

BEAT_KEYS = ["split", "record_id", "sample_index", "label"]


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def predict_split(pipeline, name, rows, feature_columns, labels) -> pd.DataFrame:
    """Score once and retain each beat's class probabilities in frozen label order."""
    probabilities = pipeline.predict_proba(rows[feature_columns])
    classes = pipeline.classes_
    if set(classes) != set(labels) or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError(
            f"{name} did not return valid probabilities for the frozen classes."
        )
    scores = pd.DataFrame(probabilities, columns=classes, index=rows.index)
    scores = scores[labels].add_prefix("probability_")
    identities = rows[BEAT_KEYS].assign(
        model=name, prediction=classes[probabilities.argmax(axis=1)]
    )
    return pd.concat([identities, scores], axis=1)


def summarize_split(rows, labels) -> dict:
    actual, predictions = rows["label"], rows["prediction"]
    metrics = evaluate_tuning_predictions(actual, predictions, labels)
    counts = confusion_matrix(actual, predictions, labels=labels)
    row_totals = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(
        counts, row_totals, out=np.zeros_like(counts, dtype=float), where=row_totals > 0
    )
    return {
        "beats": len(rows),
        "records": rows["record_id"].nunique(),
        **metrics,
        "confusion_counts": counts.tolist(),
        "confusion_row_normalized": normalized.tolist(),
    }


def main() -> None:
    root = PROJECT_ROOT
    frozen_path = root / "configs" / "baseline-frozen.yaml"
    frozen = yaml.safe_load(frozen_path.read_text(encoding="utf-8"))
    data_path = root / frozen["data_config"]
    records = record_splits(yaml.safe_load(data_path.read_text(encoding="utf-8")))
    names = frozen["splits"]
    feature_columns = frozen["feature_columns"]
    labels = frozen["scoring"]["class_labels"]
    if (
        tuple(frozen["scoring"]["macro_f1_labels"]) != TUNING_LABELS
        or frozen["scoring"]["separately_reported_class"] != "Q"
    ):
        raise ValueError("The frozen scoring policy differs from the shared evaluator.")
    if sklearn.__version__ != frozen["scikit_learn_version"]:
        raise ValueError(
            "The installed scikit-learn version differs from the frozen recipe."
        )
    if file_sha256(root / frozen["beat_archive"]) != frozen["beat_archive_sha256"]:
        raise ValueError("The beat archive differs from the frozen recipe.")

    feature_path = root / frozen["feature_table"]
    config_hash = file_sha256(frozen_path)
    fingerprint = sha256(
        (config_hash + file_sha256(data_path) + file_sha256(feature_path)).encode()
    ).hexdigest()
    validation_name, test_name = names["validation"], names["benchmark_test"]
    split_names = [names["fit"], validation_name, test_name]
    table = pd.read_parquet(
        feature_path,
        columns=BEAT_KEYS + feature_columns,
        engine="pyarrow",
        filters=[("split", "in", split_names)],
    )
    partitions = {split: table.loc[table["split"] == split] for split in split_names}
    for split, rows in partitions.items():
        if (
            set(rows["record_id"]) != set(records[split])
            or rows.duplicated(["record_id", "sample_index"]).any()
        ):
            raise ValueError(
                f"The feature table has unexpected records or duplicate beats for {split}."
            )

    cache = feature_path.parent / "baseline_final_predictions.parquet"
    if cache.exists():
        predictions = pd.read_parquet(cache, engine="pyarrow")
        if set(predictions["frozen_input_fingerprint"]) != {fingerprint}:
            raise ValueError(
                "Saved final predictions belong to different frozen inputs."
            )
        print(f"Reusing predictions from {cache.relative_to(root)}", flush=True)
    else:
        train = partitions[names["fit"]]
        pipelines = build_classical_pipelines()
        validation_predictions = []
        for name, params in frozen["models"].items():
            pipeline = pipelines[name]
            if pipeline.named_steps["impute"].strategy != frozen["preprocessing"][
                "imputation"
            ] or ("scale" in pipeline.named_steps) != (
                name in frozen["preprocessing"]["scaled_models"]
            ):
                raise ValueError(f"Preprocessing differs from the freeze for {name}.")
            pipeline.set_params(
                **{f"model__{key}": value for key, value in params.items()}
            )
            pipeline.fit(train[feature_columns], train["label"])
            validation = predict_split(
                pipeline, name, partitions[validation_name], feature_columns, labels
            )
            validation_predictions.append(validation)
            accuracy = validation["label"].eq(validation["prediction"]).mean()
            print(f"{name} validation accuracy: {accuracy:.2%}", flush=True)

        test_predictions = []
        for name in frozen["models"]:
            test_predictions.append(
                predict_split(
                    pipelines[name],
                    name,
                    partitions[test_name],
                    feature_columns,
                    labels,
                )
            )
        predictions = pd.concat(
            [*validation_predictions, *test_predictions], ignore_index=True
        )
        predictions["frozen_input_fingerprint"] = fingerprint
        with TemporaryDirectory(dir=cache.parent) as directory:
            staged = Path(directory) / cache.name
            predictions.to_parquet(staged, engine="pyarrow", index=False)
            staged.replace(cache)

    report = {
        "freeze_tag": "baseline-frozen",
        "frozen_config_sha256": config_hash,
        "class_labels": labels,
        "macro_f1_labels": list(TUNING_LABELS),
        "subject_disjoint_excluded_records": sorted(
            set(records[test_name]) - set(records[names["subject_disjoint_test"]])
        ),
        "models": {},
    }
    per_record = []
    for name in frozen["models"]:
        model_rows = predictions.loc[predictions["model"] == name]
        validation = model_rows.loc[model_rows["split"] == validation_name]
        benchmark = model_rows.loc[model_rows["split"] == test_name]
        for split, saved_rows in (
            (validation_name, validation),
            (test_name, benchmark),
        ):
            pd.testing.assert_frame_equal(
                saved_rows[BEAT_KEYS].reset_index(drop=True),
                partitions[split][BEAT_KEYS].reset_index(drop=True),
            )
        sensitivity = benchmark.loc[
            benchmark["record_id"].isin(records[names["subject_disjoint_test"]])
        ]
        report["models"][name] = {
            "validation": summarize_split(validation, labels),
            "ds2": summarize_split(benchmark, labels),
            "ds2_subject_disjoint": summarize_split(sensitivity, labels),
        }
        for record_id, rows in benchmark.groupby("record_id"):
            correct = rows["label"].eq(rows["prediction"])
            ventricular = rows["label"].eq("V")
            per_record.append(
                {
                    "model": name,
                    "record_id": record_id,
                    "beats": len(rows),
                    "accuracy": correct.mean(),
                    "V_support": int(ventricular.sum()),
                    "V_recall": correct[ventricular].mean()
                    if ventricular.any()
                    else None,
                }
            )

    report_dir = root / "reports" / "baseline"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "final-ds2.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(per_record).to_csv(
        report_dir / "final-ds2-by-record.csv", index=False, lineterminator="\n"
    )
    print(f"Saved the final DS2 reports to {report_dir.relative_to(root)}")


if __name__ == "__main__":
    main()
