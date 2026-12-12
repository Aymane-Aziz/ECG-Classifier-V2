"""Compare beat-level and patient-level cross-validation on DS1."""

import csv
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ecg.data.split import beat_masks, record_splits
from ecg.evaluate import evaluate_predictions


def score_rows(y_true, y_pred, labels, **context):
    metrics = evaluate_predictions(y_true, y_pred, labels)
    return [
        {
            **context,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "class": label,
            **metrics["per_class"][label],
        }
        for label in labels
    ]


def run_cv(setup, seed, folds, X, y, record_ids, patients, labels, forest):
    predictions = np.empty_like(y)
    held_out_count = np.zeros(len(y), dtype=int)
    rows = []
    for fold, (train, held_out) in enumerate(folds, start=1):
        overlap = len(set(patients[train]) & set(patients[held_out]))
        if setup == "patient_grouped" and overlap:
            raise ValueError(f"Fold {fold} has {overlap} overlapping patients")

        model = RandomForestClassifier(**forest)
        model.fit(X[train], y[train])
        predictions[held_out] = model.predict(X[held_out])
        held_out_count[held_out] += 1

        fold_rows = score_rows(
            y[held_out],
            predictions[held_out],
            labels,
            setup=setup,
            split_seed=seed,
            fold=fold,
            train_beats=len(train),
            held_out_beats=len(held_out),
            held_out_records=" ".join(np.unique(record_ids[held_out])),
            overlapping_patients=overlap,
        )
        train_labels, train_counts = np.unique(y[train], return_counts=True)
        train_support = dict(zip(train_labels, train_counts))
        for row in fold_rows:
            row["train_class_support"] = train_support.get(row["class"], 0)
        rows.extend(fold_rows)
        print(
            f"{setup} seed={seed} fold={fold}: macro-F1={fold_rows[0]['macro_f1']:.4f}",
            flush=True,
        )

    if not np.all(held_out_count == 1):
        raise ValueError("Every DS1 beat must be held out once per CV run")
    pooled_rows = score_rows(
        y,
        predictions,
        labels,
        setup=setup,
        split_seed=seed,
        fold="pooled",
        train_beats=None,
        held_out_beats=len(y),
        held_out_records=None,
        overlapping_patients=None,
        train_class_support=None,
    )
    print(
        f"{setup} seed={seed}: pooled macro-F1={pooled_rows[0]['macro_f1']:.4f}",
        flush=True,
    )
    return rows + pooled_rows


def main():
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    experiment = yaml.safe_load(
        (root / "configs/leakage.yaml").read_text(encoding="utf-8")
    )
    groups = record_splits(config)
    with np.load(root / "data/processed/beats.npz", allow_pickle=False) as archive:
        all_record_ids = archive["record_ids"]
        masks = beat_masks(all_record_ids, groups)
        ds1_mask = masks["train"] | masks["validation"]
        X = archive["waveforms"][ds1_mask]
        y = archive["classes"][ds1_mask]
        record_ids = all_record_ids[ds1_mask]

    if set(record_ids) != set(config["splits"]["ds1"]):
        raise ValueError("Beat archive does not cover all configured DS1 records")
    aliases = config["record_to_patient"]
    patients = np.asarray([aliases.get(record, record) for record in record_ids])
    labels = tuple(dict.fromkeys(config["symbol_to_aami"].values()))
    n_splits = experiment["folds"]
    forest = experiment["forest"]
    print(f"DS1: {len(np.unique(record_ids))} records, {len(y):,} beats", flush=True)

    rows = []
    for seed in experiment["random_split_seeds"]:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        rows.extend(
            run_cv(
                "random_beat",
                seed,
                splitter.split(X, y),
                X,
                y,
                record_ids,
                patients,
                labels,
                forest,
            )
        )
    splitter = StratifiedGroupKFold(n_splits=n_splits)
    rows.extend(
        run_cv(
            "patient_grouped",
            None,
            splitter.split(X, y, groups=patients),
            X,
            y,
            record_ids,
            patients,
            labels,
            forest,
        )
    )

    report = root / "reports/leakage_results.csv"
    with report.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {report.relative_to(root)}")


if __name__ == "__main__":
    main()
