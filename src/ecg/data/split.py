"""Build the Day 4 record splits, beat masks, and class-count report."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

PRIMARY_SPLITS = ("train", "validation", "test")
SENSITIVITY_SPLIT = "test_subject_disjoint"


def record_splits(config: dict) -> dict[str, tuple[str, ...]]:
    """Return the three primary splits and the subject-disjoint test subset."""
    settings = config["splits"]
    ds1 = set(settings["ds1"])
    validation = set(settings["validation"])
    if not validation <= ds1:
        raise ValueError(
            f"Validation IDs outside DS1: {', '.join(sorted(validation - ds1))}"
        )

    groups = {
        "train": tuple(
            record_id for record_id in settings["ds1"] if record_id not in validation
        ),
        "validation": tuple(settings["validation"]),
        "test": tuple(settings["ds2"]),
    }
    assigned = Counter(record_id for group in groups.values() for record_id in group)
    duplicates = sorted(record_id for record_id, count in assigned.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate record assignment: {', '.join(duplicates)}")
    if len(ds1) != len(settings["ds1"]):
        raise ValueError("Duplicate record ID in DS1")
    excluded = sorted(assigned.keys() & set(settings["excluded"]))
    if excluded:
        raise ValueError(f"Excluded records assigned to a split: {', '.join(excluded)}")

    patients = defaultdict(lambda: defaultdict(list))
    record_to_patient = config["record_to_patient"]
    for group, record_ids in groups.items():
        for record_id in record_ids:
            patient = record_to_patient.get(record_id, record_id)
            patients[patient][group].append(record_id)

    overlaps = {
        patient: {
            group: sorted(record_ids) for group, record_ids in memberships.items()
        }
        for patient, memberships in patients.items()
        if len(memberships) > 1
    }
    expected = config["benchmark_patient_overlaps"]
    if overlaps != expected:
        raise ValueError(
            f"Patient overlaps differ from the benchmark exception: {overlaps!r}"
        )

    overlapping_test_ids = {
        record_id
        for memberships in overlaps.values()
        for record_id in memberships.get("test", ())
    }
    groups[SENSITIVITY_SPLIT] = tuple(
        record_id
        for record_id in groups["test"]
        if record_id not in overlapping_test_ids
    )
    return groups


def beat_masks(
    record_ids: NDArray[np.str_], groups: dict[str, tuple[str, ...]]
) -> dict[str, NDArray[np.bool_]]:
    """Select beat rows by their recording and check primary split coverage."""
    masks = {group: np.isin(record_ids, ids) for group, ids in groups.items()}
    membership_count = np.count_nonzero(
        [masks[group] for group in PRIMARY_SPLITS], axis=0
    )
    unassigned = np.unique(record_ids[membership_count != 1])
    if unassigned.size:
        raise ValueError(
            f"Records must belong to exactly one primary split: {', '.join(unassigned)}"
        )
    return masks


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    config_path = project_root / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    groups = record_splits(config)
    archive = project_root / "data" / "processed" / "beats.npz"
    with np.load(archive, allow_pickle=False) as beats:
        record_ids = beats["record_ids"]
        classes = beats["classes"]

    expected_ids = set().union(*(groups[group] for group in PRIMARY_SPLITS))
    missing_ids = expected_ids - set(record_ids)
    if missing_ids:
        raise ValueError(
            f"Configured records missing from beats.npz: {', '.join(sorted(missing_ids))}"
        )
    masks = beat_masks(record_ids, groups)
    report = project_root / "reports" / "split_class_counts.csv"
    labels = dict.fromkeys(config["symbol_to_aami"].values())
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "class", "count", "percentage"])
        for group, mask in masks.items():
            counts = Counter(classes[mask])
            total = mask.sum()
            print(f"{group}: {len(groups[group])} records, {total:,} beats")
            for label in labels:
                percentage = 100 * counts[label] / total if total else 0.0
                writer.writerow([group, label, counts[label], f"{percentage:.6f}"])
    print(f"Saved {report.relative_to(project_root)}")


if __name__ == "__main__":
    main()
