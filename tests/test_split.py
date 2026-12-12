from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import yaml

from ecg.data.split import PRIMARY_SPLITS, SENSITIVITY_SPLIT, beat_masks, record_splits


@pytest.fixture
def config():
    path = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_record_splits_are_disjoint(config):
    groups = record_splits(config)

    for left, right in combinations(PRIMARY_SPLITS, 2):
        assert set(groups[left]).isdisjoint(groups[right])
    assert set(groups["train"]) | set(groups["validation"]) == set(
        config["splits"]["ds1"]
    )
    assert set(groups["validation"]) == {"124", "205", "207", "223"}
    assert groups["test"] == tuple(config["splits"]["ds2"])


def test_excluded_records_appear_nowhere(config):
    excluded = set(config["splits"]["excluded"])
    assert all(excluded.isdisjoint(ids) for ids in record_splits(config).values())
    config["splits"]["ds2"].append("102")
    with pytest.raises(ValueError, match="Excluded records assigned to a split: 102"):
        record_splits(config)


def test_beat_masks_assign_each_row_to_its_record_split(config):
    groups = record_splits(config)
    ids = np.repeat(sorted(config["splits"]["ds1"] + config["splits"]["ds2"]), 2)
    masks = beat_masks(ids, groups)

    np.testing.assert_array_equal(
        np.count_nonzero([masks[g] for g in PRIMARY_SPLITS], axis=0), 1
    )
    for group, mask in masks.items():
        assert set(ids[mask]) == set(groups[group])
    with pytest.raises(ValueError, match="exactly one primary split: 102"):
        beat_masks(np.array(["101", "102"]), groups)


def test_patient_overlap_is_exactly_the_benchmark_exception(config):
    groups = record_splits(config)
    patient_ids = config["record_to_patient"]
    assert patient_ids["201"] == patient_ids["202"]
    assert "201" in groups["train"]
    assert "202" in groups["test"]
    assert set(groups["test"]) - set(groups[SENSITIVITY_SPLIT]) == {"202"}

    development_people = {
        patient_ids.get(record_id, record_id)
        for record_id in groups["train"] + groups["validation"]
    }
    test_people = {
        patient_ids.get(record_id, record_id) for record_id in groups[SENSITIVITY_SPLIT]
    }
    assert development_people.isdisjoint(test_people)


@pytest.mark.parametrize("record_id, patient_id", [("202", "202"), ("100", "101")])
def test_rejects_patient_overlaps_that_differ_from_the_exception(
    config, record_id, patient_id
):
    config["record_to_patient"][record_id] = patient_id
    with pytest.raises(
        ValueError, match="Patient overlaps differ from the benchmark exception"
    ):
        record_splits(config)
