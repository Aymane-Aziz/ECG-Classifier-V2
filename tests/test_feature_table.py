from dataclasses import replace

import numpy as np
import pandas as pd

from ecg.data.beat_dataset import BeatSplit
from ecg.feature_table import build_feature_table


def test_feature_table_aligns_features_with_original_beat_rows():
    beats = np.zeros((3, 200))
    beats[:, 90] = [2, 1, -3]
    batch = BeatSplit(
        split="train",
        beats=beats,
        labels=np.array(["S", "N", "V"]),
        record_ids=np.array(["101", "101", "101"]),
        sample_indices=np.array([360, 0, 1080]),
    )
    table = build_feature_table(batch, anchor_index=90, sampling_rate_hz=360)

    assert table.shape == (3, 44)
    assert table[["split", "label", "record_id", "sample_index"]].values.tolist() == [
        ["train", "S", "101", 360],
        ["train", "N", "101", 0],
        ["train", "V", "101", 1080],
    ]
    np.testing.assert_allclose(table["rr_pre"], [1, np.nan, 2])
    np.testing.assert_allclose(table["rr_local_avg"], [np.nan, np.nan, 1])
    np.testing.assert_array_equal(table["morph_r_amplitude"], [2, 1, -3])


def test_features_are_independent_of_other_recordings():
    batch = BeatSplit(
        split="train",
        beats=np.arange(1, 9)[:, None] * np.linspace(-1, 1, 200),
        labels=np.array(["N", "V", "S", "N", "N", "F", "S", "V"]),
        record_ids=np.array(["101", "202"] * 4),
        sample_indices=np.array([0, 0, 360, 90, 1080, 180, 2160, 450]),
    )
    combined = build_feature_table(batch, anchor_index=90, sampling_rate_hz=360)

    for record_id in ("101", "202"):
        keep = batch.record_ids == record_id
        single = replace(
            batch,
            beats=batch.beats[keep],
            labels=batch.labels[keep],
            record_ids=batch.record_ids[keep],
            sample_indices=batch.sample_indices[keep],
        )
        alone = build_feature_table(single, anchor_index=90, sampling_rate_hz=360)
        from_combined = combined.loc[keep].reset_index(drop=True)
        pd.testing.assert_frame_equal(alone, from_combined, check_exact=True)
