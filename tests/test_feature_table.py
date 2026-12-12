import numpy as np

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
