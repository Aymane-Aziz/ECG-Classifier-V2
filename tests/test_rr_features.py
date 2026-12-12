import numpy as np

from ecg.rr_features import compute_rr_intervals


def test_rr_uses_record_neighbors_and_preserves_input_order():
    records = np.array(["201", "202", "201", "203", "202", "201"])
    samples = np.array([360, 0, 0, 42, 180, 1080])
    features = compute_rr_intervals(records, samples, sampling_rate_hz=360)

    np.testing.assert_allclose(features["rr_pre"], [1, np.nan, np.nan, np.nan, 0.5, 2])
    np.testing.assert_allclose(features["rr_post"], [2, 0.5, 1, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(features["rr_pre_over_post"], [0.5, np.nan, np.nan, np.nan, np.nan, np.nan])
