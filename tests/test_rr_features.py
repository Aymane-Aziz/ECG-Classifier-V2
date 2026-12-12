import numpy as np

from ecg.rr_features import compute_rr_intervals


def test_rr_uses_record_neighbors_and_preserves_input_order():
    records = np.array(["201", "202", "201", "203", "202", "201"])
    samples = np.array([360, 0, 0, 42, 180, 1080])
    features = compute_rr_intervals(records, samples, sampling_rate_hz=360)

    np.testing.assert_allclose(features["rr_pre"], [1, np.nan, np.nan, np.nan, 0.5, 2])
    np.testing.assert_allclose(features["rr_post"], [2, 0.5, 1, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(
        features["rr_pre_over_post"], [0.5, np.nan, np.nan, np.nan, np.nan, np.nan]
    )
    np.testing.assert_allclose(
        features["local_avg_rr"], [np.nan, np.nan, np.nan, np.nan, np.nan, 1]
    )


def test_local_rr_uses_at_most_ten_intervals_before_the_current_gap():
    # Consecutive gaps are 1, 2, ..., 12 seconds.
    samples = np.r_[0, np.cumsum(np.arange(1, 13) * 360)]
    features = compute_rr_intervals(np.repeat("201", len(samples)), samples, 360)

    np.testing.assert_allclose(features["local_avg_rr"].iloc[:3], [np.nan, np.nan, 1])
    np.testing.assert_allclose(features["local_avg_rr"].iloc[-2:], [5.5, 6.5])
    np.testing.assert_allclose(
        features["rr_pre_over_local_avg"].iloc[-2:], [11 / 5.5, 12 / 6.5]
    )
    np.testing.assert_allclose(
        features["rr_post_over_local_avg"].iloc[-2:], [12 / 5.5, np.nan]
    )
