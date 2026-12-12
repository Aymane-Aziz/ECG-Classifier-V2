import numpy as np

from ecg.morphology_features import compute_morphology_features


def test_voltage_extrema_and_range_are_computed_for_each_beat():
    beats = np.array([[0.0, -1.0, 2.5, 0.0], [0.0, 0.5, -3.0, 0.0]])
    features = compute_morphology_features(beats)

    np.testing.assert_array_equal(features["morph_max"], [2.5, 0.5])
    np.testing.assert_array_equal(features["morph_min"], [-1.0, -3.0])
    np.testing.assert_array_equal(features["morph_peak_to_peak"], [3.5, 3.5])
