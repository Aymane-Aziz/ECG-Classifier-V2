import numpy as np

from ecg.morphology_features import compute_morphology_features


def test_voltage_extrema_and_range_are_computed_for_each_beat():
    beats = np.array([[0.0, -1.0, 2.5, 0.0], [0.0, 0.5, -3.0, 0.0]])
    features = compute_morphology_features(beats, anchor_index=2, sampling_rate_hz=360)

    np.testing.assert_array_equal(features["morph_max"], [2.5, 0.5])
    np.testing.assert_array_equal(features["morph_min"], [-1.0, -3.0])
    np.testing.assert_array_equal(features["morph_peak_to_peak"], [3.5, 3.5])
    np.testing.assert_array_equal(features["morph_r_amplitude"], [2.5, -3.0])


def test_whole_window_statistics_for_symmetric_and_flat_beats():
    beats = np.array([[-1.0, 0.0, 1.0], [0.1, 0.1, 0.1]])
    features = compute_morphology_features(beats, anchor_index=1, sampling_rate_hz=2)

    np.testing.assert_allclose(features["morph_mean"], [0.0, 0.1])
    np.testing.assert_allclose(features["morph_std"], [np.sqrt(2 / 3), 0.0])
    np.testing.assert_allclose(features["morph_skewness"], [0.0, 0.0])
    np.testing.assert_allclose(features["morph_kurtosis"], [-1.5, 0.0])
    np.testing.assert_allclose(features["morph_energy"], [2.0, 0.03])
    np.testing.assert_allclose(features["morph_abs_area"], [0.5, 0.1])


def test_width_counts_samples_strictly_above_half_amplitude_for_either_polarity():
    beat = np.array([0.0, 1.0, 2.0, 1.5, -1.2, 0.0])
    beats = np.stack([beat, -beat, np.zeros_like(beat)])
    features = compute_morphology_features(beats, anchor_index=2, sampling_rate_hz=360)

    np.testing.assert_array_equal(features["morph_width_samples"], [3, 3, 0])
