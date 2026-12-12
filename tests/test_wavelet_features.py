import numpy as np
import pywt

from ecg.wavelet_features import compute_wavelet_features


def test_wavelet_features_match_individual_beat_decompositions():
    impulse = np.zeros(200)
    impulse[90] = 2.0
    beats = np.stack([impulse, np.zeros_like(impulse), np.linspace(-1, 1, 200)])
    features = compute_wavelet_features(beats)

    assert features.shape == (3, 23)
    assert list(features.columns) == [
        *(f"wav_a4_{index:02d}" for index in range(19)),
        *(f"wav_d{level}_energy" for level in range(1, 5)),
    ]
    for row, beat in enumerate(beats):
        approximation, *details = pywt.wavedec(beat, "db4", mode="symmetric", level=4)
        energies = [np.dot(detail, detail) for detail in reversed(details)]
        np.testing.assert_allclose(features.iloc[row], np.r_[approximation, energies])
