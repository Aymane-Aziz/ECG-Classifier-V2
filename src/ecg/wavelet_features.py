"""Summarize each beat window with a four-level wavelet decomposition."""

import numpy as np
import pandas as pd
import pywt
from numpy.typing import NDArray


def compute_wavelet_features(beats: NDArray[np.floating]) -> pd.DataFrame:
    """Return the level-four approximation and detail energies for each beat."""
    if beats.ndim != 2:
        raise ValueError("Expected a two-dimensional array of beat windows.")

    wavelet = "db4"
    level = 4
    if pywt.dwt_max_level(beats.shape[1], wavelet) < level:
        raise ValueError(
            "Beat windows are too short for a four-level db4 decomposition."
        )

    approximation, *details = pywt.wavedec(
        beats, wavelet, mode="symmetric", level=level, axis=1
    )
    features = {
        f"wav_a4_{index:02d}": values for index, values in enumerate(approximation.T)
    }
    for detail_level, coefficients in enumerate(reversed(details), start=1):
        features[f"wav_d{detail_level}_energy"] = np.sum(
            np.square(coefficients), axis=1
        )
    return pd.DataFrame(features)
