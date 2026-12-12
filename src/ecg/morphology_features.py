"""Compute voltage and shape features from individual beat windows."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def compute_morphology_features(
    beats: NDArray[np.floating],
    *,
    anchor_index: int,
    sampling_rate_hz: float,
) -> pd.DataFrame:
    """Return one row of morphology features per input beat window."""
    if beats.ndim != 2 or beats.shape[1] == 0:
        raise ValueError("Expected a two-dimensional array of nonempty beat windows.")
    if not 0 <= anchor_index < beats.shape[1]:
        raise ValueError("The annotation index must fall within the beat window.")
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("Sampling rate must be finite and positive.")

    maximum = np.max(beats, axis=1)
    minimum = np.min(beats, axis=1)
    r_amplitude = beats[:, anchor_index]
    absolute_voltage = np.abs(beats)
    half_amplitude = 0.5 * np.abs(r_amplitude)
    width_samples = np.count_nonzero(absolute_voltage > half_amplitude[:, None], axis=1)
    mean = np.mean(beats, axis=1, dtype=np.float64)
    flat = maximum == minimum
    std = np.where(flat, 0.0, np.std(beats, axis=1, dtype=np.float64))

    # Flat windows have no variation, so use zero for their shape moments.
    centered = beats - mean[:, None]
    standardized = np.zeros_like(centered)
    np.divide(centered, std[:, None], out=standardized, where=std[:, None] > 0)
    skewness = np.mean(standardized**3, axis=1)
    kurtosis = np.where(flat, 0.0, np.mean(standardized**4, axis=1) - 3.0)

    return pd.DataFrame(
        {
            "morph_max": maximum,
            "morph_min": minimum,
            "morph_peak_to_peak": maximum - minimum,
            "morph_r_amplitude": r_amplitude,
            "morph_mean": mean,
            "morph_std": std,
            "morph_skewness": skewness,
            "morph_kurtosis": kurtosis,
            "morph_energy": np.sum(np.square(beats), axis=1),
            "morph_abs_area": np.trapezoid(
                absolute_voltage, dx=1.0 / sampling_rate_hz, axis=1
            ),
            "morph_width_samples": width_samples,
        }
    )
