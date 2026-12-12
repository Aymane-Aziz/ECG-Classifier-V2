"""Compute voltage and shape features from individual beat windows."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def compute_morphology_features(beats: NDArray[np.floating]) -> pd.DataFrame:
    """Return one row of morphology features per input beat window."""
    if beats.ndim != 2 or beats.shape[1] == 0:
        raise ValueError("Expected a two-dimensional array of nonempty beat windows.")

    maximum = np.max(beats, axis=1)
    minimum = np.min(beats, axis=1)
    return pd.DataFrame({
        "morph_max": maximum,
        "morph_min": minimum,
        "morph_peak_to_peak": maximum - minimum,
    })
