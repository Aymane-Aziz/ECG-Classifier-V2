"""Compute heartbeat intervals within each recording."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def compute_rr_intervals(
    record_ids: NDArray[np.str_],
    sample_indices: NDArray[np.integer],
    sampling_rate_hz: float,
) -> pd.DataFrame:
    """Return RR features in the same row order as the input beats."""
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("Sampling rate must be finite and positive.")

    beats = pd.DataFrame({"record_id": record_ids, "sample_index": sample_indices})
    sorted_beats = beats.sort_values(["record_id", "sample_index"])
    samples_by_record = sorted_beats.groupby("record_id")["sample_index"]

    rr_pre = samples_by_record.diff() / sampling_rate_hz
    rr_post = -samples_by_record.diff(-1) / sampling_rate_hz
    if rr_pre.le(0).any():
        raise ValueError("Expected distinct beat sample indices within each recording.")

    # Shift within each record so the current beat's rr_pre stays out of its reference.
    local_avg_rr = rr_pre.groupby(sorted_beats["record_id"]).transform(
        lambda intervals: intervals.shift(1).rolling(window=10, min_periods=1).mean()
    )

    return pd.DataFrame(
        {
            "rr_pre": rr_pre,
            "rr_post": rr_post,
            "rr_pre_over_post": rr_pre / rr_post,
            "local_avg_rr": local_avg_rr,
            "rr_pre_over_local_avg": rr_pre / local_avg_rr,
            "rr_post_over_local_avg": rr_post / local_avg_rr,
        }
    ).sort_index()
