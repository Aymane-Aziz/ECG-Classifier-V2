"""Extract fixed-width windows around labeled heartbeat annotations."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class BoundaryDrop:
    sample_index: int
    crossed_start: bool
    crossed_end: bool


@dataclass(frozen=True)
class SegmentedBeats:
    waveforms: NDArray
    sample_indices: NDArray[np.int64]
    symbols: tuple[str, ...]
    classes: tuple[str, ...]
    boundary_drops: tuple[BoundaryDrop, ...]
    skipped_non_beats: int

    @property
    def boundary_drop_count(self) -> int:
        return len(self.boundary_drops)


def segment(
    waveform: NDArray,
    annotation_samples: NDArray[np.integer],
    annotation_symbols: Sequence[str],
    *,
    pre_samples: int,
    post_samples: int,
    symbol_to_aami: Mapping[str, str],
    non_beat_symbols: Collection[str],
) -> SegmentedBeats:
    """Extract windows for one lead, with the anchor at index pre_samples."""
    if waveform.ndim != 1:
        raise ValueError("Expected a one-dimensional waveform for one lead")
    if pre_samples < 0 or post_samples < 1:
        raise ValueError("Expected pre_samples >= 0 and post_samples >= 1")
    if len(annotation_samples) != len(annotation_symbols):
        raise ValueError("Annotation samples and symbols must have the same length")

    windows = []
    sample_indices = []
    symbols = []
    classes = []
    boundary_drops = []
    skipped_non_beats = 0

    for sample, symbol in zip(annotation_samples, annotation_symbols):
        if symbol in non_beat_symbols:
            skipped_non_beats += 1
            continue
        if symbol not in symbol_to_aami:
            raise ValueError(f"Unknown annotation symbol {symbol!r} at sample {sample}")

        sample_index = int(sample)
        start = sample_index - pre_samples
        stop = sample_index + post_samples
        crossed_start = start < 0
        crossed_end = stop > waveform.size
        if crossed_start or crossed_end:
            boundary_drops.append(
                BoundaryDrop(sample_index, crossed_start, crossed_end)
            )
            continue

        windows.append(waveform[start:stop])
        sample_indices.append(sample_index)
        symbols.append(symbol)
        classes.append(symbol_to_aami[symbol])

    return SegmentedBeats(
        waveforms=np.asarray(windows, dtype=waveform.dtype).reshape(
            len(windows), pre_samples + post_samples
        ),
        sample_indices=np.asarray(sample_indices, dtype=np.int64),
        symbols=tuple(symbols),
        classes=tuple(classes),
        boundary_drops=tuple(boundary_drops),
        skipped_non_beats=skipped_non_beats,
    )
