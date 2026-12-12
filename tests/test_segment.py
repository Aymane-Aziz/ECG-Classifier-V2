from pathlib import Path

import numpy as np
import pytest
import yaml

from ecg.data.segment import BoundaryDrop, segment


@pytest.fixture
def options():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return {
        **config["segmentation"],
        "symbol_to_aami": config["symbol_to_aami"],
        "non_beat_symbols": config["non_beat_symbols"],
    }


def test_windows_keep_exact_fits_and_preserve_alignment(options):
    waveform = np.arange(300, dtype=float)
    result = segment(waveform, np.array([90, 190]), ("a", "E"), **options)

    assert result.waveforms.shape == (2, 200)
    assert np.isfinite(result.waveforms).all()
    np.testing.assert_array_equal(result.waveforms[0], waveform[:200])
    np.testing.assert_array_equal(result.waveforms[1], waveform[100:])
    np.testing.assert_array_equal(
        result.waveforms[:, 90], waveform[result.sample_indices]
    )
    np.testing.assert_array_equal(result.sample_indices, [90, 190])
    assert result.symbols == ("a", "E")
    assert result.classes == ("S", "V")
    assert result.boundary_drop_count == 0


def test_counts_boundary_drops_separately_from_non_beats(options):
    result = segment(np.arange(300), np.array([0, 89, 191]), ("+", "N", "F"), **options)

    assert result.skipped_non_beats == 1
    assert result.boundary_drop_count == 2
    assert result.boundary_drops == (
        BoundaryDrop(89, crossed_start=True, crossed_end=False),
        BoundaryDrop(191, crossed_start=False, crossed_end=True),
    )
    assert result.waveforms.shape == (0, 200)


def test_counts_a_window_crossing_both_edges_once(options):
    result = segment(np.arange(100), np.array([50]), ("N",), **options)

    assert result.boundary_drop_count == 1
    assert result.boundary_drops == (
        BoundaryDrop(50, crossed_start=True, crossed_end=True),
    )


def test_rejects_annotation_symbols_missing_from_the_config(options):
    with pytest.raises(ValueError, match="Unknown annotation symbol 'Z' at sample 100"):
        segment(np.arange(300), np.array([100]), ("Z",), **options)
