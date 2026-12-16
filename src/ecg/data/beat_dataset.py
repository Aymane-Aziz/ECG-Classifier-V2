"""Load one configured split from the saved beat dataset."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

from .split import beat_masks, record_splits

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"
BEAT_ARCHIVE_PATH = PROJECT_ROOT / "data" / "processed" / "beats.npz"


@dataclass(frozen=True)
class BeatSplit:
    split: str
    beats: NDArray[np.floating]
    labels: NDArray[np.str_]
    record_ids: NDArray[np.str_]
    sample_indices: NDArray[np.integer]


def load_beat_split(
    split: str,
    *,
    config_path: Path = DATA_CONFIG_PATH,
    archive_path: Path = BEAT_ARCHIVE_PATH,
) -> BeatSplit:
    """Return aligned beat rows in archive order for the requested split."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    groups = record_splits(config)
    if split not in groups:
        raise ValueError(
            f"Unknown beat split {split!r}. Choose from: {', '.join(groups)}"
        )

    with np.load(archive_path, allow_pickle=False) as archive:
        record_ids = archive["record_ids"]
        mask = beat_masks(record_ids, groups)[split]
        selected_ids = record_ids[mask]
        missing_ids = set(groups[split]) - set(selected_ids)
        if missing_ids:
            raise ValueError(
                f"Configured records missing from beats.npz: {', '.join(sorted(missing_ids))}"
            )
        return BeatSplit(
            split=split,
            beats=archive["waveforms"][mask],
            labels=archive["classes"][mask],
            record_ids=selected_ids,
            sample_indices=archive["sample_indices"][mask],
        )
