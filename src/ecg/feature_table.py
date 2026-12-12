"""Assemble the aligned RR, morphology, and wavelet feature table."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .data.beat_dataset import PROJECT_ROOT, BeatSplit, load_beat_split
from .data.split import PRIMARY_SPLITS
from .morphology_features import compute_morphology_features
from .rr_features import compute_rr_intervals
from .wavelet_features import compute_wavelet_features


def build_feature_table(
    batch: BeatSplit,
    *,
    anchor_index: int,
    sampling_rate_hz: float,
) -> pd.DataFrame:
    """Build one table row per input beat, preserving the batch row order."""
    metadata = pd.DataFrame({
        "split": batch.split,
        "label": batch.labels,
        "record_id": batch.record_ids,
        "sample_index": batch.sample_indices,
    })
    if len(batch.beats) != len(metadata):
        raise ValueError("The beat windows and metadata must have the same row count.")

    rr = compute_rr_intervals(batch.record_ids, batch.sample_indices, sampling_rate_hz)
    rr = rr.rename(columns={"local_avg_rr": "rr_local_avg"})
    morphology = compute_morphology_features(
        batch.beats, anchor_index=anchor_index, sampling_rate_hz=sampling_rate_hz
    )
    wavelets = compute_wavelet_features(batch.beats)
    return pd.concat([metadata, rr, morphology, wavelets], axis=1)


def main() -> None:
    processed = PROJECT_ROOT / "data" / "processed"
    metadata = json.loads((processed / "beats_metadata.json").read_text(encoding="utf-8"))
    table = pd.concat(
        [
            build_feature_table(
                load_beat_split(split),
                anchor_index=metadata["segmentation"]["pre_samples"],
                sampling_rate_hz=metadata["sampling_rate_hz"],
            )
            for split in PRIMARY_SPLITS
        ],
        ignore_index=True,
    )

    output = processed / "features.parquet"
    with TemporaryDirectory(dir=processed) as temporary_dir:
        staging = Path(temporary_dir) / output.name
        table.to_parquet(staging, engine="pyarrow", index=False)
        staging.replace(output)
    print(f"Saved {len(table):,} beats to {output.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
