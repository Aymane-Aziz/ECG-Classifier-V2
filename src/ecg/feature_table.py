"""Assemble the aligned RR, morphology, and wavelet feature table."""

import json
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .data.beat_dataset import PROJECT_ROOT, BeatSplit, load_beat_split
from .data.split import PRIMARY_SPLITS
from .morphology_features import compute_morphology_features
from .rr_features import compute_rr_intervals
from .wavelet_features import compute_wavelet_features

TRACE_TRACKING_URI = "http://127.0.0.1:5000"
TRACE_EXPERIMENT_ID = "1"


@contextmanager
def _feature_span(enabled: bool, name: str, **inputs):
    """Share the feature-building path with the untraced command."""
    if not enabled:
        yield None
        return

    import mlflow

    with mlflow.start_span(name=name) as span:
        span.set_inputs(inputs)
        yield span


def build_feature_table(
    batch: BeatSplit,
    *,
    anchor_index: int,
    sampling_rate_hz: float,
) -> pd.DataFrame:
    """Build one table row per input beat, preserving the batch row order."""
    metadata = pd.DataFrame(
        {
            "split": batch.split,
            "label": batch.labels,
            "record_id": batch.record_ids,
            "sample_index": batch.sample_indices,
        }
    )
    if len(batch.beats) != len(metadata):
        raise ValueError("The beat windows and metadata must have the same row count.")

    rr = compute_rr_intervals(batch.record_ids, batch.sample_indices, sampling_rate_hz)
    rr = rr.rename(columns={"local_avg_rr": "rr_local_avg"})
    morphology = compute_morphology_features(
        batch.beats, anchor_index=anchor_index, sampling_rate_hz=sampling_rate_hz
    )
    wavelets = compute_wavelet_features(batch.beats)
    return pd.concat([metadata, rr, morphology, wavelets], axis=1)


def _generate_feature_table(*, trace: bool) -> dict:
    processed = PROJECT_ROOT / "data" / "processed"
    metadata = json.loads(
        (processed / "beats_metadata.json").read_text(encoding="utf-8")
    )
    anchor_index = metadata["segmentation"]["pre_samples"]
    sampling_rate_hz = metadata["sampling_rate_hz"]
    split_tables = []
    for split in PRIMARY_SPLITS:
        with _feature_span(
            trace,
            "ecg.feature_table.build_split",
            split=split,
            anchor_index=anchor_index,
            sampling_rate_hz=sampling_rate_hz,
        ) as span:
            split_table = build_feature_table(
                load_beat_split(split),
                anchor_index=anchor_index,
                sampling_rate_hz=sampling_rate_hz,
            )
            split_tables.append(split_table)
            if span is not None:
                span.set_outputs(
                    {"rows": len(split_table), "columns": len(split_table.columns)}
                )

    table = pd.concat(split_tables, ignore_index=True)
    output = processed / "features.parquet"
    output_name = output.relative_to(PROJECT_ROOT).as_posix()
    result = {
        "artifact": output_name,
        "rows": len(table),
        "columns": len(table.columns),
    }
    with _feature_span(
        trace, "ecg.feature_table.write", artifact=output_name, format="parquet"
    ) as span:
        with TemporaryDirectory(dir=processed) as temporary_dir:
            staging = Path(temporary_dir) / output.name
            table.to_parquet(staging, engine="pyarrow", index=False)
            staging.replace(output)
        if span is not None:
            span.set_outputs(result)
    print(f"Saved {len(table):,} beats to {output_name}")
    return result


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Send one build trace to MLflow experiment 1.",
    )
    args = parser.parse_args()
    if not args.trace:
        _generate_feature_table(trace=False)
        return

    import mlflow
    from mlflow.entities import SpanType

    mlflow.set_tracking_uri(TRACE_TRACKING_URI)
    mlflow.set_experiment(experiment_id=TRACE_EXPERIMENT_ID)
    with mlflow.start_span(
        name="ecg.feature_table.build", span_type=SpanType.CHAIN
    ) as span:
        span.set_inputs(
            {"artifact": "data/processed/beats.npz", "splits": list(PRIMARY_SPLITS)}
        )
        span.set_outputs(_generate_feature_table(trace=True))
    print(f"MLflow trace ID: {mlflow.get_last_active_trace_id()}", flush=True)


if __name__ == "__main__":
    main()
