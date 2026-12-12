"""Build the segmented MIT-BIH dataset and its metadata from local records."""

import json
from collections import Counter
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from .records import load_record
from .segment import segment


def build_dataset(config: dict, raw_dir: Path, output_dir: Path) -> dict:
    splits = config["splits"]
    record_ids = splits["ds1"] + splits["ds2"]
    lead = config["lead"]
    window = config["segmentation"]
    sampling_rates = set()
    record_counts = {}
    waveforms = []
    beat_record_ids = []
    sample_indices = []
    symbols = []
    classes = []

    for record_id in record_ids:
        record = load_record(raw_dir, record_id, lead)
        result = segment(
            record.waveform,
            record.annotation_samples,
            record.annotation_symbols,
            **window,
            symbol_to_aami=config["symbol_to_aami"],
            non_beat_symbols=config["non_beat_symbols"],
        )
        retained = len(result.sample_indices)
        sampling_rates.add(record.fs)
        waveforms.append(result.waveforms)
        beat_record_ids.extend([record_id] * retained)
        sample_indices.append(result.sample_indices)
        symbols.extend(result.symbols)
        classes.extend(result.classes)
        record_counts[record_id] = {
            "annotation_count": len(record.annotation_symbols),
            "retained_beats": retained,
            "class_counts": dict(Counter(result.classes)),
            "skipped_non_beats": result.skipped_non_beats,
            "boundary_drop_count": result.boundary_drop_count,
            "boundary_drops": [asdict(drop) for drop in result.boundary_drops],
        }

    if len(sampling_rates) != 1:
        raise ValueError(
            "Expected one shared sampling rate across the selected records"
        )

    metadata = {
        "lead": lead,
        "sampling_rate_hz": sampling_rates.pop(),
        "segmentation": window,
        "included_record_ids": record_ids,
        "excluded_record_ids": splits["excluded"],
        "retained_beats": len(classes),
        "class_counts": dict(Counter(classes)),
        "skipped_non_beats": sum(
            row["skipped_non_beats"] for row in record_counts.values()
        ),
        "boundary_drop_count": sum(
            row["boundary_drop_count"] for row in record_counts.values()
        ),
        "records": record_counts,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        archive = Path(temp_dir) / "beats.npz"
        np.savez_compressed(
            archive,
            waveforms=np.concatenate(waveforms),
            record_ids=np.asarray(beat_record_ids, dtype=str),
            sample_indices=np.concatenate(sample_indices),
            symbols=np.asarray(symbols, dtype=str),
            classes=np.asarray(classes, dtype=str),
        )
        with archive.open("rb") as stream:
            metadata["archive_sha256"] = file_digest(stream, "sha256").hexdigest()
        metadata_path = Path(temp_dir) / "beats_metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        archive.replace(output_dir / archive.name)
        metadata_path.replace(output_dir / metadata_path.name)

    return metadata


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    config_path = project_root / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_dir = project_root / "data" / "processed"
    metadata = build_dataset(config, project_root / config["raw_dir"], output_dir)
    print(f"Saved {metadata['retained_beats']:,} beats to data/processed/beats.npz")
    print(
        f"Saved metadata with {metadata['boundary_drop_count']:,} boundary drops "
        f"and {metadata['skipped_non_beats']:,} non-beat skips."
    )


if __name__ == "__main__":
    main()
