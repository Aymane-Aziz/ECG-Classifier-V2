"""Summarize the local MIT-BIH records and their raw annotation symbols."""

import csv
from pathlib import Path

import yaml

from .records import RecordDescription, describe_record


def write_inventory(records: list[RecordDescription], output_path: Path) -> None:
    symbols = sorted({symbol for record in records for symbol in record.symbol_counts})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "record_id",
                "sampling_rate_hz",
                "channel_names",
                "lead_index",
                "duration_seconds",
                "annotation_count",
                *(f"count_{symbol}" for symbol in symbols),
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record.record_id,
                    record.fs,
                    ", ".join(record.channel_names),
                    record.lead_index,
                    f"{record.duration_seconds:.6f}",
                    record.annotation_count,
                    *(record.symbol_counts[symbol] for symbol in symbols),
                ]
            )


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    config_path = project_root / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw_dir = project_root / config["raw_dir"]
    lead = config["lead"]
    record_ids = sorted(header.stem for header in raw_dir.glob("*.hea"))
    if len(record_ids) != 48:
        raise SystemExit(
            f"Expected 48 MIT-BIH headers in {raw_dir}, found {len(record_ids)}."
        )

    records = [describe_record(raw_dir, record_id, lead) for record_id in record_ids]
    output_path = project_root / "reports" / "record_inventory.csv"
    write_inventory(records, output_path)

    missing = [record.record_id for record in records if record.lead_index is None]
    nonzero = [
        f"{record.record_id} (column {record.lead_index})"
        for record in records
        if record.lead_index not in (None, 0)
    ]
    print(f"Saved {len(records)} records to {output_path.relative_to(project_root)}")
    print(f"{lead} missing: {', '.join(missing) or 'none'}")
    print(f"{lead} outside column 0: {', '.join(nonzero) or 'none'}")


if __name__ == "__main__":
    main()
