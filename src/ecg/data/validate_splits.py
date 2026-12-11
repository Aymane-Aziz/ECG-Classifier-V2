"""Validate the benchmark record lists against the MIT-BIH inventory."""

import csv
from collections import Counter
from pathlib import Path

import yaml


EXPECTED_SIZES = {"ds1": 22, "ds2": 22, "excluded": 4}


def validate_splits(splits: dict[str, list[str]], inventory_ids: set[str]) -> None:
    """Require every inventory record to occur exactly once in the three lists."""
    errors = []
    for group, expected in EXPECTED_SIZES.items():
        actual = len(splits[group])
        if actual != expected:
            errors.append(f"{group}: expected {expected} IDs, found {actual}")

    combined = [record_id for group in EXPECTED_SIZES for record_id in splits[group]]
    duplicates = sorted(
        record_id for record_id, count in Counter(combined).items() if count > 1
    )
    configured_ids = set(combined)
    missing = sorted(inventory_ids - configured_ids)
    extra = sorted(configured_ids - inventory_ids)
    if duplicates:
        errors.append(f"Duplicate IDs: {', '.join(duplicates)}")
    if missing:
        errors.append(f"Missing IDs: {', '.join(missing)}")
    if extra:
        errors.append(f"Extra IDs: {', '.join(extra)}")
    if errors:
        raise ValueError("\n".join(errors))


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    config_path = project_root / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    inventory_path = project_root / "reports" / "record_inventory.csv"
    with inventory_path.open(encoding="utf-8", newline="") as stream:
        inventory_ids = {row["record_id"] for row in csv.DictReader(stream)}

    splits = config["splits"]
    try:
        validate_splits(splits, inventory_ids)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(f"Verified {len(inventory_ids)} records: 22 DS1, 22 DS2, 4 excluded.")


if __name__ == "__main__":
    main()
