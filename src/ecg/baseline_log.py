"""Update the shared validation metrics report."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .data.beat_dataset import PROJECT_ROOT

BASELINE_LOG = PROJECT_ROOT / "reports" / "baseline-logs.json"


def save_validation_metrics(results: dict, path: Path = BASELINE_LOG) -> None:
    """Refresh the supplied model entries while retaining other model scores."""
    report = {"split": "validation", "models": {}}
    if path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
    if report["split"] != "validation":
        raise ValueError("Expected a validation metrics report.")
    report["models"].update(results)

    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
