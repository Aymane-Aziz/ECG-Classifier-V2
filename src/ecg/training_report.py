"""Write validation metrics from the selected checkpoint and plot epoch history."""

import csv
import json
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from platform import python_version

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def write_run_report(
    run_dir: Path, device: torch.device, macro_f1_labels: Sequence[str]
) -> None:
    with (run_dir / "history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)

    metrics = {
        "split": "validation",
        "best_epoch": best["epoch"],
        "epochs_completed": len(history),
        "macro_f1": best["val_macro_f1"],
        "macro_f1_labels": list(macro_f1_labels),
        **best["validation"],
        "device": str(device),
        "git_hash": best["git_hash"],
        "versions": {
            "python": python_version(),
            "torch": str(torch.__version__),
            **{
                package: version(package)
                for package in ("numpy", "scikit-learn", "matplotlib", "PyYAML")
            },
        },
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _plot_history(run_dir, history, best["class_order"])


def _plot_history(
    run_dir: Path, history: list[dict], class_order: Sequence[str]
) -> None:
    figure = Figure(figsize=(11, 8), layout="constrained")
    FigureCanvasAgg(figure)
    loss, score, recall = figure.subplots(3, 1, sharex=True)
    epochs = [int(row["epoch"]) for row in history]

    loss.plot(
        epochs, [float(row["train_loss"]) for row in history], ".-", label="Train"
    )
    loss.plot(
        epochs, [float(row["val_loss"]) for row in history], ".-", label="Validation"
    )
    loss.set_ylabel("Cross-entropy")
    loss.legend()

    score.plot(epochs, [float(row["val_macro_f1"]) for row in history], ".-")
    score.set_ylabel("Validation macro-F1")

    for label in class_order:
        values = [row[f"val_recall_{label}"] for row in history]
        if any(values):
            recall.plot(
                epochs, [float(value or "nan") for value in values], ".-", label=label
            )
    recall.set_ylabel("Validation recall")
    recall.set_xlabel("Epoch")
    if recall.lines:
        recall.legend(ncols=len(class_order))

    for ax in (score, recall):
        ax.set_ylim(-0.02, 1.02)
    recall.set_xticks(epochs)
    figure.savefig(run_dir / "learning_curves.png", dpi=140)
