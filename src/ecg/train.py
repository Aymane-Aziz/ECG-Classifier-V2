"""Train and evaluate the CNN on ECG beats."""

import csv
import random
import subprocess
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from torch import nn
from torch.nn.functional import cross_entropy
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader

from .cnn_config import load_config, resolve_device
from .data.beat_dataset import PROJECT_ROOT
from .data.torch_dataset import CLASS_ORDER, build_train_val_loaders
from .early_stopping import EarlyStopping
from .evaluate import evaluate_predictions
from .models.cnn1d import CNN1D
from .training_report import write_run_report

CNN_MONITOR_LABELS = ("N", "S", "V")


@dataclass(frozen=True)
class EpochResult:
    """Mean loss per beat and aligned labels and class probabilities."""

    loss: float
    labels: NDArray[np.int64]
    probabilities: NDArray[np.floating]


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    device: torch.device | str,
) -> EpochResult:
    """Update the model on every batch and collect predictions in loader order."""
    model.train()
    return _run_epoch(model, loader, device, optimizer=optimizer)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module, loader: DataLoader, device: torch.device | str
) -> EpochResult:
    """Score the split using evaluation behavior and fixed model weights."""
    model.eval()
    return _run_epoch(model, loader, device)


def fit_from_config(
    config: dict, device: torch.device | str, *, epochs: int, run_dir: Path
) -> Path:
    """Create a seeded CNN run and train it with the configured AdamW settings."""
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    shuffle_generator = torch.Generator().manual_seed(seed)

    model = CNN1D(**config["model"]).to(device)
    optimizer_config = config["optimizer"]
    optimizer = AdamW(
        model.parameters(),
        lr=optimizer_config["learning_rate"],
        weight_decay=optimizer_config["weight_decay"],
    )
    data_paths = {
        key: PROJECT_ROOT / value for key, value in config.get("data", {}).items()
    }
    train_loader, validation_loader, norm = build_train_val_loaders(
        config["training"]["batch_size"], generator=shuffle_generator, **data_paths
    )
    return fit(
        model,
        train_loader,
        validation_loader,
        optimizer,
        device,
        epochs=epochs,
        run_dir=run_dir,
        config=config,
        norm=norm,
    )


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    optimizer: Optimizer,
    device: torch.device | str,
    *,
    epochs: int,
    run_dir: Path,
    config: dict | None = None,
    norm: tuple[float, float] | None = None,
) -> Path:
    """Log each epoch and checkpoint configured runs, then restore their best weights."""
    if epochs < 1:
        raise ValueError("Set epochs to at least one.")

    early_stopping = None
    if config is not None:
        if norm is None:
            raise ValueError(
                "Checkpointing requires the training normalization statistics."
            )
        stop_options = {"patience": epochs, **config.get("early_stopping", {})}
        early_stopping = EarlyStopping(**stop_options)
        metadata = {
            "config": config,
            "normalization": {"mean": float(norm[0]), "std": float(norm[1])},
            "class_order": list(CLASS_ORDER),
            "git_hash": _git_hash(),
        }

    run_dir.mkdir(parents=True, exist_ok=True)
    history_path = run_dir / "history.csv"
    class_names = np.asarray(CLASS_ORDER)
    columns = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_macro_f1",
        *(f"val_recall_{label}" for label in CLASS_ORDER),
        "learning_rate",
        "epoch_seconds",
    ]

    with history_path.open("x", encoding="utf-8", newline="") as stream:
        history = csv.DictWriter(stream, fieldnames=columns)
        history.writeheader()

        for epoch in range(1, epochs + 1):
            started = perf_counter()
            train = train_one_epoch(model, train_loader, optimizer, device)
            validation = evaluate_epoch(model, validation_loader, device)

            actual = class_names[validation.labels]
            predicted = class_names[validation.probabilities.argmax(axis=1)]
            metrics = evaluate_predictions(actual, predicted, CLASS_ORDER)
            scores = metrics["per_class"]
            val_macro_f1 = float(
                np.mean([scores[label]["f1-score"] for label in CNN_MONITOR_LABELS])
            )
            row = {
                "epoch": epoch,
                "train_loss": train.loss,
                "val_loss": validation.loss,
                "val_macro_f1": val_macro_f1,
                **{
                    f"val_recall_{label}": values["recall"]
                    if values["support"]
                    else None
                    for label, values in scores.items()
                },
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_seconds": perf_counter() - started,
            }
            if early_stopping is not None:
                improved = early_stopping.update(
                    epoch, {"val_macro_f1": val_macro_f1, "val_loss": validation.loss}
                )
                checkpoint = {
                    **metadata,
                    "epoch": epoch,
                    "val_macro_f1": val_macro_f1,
                    "validation": {
                        "loss": validation.loss,
                        "accuracy": float(metrics["accuracy"]),
                        "per_class": {
                            label: {
                                "precision": float(values["precision"]),
                                "recall": float(values["recall"])
                                if values["support"]
                                else None,
                                "f1-score": float(values["f1-score"]),
                                "support": int(values["support"]),
                            }
                            for label, values in scores.items()
                        },
                    },
                    "model_state_dict": model.state_dict(),
                }
                if improved:
                    _save_checkpoint(run_dir / "best.pt", checkpoint)
                _save_checkpoint(run_dir / "last.pt", checkpoint)

            history.writerow(row)
            stream.flush()
            if early_stopping is not None and early_stopping.should_stop:
                break

    if early_stopping is not None:
        best = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(best["model_state_dict"])
        model.eval()
    return history_path


def _git_hash() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _save_checkpoint(path: Path, checkpoint: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        torch.save(checkpoint, staged)
        staged.replace(path)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    *,
    optimizer: Optimizer | None = None,
) -> EpochResult:
    total_loss = 0.0
    beats_seen = 0
    label_batches = []
    probability_batches = []

    for waveforms, targets in loader:
        waveforms = waveforms.to(device)
        targets = targets.to(device)
        logits = model(waveforms)
        loss = cross_entropy(logits, targets)

        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        beats_seen += batch_size
        label_batches.append(targets.cpu())
        probability_batches.append(logits.detach().softmax(dim=1).cpu())

    if not beats_seen:
        raise ValueError("Cannot score an epoch without beats.")

    return EpochResult(
        loss=total_loss / beats_seen,
        labels=torch.cat(label_batches).numpy(),
        probabilities=torch.cat(probability_batches).numpy(),
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="CNN training YAML")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        device = resolve_device(config["device"])
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"{args.config}: {exc}")

    runs_dir = PROJECT_ROOT / config["runs_dir"]
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{args.config.stem}-", dir=runs_dir))
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    print(f"Training on {device} in {run_dir}", flush=True)
    fit_from_config(
        config, device, epochs=config["training"]["epochs"], run_dir=run_dir
    )
    write_run_report(run_dir, device, CNN_MONITOR_LABELS)
    print(f"Run files saved to {run_dir}", flush=True)


if __name__ == "__main__":
    main()
