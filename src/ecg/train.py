"""Train and evaluate the CNN on ECG beats."""

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.nn.functional import cross_entropy
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader

from .data.torch_dataset import CLASS_ORDER, build_train_val_loaders
from .evaluate import evaluate_predictions
from .models.cnn1d import CNN1D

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
    train_loader, validation_loader, _ = build_train_val_loaders(
        config["training"]["batch_size"], generator=shuffle_generator
    )
    return fit(
        model,
        train_loader,
        validation_loader,
        optimizer,
        device,
        epochs=epochs,
        run_dir=run_dir,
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
) -> Path:
    """Train the model and write each completed epoch to a new history file."""
    if epochs < 1:
        raise ValueError("Set epochs to at least one.")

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
            scores = evaluate_predictions(actual, predicted, CLASS_ORDER)["per_class"]
            macro_f1 = np.mean(
                [scores[label]["f1-score"] for label in CNN_MONITOR_LABELS]
            )
            history.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train.loss,
                    "val_loss": validation.loss,
                    "val_macro_f1": macro_f1,
                    **{
                        f"val_recall_{label}": values["recall"]
                        if values["support"]
                        else None
                        for label, values in scores.items()
                    },
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "epoch_seconds": perf_counter() - started,
                }
            )
            stream.flush()

    return history_path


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
