"""Load the settings for a CNN training run."""

from math import isfinite
from pathlib import Path

import torch
import yaml

from .data.beat_dataset import PROJECT_ROOT

SECTIONS = {
    "data": {"config_path", "archive_path"},
    "model": {"channels", "kernel_size", "dropout"},
    "optimizer": {"learning_rate", "weight_decay"},
    "training": {"batch_size", "epochs"},
    "early_stopping": {"monitor", "mode", "patience", "min_delta"},
}


def _check_keys(value, name: str, required: set[str]) -> None:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping.")
    unknown = set(value) - required
    missing = required - set(value)
    if unknown:
        raise ValueError(
            f"Unknown keys in {name}: {', '.join(sorted(map(str, unknown)))}"
        )
    if missing:
        raise ValueError(f"Missing keys in {name}: {', '.join(sorted(missing))}")


def _positive_int(value) -> bool:
    return type(value) is int and value > 0


def _number(value) -> bool:
    return type(value) in (float, int) and isfinite(value)


def load_config(path: Path) -> dict:
    """Read YAML and check the schema and values before opening a run."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    _check_keys(config, "config", {"seed", "device", "runs_dir", *SECTIONS})
    for name, keys in SECTIONS.items():
        _check_keys(config[name], name, keys)

    seed = config["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer from 0 to 2**32 - 1.")
    if config["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")
    runs_dir = config["runs_dir"]
    if not isinstance(runs_dir, str) or not runs_dir.strip():
        raise ValueError("runs_dir must be a directory path.")
    for key, value in config["data"].items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"data.{key} must be a file path.")
        if not (PROJECT_ROOT / value).is_file():
            raise ValueError(f"File specified by data.{key} was not found: {value}")

    model = config["model"]
    channels = model["channels"]
    if (
        not isinstance(channels, list)
        or not channels
        or not all(_positive_int(channel) for channel in channels)
    ):
        raise ValueError("model.channels must be a nonempty list of positive integers.")
    if not _positive_int(model["kernel_size"]):
        raise ValueError("model.kernel_size must be a positive integer.")
    dropout = model["dropout"]
    if not _number(dropout) or not 0 <= dropout <= 1:
        raise ValueError("model.dropout must be between 0 and 1.")

    optimizer = config["optimizer"]
    learning_rate = optimizer["learning_rate"]
    if not _number(learning_rate) or learning_rate <= 0:
        raise ValueError("optimizer.learning_rate must be positive and finite.")
    weight_decay = optimizer["weight_decay"]
    if not _number(weight_decay) or weight_decay < 0:
        raise ValueError("optimizer.weight_decay must be nonnegative and finite.")
    for key, value in config["training"].items():
        if not _positive_int(value):
            raise ValueError(f"training.{key} must be a positive integer.")

    stopping = config["early_stopping"]
    if stopping["monitor"] not in ("val_macro_f1", "val_loss"):
        raise ValueError("early_stopping.monitor must be 'val_macro_f1' or 'val_loss'.")
    if stopping["mode"] not in ("max", "min"):
        raise ValueError("early_stopping.mode must be 'max' or 'min'.")
    if not _positive_int(stopping["patience"]):
        raise ValueError("early_stopping.patience must be a positive integer.")
    min_delta = stopping["min_delta"]
    if not _number(min_delta) or min_delta < 0:
        raise ValueError("early_stopping.min_delta must be nonnegative and finite.")
    return config


def resolve_device(setting: str) -> torch.device:
    if setting == "auto":
        setting = "cuda" if torch.cuda.is_available() else "cpu"
    if setting == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA was requested but is unavailable in this PyTorch environment."
        )
    return torch.device(setting)
