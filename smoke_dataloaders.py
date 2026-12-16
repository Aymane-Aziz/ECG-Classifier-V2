from pathlib import Path
from time import perf_counter
from collections.abc import Sized
from typing import cast

import yaml

from ecg.data.torch_dataset import build_train_val_loaders

config_path = Path("configs/cnn_base.yaml")
config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
batch_size = config["training"]["batch_size"]

train_loader, validation_loader, norm = build_train_val_loaders(batch_size)

for name, loader in (("train", train_loader), ("validation", validation_loader)):
    waveforms, labels = next(iter(loader))
    print(name, tuple(waveforms.shape), tuple(labels.shape))
    assert waveforms.shape == (batch_size, 1, 200)
    assert labels.shape == (batch_size,)

start = perf_counter()
beats_seen = 0

for _, labels in train_loader:
    beats_seen += len(labels)

elapsed = perf_counter() - start
assert beats_seen == len(cast(Sized, train_loader.dataset))
print(f"One training pass: {beats_seen:,} beats in {elapsed:.2f} seconds")