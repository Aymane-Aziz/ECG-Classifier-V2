from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .beat_dataset import BEAT_ARCHIVE_PATH, DATA_CONFIG_PATH, load_beat_split

CLASS_ORDER = ("N", "S", "V", "F", "Q")
CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASS_ORDER)}


class BeatDataset(Dataset):
    def __init__(self, beats, labels, record_ids, norm):
        self.beats = beats
        self.labels = labels
        self.record_ids = record_ids
        self.mean, self.std = norm

    def __len__(self):
        return len(self.beats)

    def __getitem__(self, index):
        beat = self.beats[index]
        label = self.labels[index]

        normalized = (beat - self.mean) / self.std
        waveform = torch.as_tensor(normalized, dtype=torch.float32).unsqueeze(0)

        class_index = CLASS_TO_INDEX[label]
        target = torch.tensor(class_index, dtype=torch.long)

        return waveform, target


def build_train_val_datasets(
    *, config_path: Path = DATA_CONFIG_PATH, archive_path: Path = BEAT_ARCHIVE_PATH
):
    train = load_beat_split("train", config_path=config_path, archive_path=archive_path)
    validation = load_beat_split(
        "validation", config_path=config_path, archive_path=archive_path
    )

    norm = (train.beats.mean(), train.beats.std())
    train_dataset = BeatDataset(train.beats, train.labels, train.record_ids, norm)
    validation_dataset = BeatDataset(
        validation.beats, validation.labels, validation.record_ids, norm
    )

    return train_dataset, validation_dataset, norm


def build_train_val_loaders(
    batch_size,
    *,
    generator: torch.Generator | None = None,
    config_path: Path = DATA_CONFIG_PATH,
    archive_path: Path = BEAT_ARCHIVE_PATH,
):
    train_dataset, validation_dataset, norm = build_train_val_datasets(
        config_path=config_path, archive_path=archive_path
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    return train_loader, validation_loader, norm
