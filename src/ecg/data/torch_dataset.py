import torch
from torch.utils.data import Dataset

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