import numpy as np
import torch

from types import SimpleNamespace

from ecg.data import torch_dataset

from ecg.data.torch_dataset import BeatDataset

def test_beat_dataset_returns_one_waveform_and_target():
    dataset = BeatDataset(
        beats=np.full((1, 200), 14.0),
        labels=["V"],
        record_ids=["100"],
        norm=(10.0, 4.0)
                    )
    waveform, target = dataset[0]
    assert waveform.shape == (1, 200)
    assert waveform.dtype == torch.float32
    assert torch.isfinite(waveform).all()
    assert target.shape == ()
    assert target.dtype == torch.long
    assert target.item() == 2  # "V" is the third class in CLASS_ORDER, so its index is 2
    
def test_normalization_uses_train_only(monkeypatch):
    train = SimpleNamespace(
        beats=np.repeat([[1.0], [3.0]], 200, axis=1),
        labels=["N", "V"],
        record_ids=["100", "100"],
    )
    validation = SimpleNamespace(
        beats=np.full((1, 200), 10.0),
        labels=["S"],
        record_ids=["124"],
    )
    splits = {"train": train, "validation": validation}

    def fake_load_beat_split(split):
        return splits[split]

    monkeypatch.setattr(torch_dataset, "load_beat_split", fake_load_beat_split)

    train_dataset, validation_dataset, norm = torch_dataset.build_train_val_datasets()

    assert norm == (2.0, 1.0)
    assert (train_dataset.mean, train_dataset.std) == norm
    assert (validation_dataset.mean, validation_dataset.std) == norm

    waveform, _ = validation_dataset[0]
    torch.testing.assert_close(waveform, torch.full((1, 200), 8.0))   