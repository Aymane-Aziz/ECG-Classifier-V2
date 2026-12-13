import numpy as np
import torch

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
    
    