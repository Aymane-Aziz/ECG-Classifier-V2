import torch

from ecg.models.cnn1d import CNN1D


def test_cnn_returns_five_logits_per_beat():
    model = CNN1D(channels=(8, 16), kernel_size=3, dropout=0.0)

    logits = model(torch.randn(8, 1, 200))

    assert logits.shape == (8, 5)
    assert torch.isfinite(logits).all()


def test_cnn_eval_outputs_repeat_for_the_same_batch():
    model = CNN1D(channels=(8, 16), kernel_size=3, dropout=0.5).eval()
    waveforms = torch.randn(8, 1, 200)

    with torch.no_grad():
        first = model(waveforms)
        second = model(waveforms)

    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_cnn_training_dropout_changes_outputs():
    model = CNN1D(channels=(8, 16), kernel_size=3, dropout=0.5).train()
    waveforms = torch.randn(8, 1, 200)

    with torch.no_grad():
        first = model(waveforms)
        second = model(waveforms)

    assert not torch.equal(first, second)
