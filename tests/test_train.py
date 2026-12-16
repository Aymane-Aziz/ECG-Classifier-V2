import csv

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, TensorDataset

from ecg.data import torch_dataset
from ecg.train import evaluate_epoch, fit, fit_from_config, train_one_epoch


def test_evaluate_epoch_uses_eval_without_gradients_and_weights_loss_by_batch_size():
    logits = torch.tensor([[4.0, 0.0], [1.0, 3.0], [4.0, 0.0]])
    targets = torch.tensor([0, 1, 1])
    loader = DataLoader(TensorDataset(logits, targets), batch_size=2)
    model = nn.Identity()
    modes = []

    def record_modes(module, _inputs, _output):
        modes.append((module.training, torch.is_grad_enabled()))

    model.register_forward_hook(record_modes)
    result = evaluate_epoch(model, loader, device="cpu")

    assert modes == [(False, False), (False, False)]
    assert result.loss == pytest.approx(cross_entropy(logits, targets).item())
    np.testing.assert_array_equal(result.labels, targets.numpy())
    np.testing.assert_allclose(result.probabilities, logits.softmax(dim=1).numpy())


def test_train_one_epoch_updates_weights_and_returns_all_predictions():
    waveforms = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    targets = torch.tensor([0, 1, 0])
    loader = DataLoader(TensorDataset(waveforms, targets), batch_size=2)
    model = nn.Linear(2, 2, bias=False).eval()
    with torch.no_grad():
        model.weight.zero_()
    initial_weights = model.weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    result = train_one_epoch(model, loader, optimizer, device="cpu")

    assert model.training
    assert not torch.equal(model.weight, initial_weights)
    assert np.isfinite(result.loss)
    np.testing.assert_array_equal(result.labels, targets.numpy())
    assert result.probabilities.shape == (3, 2)
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0)


def test_fit_logs_one_row_per_epoch_with_nsv_f1_and_five_class_recall(tmp_path):
    waveforms = torch.eye(5)
    targets = torch.tensor([0, 1, 2, 3, 0])
    loader = DataLoader(TensorDataset(waveforms, targets), batch_size=3)
    model = nn.Linear(5, 5, bias=False)
    with torch.no_grad():
        model.weight.copy_(waveforms)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    history_path = fit(
        model, loader, loader, optimizer, "cpu", epochs=2, run_dir=tmp_path
    )

    with history_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    assert history_path.name == "history.csv"
    assert [row["epoch"] for row in rows] == ["1", "2"]
    for row in rows:
        assert float(row["val_macro_f1"]) == pytest.approx(8 / 9)
        assert float(row["val_recall_N"]) == 0.5
        assert float(row["val_recall_F"]) == 1.0
        assert row["val_recall_Q"] == ""
        assert float(row["train_loss"]) == float(row["val_loss"])
        assert float(row["learning_rate"]) == 0.0
        assert float(row["epoch_seconds"]) > 0


def test_fit_from_config_repeats_metrics_with_the_same_seed(monkeypatch, tmp_path):
    waveforms = torch.arange(12 * 16, dtype=torch.float32).reshape(12, 1, 16) / 100
    targets = torch.arange(12) % 5
    dataset = TensorDataset(waveforms, targets)
    monkeypatch.setattr(
        torch_dataset,
        "build_train_val_datasets",
        lambda: (dataset, dataset, (0.0, 1.0)),
    )
    config = {
        "seed": 42,
        "model": {"channels": [4], "kernel_size": 3, "dropout": 0.3},
        "optimizer": {"learning_rate": 0.002, "weight_decay": 0.001},
        "training": {"batch_size": 4},
    }

    histories = []
    for run in ("first", "second"):
        history = fit_from_config(config, "cpu", epochs=2, run_dir=tmp_path / run)
        with history.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row.pop("epoch_seconds")
            assert float(row["learning_rate"]) == config["optimizer"]["learning_rate"]
        histories.append(rows)

    assert len(histories[0]) == 2
    assert histories[0] == histories[1]
