"""Check that the CNN can memorize one fixed batch of training beats."""

import numpy as np
import torch
import yaml
from torch.nn.functional import cross_entropy
from torch.utils.data import default_collate

from ecg.data.beat_dataset import PROJECT_ROOT
from ecg.data.torch_dataset import CLASS_ORDER, build_train_val_datasets
from ecg.models.cnn1d import CNN1D


@torch.no_grad()
def score_batch(model, waveforms, targets):
    logits = model(waveforms)
    loss = cross_entropy(logits, targets).item()
    correct = (logits.argmax(dim=1) == targets).sum().item()
    return loss, correct


def main() -> None:
    seed = 42
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    beats_per_class = 8
    steps = 300

    train_dataset, _, _ = build_train_val_datasets()
    indices = [
        index
        for label in CLASS_ORDER
        for index in rng.choice(
            np.flatnonzero(train_dataset.labels == label),
            size=beats_per_class,
            replace=False,
        )
    ]
    waveforms, targets = default_collate([train_dataset[index] for index in indices])
    batch_size = len(targets)

    config_path = PROJECT_ROOT / "configs" / "cnn_base.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_config = {**config["model"], "dropout": 0.0}
    model = CNN1D(**model_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0)

    model.eval()
    initial_loss, initial_correct = score_batch(model, waveforms, targets)
    print(f"Fixed batch: {batch_size} training beats, {beats_per_class} per class")
    print(f"Initial loss: {initial_loss:.4f} ({initial_correct}/{batch_size} correct)")

    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        logits = model(waveforms)
        loss = cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(f"Step {step}: training loss {loss.item():.4f}", flush=True)

    model.eval()
    final_loss, final_correct = score_batch(model, waveforms, targets)
    print(f"Final loss: {final_loss:.4f} ({final_correct}/{batch_size} correct)")
    if not (final_loss <= 0.05 and final_correct == batch_size):
        raise RuntimeError("The CNN did not memorize the fixed training batch.")


if __name__ == "__main__":
    main()
