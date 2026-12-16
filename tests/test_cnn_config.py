import pytest
import yaml

from ecg.cnn_config import load_config, resolve_device
from ecg.data.beat_dataset import PROJECT_ROOT


@pytest.fixture
def config_and_path(tmp_path):
    path = PROJECT_ROOT / "configs" / "cnn_base.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in config["data"]:
        input_path = tmp_path / key
        input_path.touch()
        config["data"][key] = str(input_path)
    return config, tmp_path / "config.yaml"


def test_load_config_accepts_the_base_schema(config_and_path):
    config, path = config_and_path
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert load_config(path) == config


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            {"batch_size": 64, "epochs": 3, "epoch": 3},
            "Unknown keys in training: epoch",
        ),
        ({"batch_size": 64}, "Missing keys in training: epochs"),
        (
            {"batch_size": True, "epochs": 3},
            r"training\.batch_size must be a positive integer",
        ),
    ],
)
def test_load_config_rejects_invalid_training_settings(
    config_and_path, settings, message
):
    config, path = config_and_path
    config["training"] = settings
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_auto_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert str(resolve_device("auto")) == "cpu"
    with pytest.raises(ValueError, match="CUDA was requested"):
        resolve_device("cuda")
