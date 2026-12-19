import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from pydantic import ValidationError

from vision.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config, seed_everything


@pytest.fixture
def settings():
    return yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))


def write(folder: Path, settings: dict) -> Path:
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path


def test_default_config_loads():
    config = load_config()
    assert config.image.crop == 224
    assert config.patchcore.layers == ("layer2", "layer3")
    assert config.data.root == PROJECT_ROOT / "data" / "mvtec_ad"


def test_absolute_data_root_is_kept(tmp_path, settings):
    settings["data"]["root"] = str(tmp_path)
    assert load_config(write(tmp_path, settings)).data.root == tmp_path


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("patchcore", "coreset_ration", 0.1),  # typo
        ("patchcore", "coreset_ratio", 0),
        ("patchcore", "coreset_ratio", 1.5),
        ("patchcore", "neighbourhood", 4),
        ("patchcore", "layers", ["layer9"]),
        ("image", "crop", 300),
        ("splits", "calibration_fraction", 1.0),
        ("calibration", "max_false_reject_rate", -0.1),
    ],
)
def test_bad_settings_are_rejected(tmp_path, settings, section, key, value):
    settings[section][key] = value
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, settings))


def test_config_cannot_be_changed():
    with pytest.raises(ValidationError):
        load_config().seed = 1


def test_same_seed_gives_same_numbers():
    def draw():
        seed_everything(7)
        return random.random(), np.random.rand(), torch.rand(1).item()  # noqa: NPY002

    assert draw() == draw()
