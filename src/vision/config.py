"""Typed settings, loaded from one YAML file.

Why not plain dictionaries: a typo such as ``coreset_ration`` in a dictionary is silently ignored
and the run uses a default. Here an unknown key or an out-of-range value stops the run at once.
"""

import random
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
THRESHOLDS = PROJECT_ROOT / "results" / "thresholds.json"
ONNX_FOLDER = PROJECT_ROOT / "models" / "onnx"

_DATA_PATHS = ("archive", "root", "manifest", "splits", "same_part_pairs")

Fraction = Annotated[float, Field(gt=0, lt=1)]
LayerName = Literal["layer1", "layer2", "layer3", "layer4"]


class _Section(BaseModel):
    """Base for all sections: no unknown keys, and no changes after loading."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Section):
    """Where the dataset is, and which categories the demo focuses on."""

    archive: Path
    root: Path
    manifest: Path
    splits: Path
    same_part_pairs: Path
    focus_categories: tuple[str, ...] = Field(min_length=1)


class ImageConfig(_Section):
    """Resize to ``resize`` pixels, then cut the central ``crop`` pixels."""

    resize: int = Field(gt=0)
    crop: int = Field(gt=0)

    @model_validator(mode="after")
    def _crop_fits(self) -> Self:
        if self.crop > self.resize:
            raise ValueError(f"crop ({self.crop}) is larger than resize ({self.resize})")
        return self


class PatchCoreConfig(_Section):
    """PatchCore settings. They are fixed before the benchmark and not tuned on its results."""

    backbone: str
    weights: str
    layers: tuple[LayerName, ...] = Field(min_length=1)
    neighbourhood: int = Field(gt=0)
    coreset_ratio: float = Field(gt=0, le=1)
    projection_size: int = Field(gt=0)
    smoothing_sigma: float = Field(gt=0)

    @model_validator(mode="after")
    def _neighbourhood_is_odd(self) -> Self:
        if self.neighbourhood % 2 == 0:
            raise ValueError("neighbourhood must be odd, so that it has a centre patch")
        return self


class SplitConfig(_Section):
    """How images are divided. The held-out part is what calibration leaves over."""

    good_validation_fraction: Fraction
    calibration_fraction: Fraction
    supervised_validation_fraction: Fraction


class SupervisedConfig(_Section):
    """The fine-tuned classifier. Like PatchCore's, these settings are fixed beforehand."""

    backbone: str
    weights: str | None  # None means random weights, for tests
    steps: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    max_rotation_degrees: float = Field(ge=0, lt=5)  # more would show the edge of the photo
    max_shift: float = Field(ge=0, lt=0.03)
    max_brightness_change: float = Field(ge=0, lt=1)
    max_contrast_change: float = Field(ge=0, lt=1)
    quarter_turn_categories: tuple[str, ...]
    type_naming_categories: tuple[str, ...]


class LocalisationConfig(_Section):
    """How anomaly maps become boxes."""

    min_area: int = Field(gt=0)


class CalibrationConfig(_Section):
    """The rule for choosing the accept/reject threshold."""

    max_false_reject_rate: Fraction


class Config(_Section):
    """All settings of the project."""

    seed: int = Field(ge=0, lt=2**32)
    data: DataConfig
    image: ImageConfig
    patchcore: PatchCoreConfig
    splits: SplitConfig
    supervised: SupervisedConfig
    localisation: LocalisationConfig
    calibration: CalibrationConfig


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """Read and check a YAML settings file. Relative data paths start at the project root."""
    config = Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    # Joining with an absolute path returns that path, so absolute roots are left alone.
    paths = {name: PROJECT_ROOT / getattr(config.data, name) for name in _DATA_PATHS}
    data = config.data.model_copy(update=paths)
    return config.model_copy(update={"data": data})


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and GPU), so a repeated run draws the same numbers.

    Different hardware or library versions can still give slightly different results.
    """
    import torch  # only here, because the API reads settings but has no PyTorch

    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - libraries such as scikit-learn use this global state
    torch.manual_seed(seed)
