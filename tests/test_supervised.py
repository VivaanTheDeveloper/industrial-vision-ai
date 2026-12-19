import numpy as np
import pandas as pd
import pytest
import torch
from torchvision.models import get_model

from vision import supervised_comparison
from vision.calibration import score_threshold
from vision.config import load_config
from vision.data.datasets import InspectionDataset
from vision.data.manifest import build_manifest
from vision.models.supervised import augment, fit_classifier, normalise, predict
from vision.supervised_comparison import (
    CategoryExperiment,
    assign_folds,
    choose_images,
    load_pixels,
    summarise,
)
from vision.train import fit_category


@pytest.fixture
def settings():
    return load_config().supervised.model_copy(update={"weights": None, "steps": 12})


@pytest.fixture
def still(settings):
    """Settings without any random change."""
    names = ("max_rotation_degrees", "max_shift", "max_brightness_change", "max_contrast_change")
    return settings.model_copy(update=dict.fromkeys(names, 0.0))


def test_augment_without_changes_is_the_central_crop(still):
    images = torch.rand(2, 3, 64, 64)
    changed = augment(images, 48, still, False, torch.Generator())
    assert torch.allclose(changed, images[..., 8:56, 8:56], atol=1e-4)


def test_quarter_turns_never_mirror(still):
    image = torch.rand(1, 3, 64, 64)
    centre = image[0, :, 8:56, 8:56]
    allowed = [torch.rot90(centre, k, (1, 2)) for k in range(4)]
    turned = augment(image.expand(40, -1, -1, -1), 48, still, True, torch.Generator())
    matches = np.array([[torch.allclose(t, a, atol=1e-3) for a in allowed] for t in turned])
    assert (matches.sum(axis=1) == 1).all()
    assert matches.any(axis=0).all()  # all four directions occur


def test_augment_never_shows_the_border(settings):
    images = torch.zeros(200, 3, 256, 256)
    images[..., :3, :] = images[..., -3:, :] = images[..., :, :3] = images[..., :, -3:] = 1
    assert augment(images, 224, settings, True, torch.Generator()).max() == 0


def test_training_learns_and_repeats(settings):
    settings = settings.model_copy(update={"batch_size": 8, "learning_rate": 1e-3, "steps": 15})
    images = torch.randint(0, 60, (24, 3, 48, 48), dtype=torch.uint8)
    labels = np.array([0] * 18 + [1] * 6)
    images[18:, 0] += 150
    first, second = (
        predict(fit_classifier(images, labels, settings, 32, False, 3, "cpu"), images, 32)
        for _ in range(2)
    )
    assert np.allclose(first, second, atol=1e-4)
    assert (first.argmax(axis=1) == labels).mean() > 0.9


def test_classifier_sees_the_same_pixels_as_patchcore(tiny_dataset):
    config = load_config()
    data = config.data.model_copy(update={"root": tiny_dataset})
    rows = build_manifest(tiny_dataset)
    pixels = load_pixels(rows, config.model_copy(update={"data": data}))
    ours = normalise(pixels[..., 16:240, 16:240].float() / 255)
    theirs = InspectionDataset(rows, tiny_dataset, config.image)
    assert torch.allclose(ours[0], theirs[0]["image"], atol=1e-5)


def test_score_threshold():
    assert score_threshold(range(1, 41), 0.05) == 38
    assert score_threshold([3, 1, 2], 0.05) == 3


@pytest.fixture
def rows():
    types = ["good"] * 18 + ["dent"] * 10 + ["scratch"] * 10 + ["combined"] * 5
    parts = ["fit"] * 5 + ["validation"] * 3 + ["calibration"] * 35
    return pd.DataFrame({"defect_type": types, "part": parts})


def test_folds_spread_types_and_keep_parts_together(rows):
    groups = np.arange(len(rows))
    assert (
        pd.crosstab(rows["defect_type"][8:], assign_folds(rows, groups, seed=0)[8:])
        .loc["scratch"]
        .tolist()
        == [2] * 5
    )
    groups[19] = groups[18]
    folds = assign_folds(rows, groups, seed=0)
    assert set(folds[:8]) == {-1}
    assert folds[18] == folds[19]


def test_a_left_out_type_is_never_trained_on(rows):
    groups = np.arange(len(rows))
    groups[28] = groups[18]  # this part was photographed with a dent and again with a scratch
    folds = assign_folds(rows, groups, seed=0)
    train, test = choose_images(rows, folds, groups, 0, "dent")
    assert not (train & test).any()
    assert set(rows["defect_type"][train]) == {"good", "scratch"}
    assert test[rows["defect_type"] == "dent"].all()
    assert not train[28]
    assert not (train | test)[rows["part"] == "validation"].any()
    assert (test & (rows["defect_type"] == "good")).any()


def test_folds_train_on_all_types(rows):
    groups = np.arange(len(rows))
    folds = assign_folds(rows, groups, seed=0)
    train, test = choose_images(rows, folds, groups, 0, None)
    assert set(rows["defect_type"][train]) == {"good", "dent", "scratch", "combined"}
    assert (test == (folds == 0)).all()
    assert (train | test).sum() == 40  # everything except the three validation images


def test_whole_comparison(tiny_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vision.models.backbone.get_model", lambda name, weights: get_model("resnet18")
    )
    monkeypatch.setattr(supervised_comparison, "FOLDS", 2)
    monkeypatch.setattr(supervised_comparison, "TABLE", tmp_path / "table.md")
    monkeypatch.setattr(supervised_comparison, "bank_path", lambda _: tmp_path / "bank.pt")
    config = load_config()
    quick = config.supervised.model_copy(update={"weights": None, "steps": 1, "batch_size": 2})
    data = config.data.model_copy(update={"root": tiny_dataset})
    config = config.model_copy(update={"data": data, "supervised": quick})
    images = build_manifest(tiny_dataset)
    images["part"] = np.where(images["split"] == "train", "fit", "calibration")
    images.loc[images["path"].str.endswith("train/good/003.png"), "part"] = "validation"

    torch.manual_seed(0)
    model = fit_category(images, config, "cpu")
    model.save(tmp_path / "bank.pt")
    pairs = pd.DataFrame({"path_a": [], "path_b": []})

    experiment = CategoryExperiment(images, pairs, config, "cpu")
    runs = [(0, None), (1, None), (0, "scratch"), (0, "missing_hole")]
    result = summarise(pd.concat([experiment.run(*run) for run in runs]))
    assert result["seen"]["patchcore"]["defects"] == 4
    assert result["seen"]["patchcore"]["good_parts"] == 2
    assert result["unseen"]["scratch"]["images"] == 2
    # PatchCore does not learn from defects, so leaving a type out changes nothing.
    row = result["unseen"]["scratch"]["patchcore"]
    assert row["caught_when_seen"] == row["caught_when_unseen"]

    names = experiment.name_types()
    assert names["images"] == 4
    supervised_comparison.write_table({"washer": result}, {"washer": names})
    assert "| washer | scratch | 2 |" in (tmp_path / "table.md").read_text()

    images.loc[0, "part"] = "held_out"
    with pytest.raises(ValueError, match="held-out"):
        CategoryExperiment(images, pairs, config, "cpu")
