import json

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from vision.config import load_config
from vision.inference import Inspector
from vision.synthetic import draw_washer


class FakeModel:
    """Finds dark spots. Takes the place of PatchCore."""

    def __init__(self, *_):
        self.loaded = []

    def load(self, category):
        self.loaded.append(category)

    def bank_shape(self, _):
        return 1000, 1536

    def __call__(self, images):
        maps = np.clip(-images.mean(axis=1), 0, None)
        return maps.max(axis=(1, 2)), maps


def picture(spot=False):
    pixels = np.full((256, 256, 3), 200, np.uint8)
    if spot:
        pixels[100:130, 60:100] = 0
    return Image.fromarray(pixels)


@pytest.fixture
def inspector(tmp_path, monkeypatch):
    """Inspects the categories "nut" and "washer". Only "nut" can name defect types."""
    monkeypatch.setattr("vision.inference.OnnxPatchCore", FakeModel)
    limits = {"image_threshold": 1.0, "pixel_threshold": 1.0, "model_sha256": "0123456789"}
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({"patchcore": {"washer": limits, "nut": limits}}))
    inspector = Inspector(load_config(), thresholds=path, models=tmp_path)
    inspector.type_names["nut"] = lambda image: "scratch"
    return inspector


@pytest.fixture
def small_dataset(tmp_path):
    """Settings that point to 20 washers: 8 good and 12 with a dent. One of each is not held out."""
    config = load_config()
    root = tmp_path / "images"
    root.mkdir()
    rows = []
    for i in range(20):
        label = "good" if i < 8 else "defect"
        picture(spot=label == "defect").save(root / f"{i}.png")
        part = "calibration" if i in (0, 8) else "held_out"
        rows.append((f"{i}.png", "washer", label, "good" if label == "good" else "dent", part))
    columns = ["path", "category", "label", "defect_type", "part"]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "splits.csv", index=False)
    data = config.data.model_copy(update={"root": root, "splits": tmp_path / "splits.csv"})
    return config.model_copy(update={"data": data})


@pytest.fixture
def tiny_dataset(tmp_path):
    """A dataset of drawn washers in MVTec's folder layout."""
    root = tmp_path / "mvtec"

    def save(path, image):
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), image)

    for seed in range(4):
        save(root / f"washer/train/good/{seed:03}.png", draw_washer("good", seed)[0])
    for seed in range(2):
        save(root / f"washer/test/good/{seed:03}.png", draw_washer("good", 10 + seed)[0])
        for defect in ("scratch", "missing_hole"):
            image, mask = draw_washer(defect, 20 + seed)
            save(root / f"washer/test/{defect}/{seed:03}.png", image)
            save(root / f"washer/ground_truth/{defect}/{seed:03}_mask.png", mask)
    return root
