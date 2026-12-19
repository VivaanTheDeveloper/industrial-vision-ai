import numpy as np
import pandas as pd
import pytest
from PIL import Image

from vision import shortcuts
from vision.shortcuts import FEATURES, build_report, trivial_features


def test_trivial_features(tmp_path):
    pixels = np.full((512, 512), 50, np.uint8)
    pixels[200:300, 300:500] = 200  # a bright part, right of the middle
    Image.fromarray(pixels).save(tmp_path / "part.png")
    found = trivial_features(tmp_path / "part.png")
    assert set(found) == set(FEATURES)
    assert found["corner_brightness"] == 50
    assert found["centre_x"] == pytest.approx(200, abs=1)
    assert found["centre_y"] == pytest.approx(125, abs=1)


def test_report_finds_a_planted_shortcut(monkeypatch):
    monkeypatch.setattr(shortcuts, "SHUFFLES", 20)
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.normal(size=(180, len(FEATURES))), columns=FEATURES)
    table["category"] = "screw"
    table["split"] = ["train"] * 80 + ["test"] * 100
    table["label"] = ["good"] * 130 + ["defect"] * 50
    table.loc[table["label"] == "defect", "corner_brightness"] += 4

    result = build_report(table, seed=0)["screw"]
    assert result["defect"]["auroc"] > 0.95
    assert result["defect_background_only"]["auroc"] > 0.95
    assert result["defect"]["luck_95"] < 0.8
    assert result["session"]["auroc"] < 0.7  # both groups are good and drawn the same way
