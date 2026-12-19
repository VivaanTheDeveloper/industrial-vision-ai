import json

import numpy as np
import pandas as pd
import pytest
import torch
from torchvision.models import get_model

from vision import final_test, freeze
from vision.config import load_config
from vision.data.manifest import build_manifest
from vision.final_test import likely_range, operational
from vision.train import fit_category


def test_operational_counts():
    rows = pd.DataFrame(
        {"label": ["good"] * 4 + ["defect"] * 4, "defect_type": ["good"] * 4 + ["a", "a", "a", "b"]}
    )
    rejected = np.array([1, 0, 0, 0, 1, 1, 0, 1], bool)
    result = operational(rejected, rows)
    assert (result["defects_caught"], result["defects_missed"]) == (3, 1)
    assert result["recall"] == result["precision"] == 0.75
    assert result["escape_rate"] == result["false_reject_rate"] == 0.25
    assert result["caught_by_type"] == {"a": [2, 3], "b": [1, 1]}


def test_likely_range():
    # Known values of the Wilson interval.
    assert likely_range(10, 10) == pytest.approx([0.7225, 1.0], abs=1e-3)
    assert likely_range(5, 10) == pytest.approx([0.2366, 0.7634], abs=1e-3)
    assert likely_range(0, 0) == [0, 1]


@pytest.fixture
def project(tiny_dataset, tmp_path, monkeypatch):
    """A tiny project with splits and a memory bank, ready to be frozen."""
    monkeypatch.setattr(
        "vision.models.backbone.get_model", lambda name, weights: get_model("resnet18")
    )
    monkeypatch.setattr("vision.supervised_comparison.FOLDS", 2)
    monkeypatch.setattr(final_test, "UNSEEN_RUNS", 1)
    for module in (freeze, final_test):
        monkeypatch.setattr(module, "THRESHOLDS", tmp_path / "thresholds.json")
        monkeypatch.setattr(module, "classifier_path", lambda name: tmp_path / f"{name}_s1.pt")
    for module in ("freeze", "final_test", "supervised_comparison"):
        monkeypatch.setattr(f"vision.{module}.bank_path", lambda _: tmp_path / "bank.pt")
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(final_test, "RESULTS", tmp_path / "results")

    images = build_manifest(tiny_dataset)
    # Photo 000 of every test type is for calibration, photo 001 is held out.
    part = np.where(images["path"].str.endswith("000.png"), "calibration", "held_out")
    images["part"] = np.where(images["split"] == "train", "fit", part)
    images.loc[images["path"].str.endswith("train/good/003.png"), "part"] = "validation"
    images["supervised"] = images["part"].replace({"fit": "train", "calibration": "train"})
    images.to_csv(tmp_path / "splits.csv", index=False)
    (tmp_path / "pairs.csv").write_text("path_a,path_b\n")

    config = load_config()
    data = config.data.model_copy(
        update={
            "root": tiny_dataset,
            "splits": tmp_path / "splits.csv",
            "same_part_pairs": tmp_path / "pairs.csv",
            "focus_categories": ("washer",),
        }
    )
    update = {"weights": None, "steps": 1, "batch_size": 2, "type_naming_categories": ("washer",)}
    quick = config.supervised.model_copy(update=update)
    config = config.model_copy(update={"data": data, "supervised": quick})
    for module in (freeze, final_test):
        monkeypatch.setattr(module, "load_config", lambda: config)

    # Every backbone must get the same random weights, because real ones are the same each time.
    torch.manual_seed(0)
    network = get_model("resnet18").state_dict()

    def same_network(name, weights):
        model = get_model("resnet18")
        model.load_state_dict(network)
        return model

    monkeypatch.setattr("vision.models.backbone.get_model", same_network)
    fit_category(images, config, "cpu").save(tmp_path / "bank.pt")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return tmp_path


def test_freeze_and_final_test(project, monkeypatch):
    results = project / "results"
    read = []
    original = freeze.patchcore_outputs
    monkeypatch.setattr(
        freeze,
        "patchcore_outputs",
        lambda m, rows, c: read.extend(rows["part"]) or original(m, rows, c),
    )
    freeze.main()
    assert set(read) == {"calibration"}

    final_test.main(rehearsal=True)
    assert not (results / "final_test.json").exists()
    assert json.loads((results / "local/rehearsal.json").read_text())["images"] == "calibration"

    final_test.main(rehearsal=False)
    report = json.loads((results / "final_test.json").read_text())
    assert report["images"] == "held_out"
    assert report["patchcore"]["washer"]["defects"] == 2
    assert set(report["comparison"]["washer"]["type_unseen"]) == {"scratch", "missing_hole"}
    assert report["comparison"]["washer"]["type_naming"]["images"] == 2
    assert "| washer |" in (results / "final_test.md").read_text()

    # PatchCore's two code paths must agree: alone, and in the comparison.
    alone, compared = (
        report["patchcore"]["washer"],
        report["comparison"]["washer"]["types_known"]["patchcore"],
    )
    assert alone["caught_by_type"] == compared["caught_by_type"]

    # A second run must not replace the first.
    before = (results / "final_test.json").read_bytes()
    final_test.main(rehearsal=False)
    assert (results / "final_test.json").read_bytes() == before
    assert (results / "local/final_test_repeat.json").exists()


def test_final_test_refuses_changes(project):
    freeze.main()
    path = project / "thresholds.json"
    frozen = json.loads(path.read_text())

    changed = json.loads(path.read_text())
    changed["patchcore"]["washer"]["image_threshold"] *= 1.1
    path.write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match="was frozen"):
        final_test.main(rehearsal=False)

    frozen["patchcore"]["washer"]["model_sha256"] = "other"
    path.write_text(json.dumps(frozen))
    with pytest.raises(SystemExit, match="not the frozen file"):
        final_test.main(rehearsal=False)
