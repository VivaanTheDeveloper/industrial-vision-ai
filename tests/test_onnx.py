import subprocess
import sys

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.models import get_model

from vision import benchmark
from vision.config import load_config
from vision.data.transforms import prepare_image
from vision.models.export_onnx import export_bank, export_networks
from vision.models.patchcore import PatchCore
from vision.onnx_agreement import TOLERANCE, compare
from vision.onnx_model import OnnxPatchCore
from vision.synthetic import draw_washer


def washers(kind, seeds):
    size = load_config().image
    photos = [Image.fromarray(draw_washer(kind, seed)[0][..., ::-1]) for seed in seeds]
    return photos, np.stack([prepare_image(photo, size) for photo in photos])


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """A small untrained PatchCore and its export."""
    torch.manual_seed(0)
    config = load_config().patchcore.model_copy(update={"backbone": "resnet18"})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "vision.models.backbone.get_model", lambda name, weights: get_model("resnet18")
        )
        model = PatchCore(config)
    model.fit([torch.from_numpy(washers("good", range(4))[1])], seed=0)
    # Banks are saved in half precision, so compare with a bank that went through the same.
    model.bank = model.bank.half().float()
    folder = tmp_path_factory.mktemp("onnx")
    export_networks(model, folder, 224)
    export_bank(model, "washer", folder)
    exported = OnnxPatchCore(folder, config)
    return model, exported, folder


def test_same_answers_as_pytorch(models):
    model, exported, _ = models
    exported.load("washer")
    for count in (1, 3):  # the batch size is not fixed
        _, images = washers("scratch", range(10, 10 + count))
        ours = [part.numpy() for part in model(torch.from_numpy(images))]
        theirs = exported(images)
        limits = {"image_threshold": 1.0, "pixel_threshold": 1.0, "min_area": 10}
        result = compare(ours, theirs, limits)
        assert result["largest_score_difference"] < TOLERANCE
        assert result["largest_map_difference"] < TOLERANCE
        assert result["different_decisions"] == 0


def test_compare_notices_differences():
    maps = np.zeros((2, 10, 10), np.float32)
    other = maps.copy()
    other[0, 2:6, 2:6] = 3
    limits = {"image_threshold": 1.0, "pixel_threshold": 1.0, "min_area": 4}
    result = compare((np.array([0.5, 2]), maps), (np.array([1.5, 2]), other), limits)
    assert result["different_decisions"] == result["different_box_counts"] == 1
    assert result["largest_map_difference"] == 3


def test_refuses_other_settings_and_an_empty_bank(models, tmp_path):
    _, exported, folder = models
    with pytest.raises(FileNotFoundError, match="make export"):
        OnnxPatchCore(tmp_path, load_config().patchcore)
    config = load_config().patchcore
    with pytest.raises(ValueError, match="different PatchCore settings"):
        OnnxPatchCore(folder, config)
    fresh = OnnxPatchCore(folder, config.model_copy(update={"backbone": "resnet18"}))
    with pytest.raises(RuntimeError, match="No memory bank"):
        fresh(washers("good", [0])[1])


def test_runs_without_pytorch():
    """The API image has no PyTorch, so nothing on this path may import it."""
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import api.main, dashboard.app, vision.stream\n"
        "from vision.config import load_config; load_config()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_benchmark_measures_every_step(models, tmp_path, monkeypatch):
    model, exported, _ = models
    exported.load("washer")
    config = load_config()
    photos, _ = washers("good", range(3))
    runtimes = {}
    for name, stages in (
        ("torch", benchmark.torch_stages(model)),
        ("onnx", benchmark.onnx_stages(exported)),
    ):
        table = benchmark.time_stages(photos, stages, config, warm_up=1)
        assert table.shape == (3, 5)
        assert (table > 0).all().all()
        runtimes[name] = benchmark.summarise(table)
        assert runtimes[name]["p50_ms"] <= runtimes[name]["p95_ms"]

    monkeypatch.setattr(benchmark, "TABLE", tmp_path / "speed.md")
    benchmark.write_table(
        {
            "images": 3,
            "category": "washer",
            "image_size": "224 x 224",
            "bank_patches": 313,
            "bank_megabytes": 0.5,
            "hardware": benchmark.hardware(),
            "runtimes": runtimes,
            "bank_sizes": runtimes,
        }
    )
    assert "| onnx |" in (tmp_path / "speed.md").read_text()


def test_torch_steps_equal_the_real_model(models):
    model, _, _ = models
    _, images = washers("stain", [5])
    network, search, finish = benchmark.torch_stages(model)
    with torch.inference_mode():
        score, anomaly_map = finish(search(network(images)), 224)
    scores, maps = model(torch.from_numpy(images))
    assert score == pytest.approx(scores[0].item(), abs=1e-4)
    assert np.allclose(anomaly_map, maps[0].numpy(), atol=1e-4)
