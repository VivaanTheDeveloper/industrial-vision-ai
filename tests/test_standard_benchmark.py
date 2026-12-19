from torchvision.models import get_model

from vision.config import load_config
from vision.data.manifest import build_manifest
from vision.standard_benchmark import run_category, write_table


def test_run_category_and_table(tiny_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vision.models.backbone.get_model", lambda name, weights: get_model("resnet18")
    )
    config = load_config()
    config = config.model_copy(
        update={"data": config.data.model_copy(update={"root": tiny_dataset})}
    )
    result = run_category(build_manifest(tiny_dataset), config, "cpu")
    assert result["train_images"] == 4
    assert result["test_images"] == 6
    assert result["bank_patches"] == 4 * 784 // 10
    assert 0 <= result["patchcore_aupro"] <= 1

    almost = result | {"patchcore_image_auroc": 0.9995}
    write_table({"tile": almost, "washer": almost}, tmp_path / "table.md")
    text = (tmp_path / "table.md").read_text()
    assert "| washer |" in text
    assert "99.95" in text  # not rounded up to a perfect 100
