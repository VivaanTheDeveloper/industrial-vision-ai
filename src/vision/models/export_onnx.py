"""Export PatchCore to ONNX, for use without PyTorch.

Two network files and one memory bank per category:
* ``features.onnx`` describes patches: the pretrained network, averaging and joining of layers.
* ``search.onnx`` finds the nearest stored patch. The memory bank is an input, not part of the
  file, so one file serves all categories.

Enlarging and smoothing the map stays in ``onnx_model.py``, where OpenCV does it.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vision.config import ONNX_FOLDER, THRESHOLDS, load_config
from vision.freeze import classifier_path, file_hash, load_classifier
from vision.models.patchcore import PatchCore
from vision.train import bank_path


class Describe(nn.Module):
    """The first half of PatchCore, as a network of its own."""

    def __init__(self, model: PatchCore) -> None:
        """Wrap a detector."""
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Describe every patch."""
        return self.model.embed(images)


class Search(nn.Module):
    """Nearest-neighbour search for one image.

    ONNX has no operation like ``torch.cdist``. This uses |a - b|^2 = |a|^2 + |b|^2 - 2ab, where the
    expensive part is one large matrix product.
    """

    def forward(self, features: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        """Return the distance of each patch to its nearest neighbour, shape (1, height, width)."""
        _, length, height, width = features.shape
        patches = features.reshape(length, -1).T
        squares = (patches**2).sum(1, keepdim=True) + (bank**2).sum(1) - 2 * patches @ bank.T
        # Rounding can give a tiny negative number, which has no square root.
        return squares.amin(1).clamp(min=0).sqrt().reshape(1, height, width)


def export_networks(model: PatchCore, folder: Path, crop: int) -> None:
    """Write both network files and the settings they belong to."""
    folder.mkdir(parents=True, exist_ok=True)
    model = model.cpu()
    # Two images, because the exporter would treat a batch size of one as fixed.
    images = torch.rand(2, 3, crop, crop)
    with torch.inference_mode():
        features = model.embed(images)
    torch.onnx.export(
        Describe(model).eval(),
        (images,),
        folder / "features.onnx",
        input_names=["images"],
        output_names=["features"],
        dynamic_shapes={"images": {0: torch.export.Dim("count")}},
        external_data=False,
        dynamo=True,
        verbose=False,  # its messages contain symbols that a Windows console cannot show
    )
    torch.onnx.export(
        Search().eval(),
        (features[:1], torch.rand(50, features.shape[1])),
        folder / "search.onnx",
        input_names=["features", "bank"],
        output_names=["distances"],
        dynamic_shapes={"features": None, "bank": {0: torch.export.Dim("stored")}},
        external_data=False,
        dynamo=True,
        verbose=False,  # its messages contain symbols that a Windows console cannot show
    )
    settings = json.dumps(model.config.model_dump(mode="json"), indent=2) + "\n"
    (folder / "settings.json").write_text(settings, encoding="utf-8", newline="\n")


def export_bank(model: PatchCore, category: str, folder: Path) -> None:
    """Write the memory bank of one category."""
    path = folder / "banks" / f"{category}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, model.bank.cpu().numpy().astype(np.float16))


def export_type_namer(model: nn.Module, names: list[str], folder: Path, category: str) -> None:
    """Write the classifier that suggests a defect type, together with the names."""
    path = folder / "types" / f"{category}.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    program = torch.onnx.export(
        model.cpu().eval(),
        (torch.rand(1, 3, 224, 224),),
        input_names=["image"],
        output_names=["outputs"],
        dynamo=True,
        verbose=False,
    )
    program.model.metadata_props["names"] = json.dumps(names)
    program.save(path, external_data=False)


def main() -> None:
    """Export everything. Only memory banks that passed the final test are accepted."""
    config = load_config()
    model = PatchCore(config.patchcore)
    export_networks(model, ONNX_FOLDER, config.image.crop)
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    frozen = thresholds["patchcore"]
    for category, entry in frozen.items():
        if file_hash(bank_path(category)) != entry["model_sha256"]:
            raise SystemExit(f"The memory bank of {category} is not the tested one")
        model.load(bank_path(category))
        export_bank(model, category, ONNX_FOLDER)
    for category in config.supervised.type_naming_categories:
        path = classifier_path(f"{category}_types")
        if file_hash(path) != thresholds["supervised"][category]["types_model_sha256"]:
            raise SystemExit(f"The type classifier of {category} is not the tested one")
        export_type_namer(*load_classifier(path, config, "cpu"), ONNX_FOLDER, category)
    total = sum(path.stat().st_size for path in ONNX_FOLDER.rglob("*") if path.is_file())
    print(f"Wrote {ONNX_FOLDER}: {total / 1024**2:.0f} MB for {len(frozen)} categories")


if __name__ == "__main__":
    main()
