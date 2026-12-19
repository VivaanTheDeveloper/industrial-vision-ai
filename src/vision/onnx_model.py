"""Run PatchCore without PyTorch, using ONNX Runtime.

ONNX is a file format for networks. A model saved in it runs in many programs and languages. The
API needs only ONNX Runtime, which is far smaller than PyTorch.

All categories share one network file. A category adds only its memory bank.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from vision.config import PatchCoreConfig


class OnnxPatchCore:
    """The same detector as ``PatchCore``, for exported files."""

    def __init__(self, folder: Path, config: PatchCoreConfig) -> None:
        """Load the two networks. Refuse files that were exported with other settings."""
        if not (folder / "settings.json").is_file():
            raise FileNotFoundError(f"No exported models in {folder}. Run `make export` first")
        exported = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        if exported != config.model_dump(mode="json"):
            raise ValueError(f"{folder} was exported with different PatchCore settings")
        self.folder = folder
        self.sigma = config.smoothing_sigma
        providers = ["CPUExecutionProvider"]
        self.features = ort.InferenceSession(folder / "features.onnx", providers=providers)
        self.search = ort.InferenceSession(folder / "search.onnx", providers=providers)
        self.bank = np.empty((0, 0), np.float32)

    def load(self, category: str) -> None:
        """Load the memory bank of a category."""
        # Stored in half precision to save disk space. The search needs full precision.
        self.bank = np.load(self.folder / "banks" / f"{category}.npy").astype(np.float32)

    def bank_shape(self, category: str) -> tuple[int, int]:
        """Return the number and length of the stored patches, without loading them."""
        return np.load(self.folder / "banks" / f"{category}.npy", mmap_mode="r").shape

    # The three steps are separate so that the benchmark can time them.

    def describe(self, images: np.ndarray) -> np.ndarray:
        """Return one description per patch, shape (images, length, 28, 28)."""
        return self.features.run(None, {"images": images})[0]

    def find_nearest(self, features: np.ndarray) -> np.ndarray:
        """Return each patch's distance to the memory bank, shape (images, 28, 28)."""
        if not len(self.bank):
            raise RuntimeError("No memory bank. Call load() first.")
        # One image at a time: the table of all distances takes 50 MB or more per image.
        return np.concatenate(
            [
                self.search.run(None, {"features": one[None], "bank": self.bank})[0]
                for one in features
            ]
        )

    def finish(self, grid: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Turn distances into image scores and smooth anomaly maps of the given height, width."""
        radius = int(4 * self.sigma + 0.5)
        maps = [
            cv2.GaussianBlur(
                cv2.resize(one, size[::-1], interpolation=cv2.INTER_LINEAR),
                (2 * radius + 1, 2 * radius + 1),
                self.sigma,
                borderType=cv2.BORDER_REFLECT_101,
            )
            for one in grid
        ]
        return grid.max(axis=(1, 2)), np.stack(maps)

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Score prepared images, shape (images, 3, 224, 224), like ``PatchCore`` does."""
        return self.finish(self.find_nearest(self.describe(images)), images.shape[-2:])


class OnnxTypeNamer:
    """Guesses the kind of defect. A classifier that was trained on labelled defects.

    It always answers with one of the kinds it knows, even for a new kind. So its answer is only a
    suggestion, and it is asked only after PatchCore has rejected a part.
    """

    def __init__(self, path: Path) -> None:
        """Load an exported classifier. The names are stored inside the file."""
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.names = json.loads(self.session.get_modelmeta().custom_metadata_map["names"])

    def __call__(self, image: np.ndarray) -> str:
        """Return the most likely kind for one prepared image, shape (1, 3, 224, 224)."""
        return self.names[int(self.session.run(None, {"image": image})[0].argmax())]
