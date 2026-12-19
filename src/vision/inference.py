"""Inspect one part: from a photo to a decision. The live view and the API both use this.

It runs without PyTorch, unless the PyTorch engine is chosen.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from vision.config import ONNX_FOLDER, THRESHOLDS, Config
from vision.data.transforms import prepare_image, resize_and_crop
from vision.localisation import Box, draw_boxes, draw_heatmap, find_defects
from vision.onnx_model import OnnxPatchCore, OnnxTypeNamer

Engine = Literal["onnx", "torch"]


@dataclass(frozen=True)
class Inspection:
    """The result for one part. Positions are in the area that the model sees (224 x 224)."""

    category: str
    rejected: bool
    score: float
    threshold: float
    boxes: list[Box]
    peak: tuple[int, int]  # x and y of the most suspicious spot
    photo: np.ndarray  # RGB, cut to the area that the model sees
    anomaly_map: np.ndarray
    pixel_threshold: float
    latency_ms: float
    suggested_type: str | None = None  # only for rejected parts of some categories

    def heatmap(self, opacity: float = 0.5) -> np.ndarray:
        """Return the photo with the anomaly map on top."""
        return draw_heatmap(self.photo, self.anomaly_map, self.pixel_threshold, opacity)

    def marked_photo(self) -> np.ndarray:
        """Return the photo with the boxes, or a small box at the worst spot if there are none."""
        boxes = self.boxes
        if self.rejected and not boxes:
            boxes = [Box(max(0, self.peak[0] - 8), max(0, self.peak[1] - 8), 17, 17, self.score)]
        return draw_boxes(self.photo, boxes)


class Inspector:
    """Loads the models and thresholds once, then inspects parts of any category."""

    def __init__(
        self,
        config: Config,
        engine: Engine = "onnx",
        thresholds: Path = THRESHOLDS,
        models: Path = ONNX_FOLDER,
    ) -> None:
        """Load the network. Memory banks are loaded when a category is first needed."""
        self.config = config
        self.engine = engine
        self.thresholds = json.loads(thresholds.read_text(encoding="utf-8"))["patchcore"]
        if engine == "onnx":
            self.model = OnnxPatchCore(models, config.patchcore)
        else:
            from vision.torch_engine import TorchEngine  # the API has no PyTorch

            self.model = TorchEngine(config.patchcore)
        self.type_names = {
            path.stem: OnnxTypeNamer(path) for path in sorted((models / "types").glob("*.onnx"))
        }
        self.category: str | None = None

    @property
    def categories(self) -> list[str]:
        """Return the categories with a tested threshold."""
        return sorted(self.thresholds)

    def bank_shape(self, category: str) -> tuple[int, int]:
        """Return the number and length of the stored patches."""
        return self.model.bank_shape(category)

    def version(self, category: str) -> str:
        """Return a short name for the tested model. A new memory bank gets a new one."""
        return f"patchcore-{category}-{self.thresholds[category]['model_sha256'][:8]}"

    def prepare(self, category: str) -> None:
        """Load a category, and run once so that the first real part is not slow."""
        if category not in self.thresholds:
            raise ValueError(f"unknown category {category!r}")
        if category != self.category:
            self.model.load(category)
            self.category = category
            crop = self.config.image.crop
            self.model(np.zeros((1, 3, crop, crop), np.float32))

    def inspect(self, image: Image.Image, category: str) -> Inspection:
        """Judge one photo.

        The image score alone decides. Boxes are shown only for rejected parts. They use another
        threshold, so an accepted part could otherwise get one, and that would be confusing.
        """
        self.prepare(category)
        started = time.perf_counter()
        prepared = prepare_image(image, self.config.image)[None]
        scores, maps = self.model(prepared)
        score, anomaly_map = float(scores[0]), maps[0]
        limits = self.thresholds[category]
        rejected = score > limits["image_threshold"]
        boxes, suggested = [], None
        if rejected:
            area = self.config.localisation.min_area
            boxes = find_defects(anomaly_map, limits["pixel_threshold"], area)[1]
            if category in self.type_names:
                suggested = self.type_names[category](prepared)
        latency = (time.perf_counter() - started) * 1000

        y, x = np.unravel_index(anomaly_map.argmax(), anomaly_map.shape)
        photo = resize_and_crop(image.convert("RGB"), self.config.image, Image.Resampling.BILINEAR)
        return Inspection(
            category=category,
            rejected=rejected,
            score=score,
            threshold=limits["image_threshold"],
            boxes=boxes,
            peak=(int(x), int(y)),
            photo=np.asarray(photo),
            anomaly_map=anomaly_map,
            pixel_threshold=limits["pixel_threshold"],
            latency_ms=latency,
            suggested_type=suggested,
        )
