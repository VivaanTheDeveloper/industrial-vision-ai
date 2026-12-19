"""Turn an anomaly map into something a person can check: a heatmap, a mask and boxes.

Uses only NumPy and OpenCV, so the API can use this code without PyTorch. Everything is in the
coordinates of the prepared image (224 x 224), which is the area the model sees.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    """A suspicious area. ``score`` is the highest anomaly value inside it."""

    left: int
    top: int
    width: int
    height: int
    score: float


def find_defects(
    anomaly_map: np.ndarray, threshold: float, min_area: int
) -> tuple[np.ndarray, list[Box]]:
    """Mark the pixels above the threshold, and draw a box around each connected area.

    Areas with fewer than ``min_area`` pixels are dropped from both the mask and the boxes.

    Returns:
        The True/False mask, and the boxes with the most suspicious one first.
    """
    above = (anomaly_map > threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(above, connectivity=8)
    mask = np.zeros(anomaly_map.shape, bool)
    boxes = []
    for label in range(1, count):  # label 0 is the background
        left, top, width, height, area = (int(v) for v in stats[label])
        if area >= min_area:
            region = labels == label
            mask |= region
            score = float(anomaly_map[region].max())
            boxes.append(Box(left, top, width, height, score))
    return mask, sorted(boxes, key=lambda box: -box.score)


def draw_heatmap(
    photo: np.ndarray, anomaly_map: np.ndarray, threshold: float, opacity: float = 0.5
) -> np.ndarray:
    """Lay the anomaly map over an RGB photo of the same size. Blue is normal, red is suspicious.

    The colours are tied to the threshold, which always sits in the middle of the scale. Stretching
    each map to its own lowest and highest value is common, but then every good part gets a red spot
    too.
    """
    level = np.clip(anomaly_map / threshold - 0.5, 0, 1)
    colours = cv2.applyColorMap(np.rint(level * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colours = cv2.cvtColor(colours, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(colours, opacity, photo, 1 - opacity, 0)


def draw_boxes(photo: np.ndarray, boxes: list[Box]) -> np.ndarray:
    """Return a copy of an RGB photo with the boxes drawn on it."""
    drawn = photo.copy()
    for box in boxes:
        corner = (box.left + box.width - 1, box.top + box.height - 1)
        cv2.rectangle(drawn, (box.left, box.top), corner, (255, 0, 0), 2)
    return drawn
