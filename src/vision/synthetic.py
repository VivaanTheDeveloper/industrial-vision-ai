"""Draw metal washers, good or defective, with an exact defect mask.

Used by the learning notebooks and the tests. Drawn images have no licence limits, and because the
code places the defect, its true position is known exactly. They say nothing about how a model
performs on real parts.
"""

from typing import Literal

import cv2
import numpy as np

Defect = Literal["good", "scratch", "stain", "missing_hole"]

SIZE = 256
OUTER_RADIUS = 92
HOLE_RADIUS = 38
BACKGROUND = 45
METAL = 165


def draw_washer(
    defect: Defect = "good", seed: int = 0, brightness: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one washer.

    Args:
        defect: What is wrong with the part.
        seed: Sets position, metal shade, noise and defect shape. The same seed with a different
            defect gives the same washer, so only the defect differs.
        brightness: Multiplies all pixel values, like a stronger or weaker lamp.

    Returns:
        The image (256 x 256 x 3, BGR, uint8) and the defect mask (256 x 256, 0 or 255).
    """
    part_rng = np.random.default_rng([seed, 0])
    defect_rng = np.random.default_rng([seed, 1])
    centre = tuple(int(c) for c in SIZE // 2 + part_rng.integers(-5, 6, size=2))

    part = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(part, centre, OUTER_RADIUS, 255, -1)
    if defect != "missing_hole":
        cv2.circle(part, centre, HOLE_RADIUS, 0, -1)

    surface = np.full((SIZE, SIZE), BACKGROUND, np.float32)
    surface[part > 0] = METAL + part_rng.uniform(-6, 6)
    surface *= np.linspace(0.93, 1.07, SIZE, dtype=np.float32)  # the lamp is nearer the right side

    mask = np.zeros((SIZE, SIZE), np.uint8)
    if defect == "missing_hole":
        cv2.circle(mask, centre, HOLE_RADIUS, 255, -1)
    elif defect != "good":
        angle = defect_rng.uniform(0, 2 * np.pi)
        distance = (OUTER_RADIUS + HOLE_RADIUS) / 2
        spot = np.array(centre) + distance * np.array([np.cos(angle), np.sin(angle)])
        if defect == "scratch":
            direction = defect_rng.uniform(0, np.pi)
            half = defect_rng.uniform(11, 17) * np.array([np.cos(direction), np.sin(direction)])
            ends = [tuple(int(v) for v in np.rint(spot + sign * half)) for sign in (-1, 1)]
            cv2.line(mask, *ends, 255, 2)
        else:
            axes = tuple(int(a) for a in defect_rng.integers(11, 17, size=2))
            cv2.ellipse(mask, tuple(int(v) for v in np.rint(spot)), axes, 0, 0, 360, 255, -1)
        surface[mask > 0] *= 0.55 if defect == "scratch" else 0.80

    surface = cv2.GaussianBlur(surface, (3, 3), 0)  # a lens never gives perfectly sharp edges
    surface += part_rng.normal(0, 4, surface.shape)
    # A little more blue than red, as steel looks under white light.
    image = surface[..., None] * np.array([1.04, 1.0, 0.97]) * brightness
    return np.clip(image, 0, 255).astype(np.uint8), mask
