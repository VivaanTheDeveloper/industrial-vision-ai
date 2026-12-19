"""Turn an image file into the numbers the network expects.

Uses only Pillow and NumPy, not PyTorch. Training and the API can then share this exact code, even
though the API will run without PyTorch. If the two prepared images differently, the model would
meet slightly unfamiliar inputs in production, and its scores would quietly shift.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from vision.config import ImageConfig

# Average and spread of the red, green and blue values in ImageNet. The pretrained network learned
# on images normalised with these numbers, so it needs the same here.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def read_image(path: Path) -> Image.Image:
    """Read an image as RGB. A grayscale image gets the same values in all three channels."""
    with Image.open(path) as image:
        return image.convert("RGB")


def resize_and_crop(
    image: Image.Image, size: ImageConfig, resample: Image.Resampling
) -> Image.Image:
    """Scale the shorter side to ``size.resize``, then cut out the central square."""
    scale = size.resize / min(image.size)
    width, height = (max(size.resize, int(side * scale)) for side in image.size)
    image = image.resize((width, height), resample)
    left, top = round((width - size.crop) / 2), round((height - size.crop) / 2)
    return image.crop((left, top, left + size.crop, top + size.crop))


def prepare_image(image: Image.Image, size: ImageConfig) -> np.ndarray:
    """Return a normalised float32 array of shape (3, crop, crop)."""
    small = resize_and_crop(image.convert("RGB"), size, Image.Resampling.BILINEAR)
    pixels = np.asarray(small, np.float32) / 255
    return ((pixels - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


def prepare_mask(mask: Image.Image, size: ImageConfig) -> np.ndarray:
    """Return a True/False array of shape (crop, crop) that lines up with the prepared image.

    Nearest-neighbour resizing copies pixels instead of mixing them, so the mask stays yes or no.
    """
    small = resize_and_crop(mask.convert("L"), size, Image.Resampling.NEAREST)
    return np.asarray(small) > 0
