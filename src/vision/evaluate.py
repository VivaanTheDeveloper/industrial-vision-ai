"""Metrics that need no threshold. They compare models in the same way as published papers.

* Image AUROC: how well image scores separate defective from good images.
* Pixel AUROC: the same for single pixels. Most pixels are good and large defects have most of the
  defective pixels, so a model can miss small defects and still score high.
* AUPRO: fixes that by giving every defect region the same weight, whatever its size.
"""

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score

# MVTec's own evaluation code uses this limit. With more false alarms than this, a map is useless.
MAX_FALSE_POSITIVE_RATE = 0.3


def image_auroc(scores: np.ndarray, is_defect: np.ndarray) -> float:
    """Return the chance that a random defective image scores higher than a random good one."""
    return float(roc_auc_score(is_defect, scores))


def pixel_auroc(maps: np.ndarray, masks: np.ndarray) -> float:
    """Return the AUROC over all pixels of all images. Both arrays are (images, height, width)."""
    return float(roc_auc_score(masks.ravel(), maps.ravel()))


def aupro(maps: np.ndarray, masks: np.ndarray, limit: float = MAX_FALSE_POSITIVE_RATE) -> float:
    """Return the area under the per-region-overlap curve, scaled to 0..1.

    Imagine lowering a threshold from the highest score to the lowest. At each step, note
      x = share of good pixels that are wrongly marked (false positive rate),
      y = share of each defect region that is marked, averaged over all regions.
    AUPRO is the average height of that curve from x = 0 to ``limit``.

    Args:
        maps: Anomaly maps, shape (images, height, width).
        masks: True where a pixel is defective, same shape.
        limit: Highest false positive rate that counts.
    """
    gain = np.zeros(masks.shape)  # how much y rises when this pixel gets marked
    regions = 0
    for mask, pixel_gain in zip(masks, gain, strict=True):
        # Pixels that touch at a side or corner belong to the same region.
        labels, count = label(mask, structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel())
        pixel_gain[mask] = 1 / sizes[labels[mask]]
        regions += count

    order = np.argsort(maps, axis=None)[::-1]
    scores = maps.ravel()[order]
    good = ~masks.ravel()[order]
    x = np.cumsum(good) / good.sum()
    y = np.cumsum(gain.ravel()[order]) / regions

    # Pixels with equal scores are marked at the same moment, so only the last one is a real point.
    last = np.append(np.diff(scores) != 0, True)
    x, y = np.concatenate([[0], x[last]]), np.concatenate([[0], y[last]])

    inside = x <= limit
    x_cut = np.append(x[inside], limit)
    y_cut = np.append(y[inside], np.interp(limit, x, y))
    return float(np.trapezoid(y_cut, x_cut) / limit)
