"""Choose thresholds from calibration images, never from the images used for the final numbers."""

from collections.abc import Iterable

import numpy as np

from vision.localisation import find_defects


def box_limit(anomaly_map: np.ndarray, min_area: int) -> float:
    """Return the lowest threshold at which this map gets no box."""
    values = np.unique(anomaly_map)
    # Raising the threshold only shrinks areas, so "has a box" switches from yes to no once.
    # That allows a binary search instead of trying every value.
    low, high = 0, len(values) - 1  # nothing is above the highest value, so it gives no box
    while low < high:
        middle = (low + high) // 2
        if find_defects(anomaly_map, values[middle], min_area)[1]:
            low = middle + 1
        else:
            high = middle
    return float(values[low])


def pixel_threshold(
    good_maps: Iterable[np.ndarray], min_area: int, max_false_reject_rate: float
) -> float:
    """Return the lowest threshold that puts a box on at most the given share of good parts.

    The lowest one marks the most defects, so this is "as sensitive as the false alarms allow". Only
    good parts are needed. The rule counts parts, not pixels: allowing 5% of all pixels to be wrong
    would put false marks on nearly every good part.
    """
    limits = sorted(box_limit(anomaly_map, min_area) for anomaly_map in good_maps)
    if not limits:
        raise ValueError("no good parts to calibrate on")
    allowed = int(len(limits) * max_false_reject_rate + 1e-9)
    return limits[len(limits) - 1 - allowed]
