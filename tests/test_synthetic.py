import numpy as np
import pytest

from vision.synthetic import draw_washer


@pytest.mark.parametrize("defect", ["scratch", "stain", "missing_hole"])
def test_only_the_defect_area_changes(defect):
    good, empty_mask = draw_washer("good", seed=3)
    bad, mask = draw_washer(defect, seed=3)
    assert good.shape == (256, 256, 3)
    assert good.dtype == np.uint8
    assert not empty_mask.any()

    change = np.abs(good.astype(int) - bad.astype(int)).mean(axis=2)
    ys, xs = np.nonzero(mask)
    near = np.zeros(mask.shape, bool)
    near[ys.min() - 2 : ys.max() + 3, xs.min() - 2 : xs.max() + 3] = True
    assert change[mask > 0].mean() > 20
    assert change[~near].max() == 0


def test_same_seed_same_image():
    assert np.array_equal(draw_washer("scratch", seed=1)[0], draw_washer("scratch", seed=1)[0])
    assert not np.array_equal(draw_washer(seed=1)[0], draw_washer(seed=2)[0])


def test_brightness_changes_the_light_only():
    normal, mask = draw_washer("scratch", seed=1)
    dim, dim_mask = draw_washer("scratch", seed=1, brightness=0.5)
    assert np.array_equal(mask, dim_mask)
    assert dim.mean() == pytest.approx(normal.mean() / 2, abs=1)
