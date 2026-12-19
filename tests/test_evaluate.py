import numpy as np
import pytest

from vision.evaluate import aupro, image_auroc, pixel_auroc


@pytest.fixture
def masks():
    masks = np.zeros((2, 100, 100), bool)
    masks[0, 10:50, 10:50] = True  # large defect
    masks[1, 80:84, 80:84] = True  # small defect
    return masks


def test_image_auroc():
    assert image_auroc(np.array([1, 2, 3, 4]), np.array([0, 0, 1, 1])) == 1
    assert image_auroc(np.array([1, 3, 2, 4]), np.array([0, 0, 1, 1])) == 0.75


def test_perfect_and_useless_maps(masks):
    assert aupro(masks.astype(float), masks) == pytest.approx(1)
    assert pixel_auroc(masks.astype(float), masks) == 1
    flat = np.zeros(masks.shape)  # every pixel is marked at once: a straight line from 0 to 1
    assert aupro(flat, masks) == pytest.approx(0.15)
    assert pixel_auroc(flat, masks) == 0.5


def test_missing_the_small_defect_costs_aupro_more_than_pixel_auroc(masks):
    maps = np.random.default_rng(0).random(masks.shape)
    maps[0][masks[0]] = 2  # large defect found, small one not
    assert pixel_auroc(maps, masks) > 0.99
    assert aupro(maps, masks) < 0.65


def test_touching_corners_are_one_region():
    mask = np.zeros((1, 50, 50), bool)
    mask[0, 10:20, 10:20] = mask[0, 20:22, 20:22] = True
    maps = np.zeros(mask.shape)
    maps[0, 10:20, 10:20] = 1
    # 100 of the region's 104 pixels are found at once, then the rest along with all good pixels.
    start = 100 / 104
    assert aupro(maps, mask) == pytest.approx(start + (1 - start) * 0.15)


def test_matches_mvtecs_own_code():
    # The expected value comes from compute_pro() and trapezoid() in MVTec's evaluation code.
    rng = np.random.default_rng(5)
    masks = np.zeros((4, 60, 60), bool)
    for i in range(3):
        y, x = rng.integers(0, 45, 2)
        masks[i, y : y + 4 * (i + 1), x : x + 5] = True
    maps = np.round(rng.normal(size=masks.shape) + masks * 1.5, 1)
    assert aupro(maps, masks) == pytest.approx(0.630485433, abs=1e-8)
