import cv2
import pytest

from vision.synthetic import draw_washer


@pytest.fixture
def tiny_dataset(tmp_path):
    """A dataset of drawn washers in MVTec's folder layout."""
    root = tmp_path / "mvtec"

    def save(path, image):
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), image)

    for seed in range(4):
        save(root / f"washer/train/good/{seed:03}.png", draw_washer("good", seed)[0])
    for seed in range(2):
        save(root / f"washer/test/good/{seed:03}.png", draw_washer("good", 10 + seed)[0])
        for defect in ("scratch", "missing_hole"):
            image, mask = draw_washer(defect, 20 + seed)
            save(root / f"washer/test/{defect}/{seed:03}.png", image)
            save(root / f"washer/ground_truth/{defect}/{seed:03}_mask.png", mask)
    return root
