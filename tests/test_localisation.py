import numpy as np
import pandas as pd
import pytest
from torchvision.models import get_model

from vision import localisation_report
from vision.calibration import box_limit, pixel_threshold
from vision.config import load_config
from vision.data.manifest import build_manifest
from vision.localisation import Box, draw_boxes, draw_heatmap, find_defects
from vision.localisation_report import compare_with_truth, measure_category
from vision.train import fit_category


@pytest.fixture
def two_blobs():
    anomaly_map = np.ones((50, 60), np.float32)
    anomaly_map[5:15, 10:30] = 3  # 200 pixels
    anomaly_map[8, 12] = 4
    anomaly_map[30:40, 40:50] = 5  # 100 pixels
    anomaly_map[45, 3] = 9  # a speck
    return anomaly_map


def test_boxes_fit_the_areas_and_specks_are_dropped(two_blobs):
    mask, boxes = find_defects(two_blobs, threshold=2, min_area=10)
    assert boxes == [Box(40, 30, 10, 10, 5.0), Box(10, 5, 20, 10, 4.0)]
    assert mask.sum() == 300
    assert not mask[45, 3]


def test_value_equal_to_threshold_is_not_marked(two_blobs):
    assert find_defects(two_blobs, threshold=9, min_area=1)[1] == []


def test_diagonal_neighbours_are_one_area():
    mask, boxes = find_defects(np.eye(8, dtype=np.float32), threshold=0.5, min_area=8)
    assert len(boxes) == 1
    assert mask.sum() == 8


def test_box_limit_is_the_exact_switching_point(two_blobs):
    limit = box_limit(two_blobs, min_area=10)
    assert limit == 5
    assert find_defects(two_blobs, limit, 10)[1] == []
    assert find_defects(two_blobs, np.nextafter(np.float32(limit), np.float32(0)), 10)[1]


def test_box_limit_on_noise_matches_trying_every_value():
    noise = np.random.default_rng(0).random((12, 12), np.float32)
    tried = [v for v in np.unique(noise) if not find_defects(noise, v, 6)[1]]
    assert box_limit(noise, 6) == min(tried)


def test_pixel_threshold_allows_the_given_share():
    maps = [np.full((10, 10), level, np.float32) for level in range(1, 41)]
    threshold = pixel_threshold(maps, min_area=5, max_false_reject_rate=0.05)
    assert threshold == 38  # 2 of 40 good parts get a box
    assert pixel_threshold(maps[:19], 5, 0.05) == 19  # under 20 parts, no false box is allowed
    with pytest.raises(ValueError, match="no good parts"):
        pixel_threshold([], 5, 0.05)


def test_heatmap_colours_follow_the_threshold():
    photo = np.full((1, 3, 3), 100, np.uint8)
    anomaly_map = np.array([[1.0, 10.0, 30.0]])
    heat = draw_heatmap(photo, anomaly_map, threshold=10, opacity=1)
    assert heat[0, 0].argmax() == 2  # blue
    assert heat[0, 1].argmax() == 1  # green in the middle
    assert heat[0, 2].argmax() == 0  # red
    assert np.array_equal(draw_heatmap(photo, anomaly_map, 10, opacity=0), photo)


def test_draw_boxes_leaves_the_photo_alone():
    photo = np.zeros((20, 20, 3), np.uint8)
    drawn = draw_boxes(photo, [Box(5, 6, 8, 9, 1.0)])
    assert photo.max() == 0
    assert drawn[6, 5].tolist() == [255, 0, 0]
    assert drawn[10, 9].max() == 0  # only the outline


def test_compare_with_truth(two_blobs):
    truth = np.zeros(two_blobs.shape, bool)
    truth[5:15, 10:20] = True  # half of the first blob
    truth[20:25, 0:5] = True  # missed
    result = compare_with_truth(two_blobs, truth, 2, 10)
    assert (result["defects"], result["defects_found"]) == (2, 1)
    assert (result["boxes"], result["boxes_right"]) == (2, 1)
    assert result["image_found"]
    assert result["overlap"] == pytest.approx(100 / 325)


def test_whole_report_ignores_held_out_images(tiny_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vision.models.backbone.get_model", lambda name, weights: get_model("resnet18")
    )
    for name in ("REPORT", "TABLE"):
        monkeypatch.setattr(localisation_report, name, tmp_path / name)
    config = load_config()
    config = config.model_copy(
        update={"data": config.data.model_copy(update={"root": tiny_dataset})}
    )
    images = build_manifest(tiny_dataset)
    images["part"] = np.where(images["split"] == "train", "fit", "calibration")
    images.loc[images["path"].str.endswith("train/good/003.png"), "part"] = "validation"
    held_out = images["path"].str.contains("test/scratch")
    images.loc[held_out, "part"] = "held_out"
    for path in images.loc[held_out, "path"]:
        (tiny_dataset / path).unlink()  # reading one would now fail

    model = fit_category(images, config, "cpu")
    assert len(model.bank) == 3 * 784 // 10
    result, maps = measure_category(images, model, config)
    assert result["good_with_box"] == 0
    assert result["defective_images"] == 2
    assert result["validation_images"] == 1
    assert list(result["images_found_by_type"]) == ["missing_hole"]

    examples = localisation_report.dataset_examples(images, maps, config)
    figure = localisation_report.draw_examples(examples, result["threshold"], config)
    assert len(figure.axes) == 2 * 4
    localisation_report.write_table({"washer": result}, config)
    assert "| washer |" in (tmp_path / "TABLE").read_text()
    assert pd.notna(result["mean_overlap"])
