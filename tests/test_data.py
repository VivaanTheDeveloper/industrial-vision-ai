import io
import shutil
import tarfile

import cv2
import numpy as np
import pytest

from vision.config import ImageConfig
from vision.data.checks import build_report, share_lost_to_crop
from vision.data.download import sha256_of, unpack
from vision.data.manifest import COLUMNS, build_manifest, read_manifest

IMAGE = ImageConfig(resize=256, crop=224)


def make_archive(path, name="washer/readme.txt"):
    with tarfile.open(path, "w:xz") as tar:
        info = tarfile.TarInfo(name)
        info.size = 5
        tar.addfile(info, io.BytesIO(b"hello"))
    return path


def test_unpack(tmp_path):
    archive = make_archive(tmp_path / "a.tar.xz")
    target = tmp_path / "data"
    (tmp_path / "data.partial").mkdir()  # left over from an interrupted run
    assert unpack(archive, target, sha256_of(archive))
    assert (target / "washer/readme.txt").read_text() == "hello"
    assert not (tmp_path / "data.partial").exists()
    assert not unpack(archive, target, sha256_of(archive))  # second run does nothing


def test_unpack_refuses_bad_archives(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        unpack(tmp_path / "nothing.tar.xz", tmp_path / "data")
    with pytest.raises(ValueError, match="damaged"):
        unpack(make_archive(tmp_path / "a.tar.xz"), tmp_path / "data")
    outside = make_archive(tmp_path / "b.tar.xz", "../outside.txt")
    with pytest.raises(tarfile.OutsideDestinationError):
        unpack(outside, tmp_path / "data", sha256_of(outside))
    assert not (tmp_path / "data").exists()


def test_manifest(tiny_dataset, tmp_path):
    manifest = build_manifest(tiny_dataset)
    assert list(manifest.columns) == COLUMNS
    assert manifest.groupby(["split", "label"]).size().to_dict() == {
        ("test", "defect"): 4,
        ("test", "good"): 2,
        ("train", "good"): 4,
    }
    row = manifest.set_index("path").loc["washer/test/scratch/001.png"]
    assert row["mask_path"] == "washer/ground_truth/scratch/001_mask.png"
    assert (row["width"], row["height"], row["channels"]) == (256, 256, 3)

    manifest.to_csv(tmp_path / "manifest.csv", index=False)
    assert read_manifest(tmp_path / "manifest.csv").equals(manifest)


def test_manifest_stops_on_missing_or_cut_off_images(tiny_dataset, tmp_path):
    with pytest.raises(FileNotFoundError):
        build_manifest(tmp_path / "empty")
    (tiny_dataset / "washer/train/good/000.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match=r"000\.png"):
        build_manifest(tiny_dataset)


def test_report_of_a_clean_dataset(tiny_dataset):
    report = build_report(build_manifest(tiny_dataset), tiny_dataset, IMAGE)
    assert report["problems"] == []
    assert report["duplicate_files"] == []
    assert not report["matches_expected"]
    washer = report["categories"]["washer"]
    assert (washer["train_good"], washer["test_good"], washer["test_defect"]) == (4, 2, 4)
    assert washer["defect_types"]["scratch"]["images"] == 2


def test_report_finds_problems(tiny_dataset):
    test, truth = tiny_dataset / "washer/test", tiny_dataset / "washer/ground_truth"
    shutil.copy(tiny_dataset / "washer/train/good/000.png", test / "good/000.png")
    (truth / "scratch/000_mask.png").unlink()
    cv2.imwrite(str(truth / "scratch/001_mask.png"), np.zeros((256, 256), np.uint8))
    cv2.imwrite(str(truth / "missing_hole/000_mask.png"), np.full((10, 10), 255, np.uint8))
    cv2.imwrite(str(truth / "missing_hole/001_mask.png"), np.full((256, 256), 7, np.uint8))

    report = build_report(build_manifest(tiny_dataset), tiny_dataset, IMAGE)
    assert report["duplicate_files"] == [["washer/test/good/000.png", "washer/train/good/000.png"]]
    assert [problem.split(":")[0] for problem in report["problems"]] == [
        "defective image without a mask",
        "mask (10, 10) does not fit its image",
        "mask has values other than 0 and 255",
        "empty mask",
    ]


def test_share_lost_to_crop():
    mask = np.zeros((512, 512), np.uint8)  # the crop removes 32 pixels from each side
    mask[100:110, 22:42] = 255
    assert share_lost_to_crop(mask, IMAGE) == pytest.approx(0.5)
    mask[:] = 0
    mask[:10, :10] = 255
    assert share_lost_to_crop(mask, IMAGE) == 1
    mask[:] = 0
    mask[200:300, 200:300] = 255
    assert share_lost_to_crop(mask, IMAGE) == 0
