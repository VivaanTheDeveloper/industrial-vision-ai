import json
import time

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.capture import central_square, next_path, photo_problems
from vision import stream
from vision.config import load_config
from vision.inference import Inspection, Inspector
from vision.localisation import Box
from vision.stream import CameraSource, Counts, Frame, TimedSource, VideoSource, conveyor, cut
from vision.synthetic import draw_washer


class FakeClock:
    """Time that only passes when told to."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeModel:
    """Finds dark spots. Takes the place of PatchCore."""

    def __init__(self, *_):
        self.loaded = []

    def load(self, category):
        self.loaded.append(category)

    def __call__(self, images):
        maps = np.clip(-images.mean(axis=1), 0, None)
        return maps.max(axis=(1, 2)), maps


@pytest.fixture
def inspector(tmp_path, monkeypatch):
    monkeypatch.setattr("vision.inference.OnnxPatchCore", FakeModel)
    limits = {"image_threshold": 1.0, "pixel_threshold": 1.0}
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({"patchcore": {"washer": limits, "nut": limits}}))
    return Inspector(load_config(), thresholds=path)


def picture(spot=False):
    pixels = np.full((256, 256, 3), 200, np.uint8)
    if spot:
        pixels[100:130, 60:100] = 0
    return Image.fromarray(pixels)


def test_inspect_accepts_and_rejects(inspector):
    good = inspector.inspect(picture(), "washer")
    assert not good.rejected
    assert good.boxes == []
    bad = inspector.inspect(picture(spot=True), "washer")
    assert bad.rejected
    assert bad.score > bad.threshold
    box = bad.boxes[0]
    assert (box.left, box.top, box.width, box.height) == (44, 84, 40, 30)  # the crop removes 16
    assert 44 <= bad.peak[0] < 84
    assert bad.photo.shape == bad.heatmap().shape == (224, 224, 3)
    assert inspector.model.loaded == ["washer"]  # loaded once, not per part


def test_unknown_category(inspector):
    assert inspector.categories == ["nut", "washer"]
    with pytest.raises(ValueError, match="unknown category"):
        inspector.inspect(picture(), "banana")


def make_inspection(rejected=True, boxes=()):
    return Inspection(
        category="washer",
        rejected=rejected,
        score=2.0,
        threshold=1.5,
        boxes=list(boxes),
        peak=(3, 200),
        photo=np.zeros((224, 224, 3), np.uint8),
        anomaly_map=np.zeros((224, 224), np.float32),
        pixel_threshold=1.0,
        latency_ms=12.0,
    )


def test_a_rejected_part_always_shows_a_place():
    assert make_inspection(rejected=True).marked_photo()[:, :30].any()  # near the peak
    assert not make_inspection(rejected=False).marked_photo().any()
    with_box = make_inspection(boxes=[Box(100, 100, 20, 20, 2.0)]).marked_photo()
    assert with_box[100, 100].any()
    assert not with_box[:, :30].any()


def watch(busy, count=10, rate=2.0):
    """Return which parts a model sees that needs ``busy`` seconds for each."""
    clock = FakeClock()
    source = TimedSource(
        lambda i: Frame(picture(), str(i)), count, rate, clock=clock, sleep=clock.sleep
    )
    seen = []
    for frame in source.frames():
        seen.append((int(frame.name), frame.missed, round(clock.now - 100, 2)))
        clock.now += busy
    return seen


def test_a_fast_model_sees_every_part_on_time():
    assert watch(busy=0.3) == [(i, 0, i / 2) for i in range(10)]


def test_a_slow_model_misses_parts():
    # Parts come every 0.5 s and take 1.2 s. While one is inspected, others pass.
    seen = watch(busy=1.2)
    assert [number for number, _, _ in seen] == [0, 2, 4, 7, 9]
    assert [missed for _, missed, _ in seen] == [0, 1, 1, 2, 1]
    assert len(seen) + sum(missed for _, missed, _ in seen) == 10


def test_conveyor_uses_held_out_images_and_mixes_defects(tmp_path):
    config = load_config()
    root = tmp_path / "images"
    root.mkdir()
    rows = []
    for i in range(20):
        label = "good" if i < 8 else "defect"
        picture().save(root / f"{i}.png")
        part = "calibration" if i in (0, 8) else "held_out"
        kind = "good" if label == "good" else "dent"
        rows.append((f"{i}.png", "washer", label, kind, part))
    columns = ["path", "category", "label", "defect_type", "part"]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "splits.csv", index=False)
    data = config.data.model_copy(update={"root": root, "splits": tmp_path / "splits.csv"})
    source = conveyor(config.model_copy(update={"data": data}), "washer", 1000.0, 0.3)
    frames = [source.load(i) for i in range(source.count)]
    assert not {"0.png", "8.png"} & {frame.name for frame in frames}
    assert sorted(frame.truth for frame in frames) == ["dent"] * 3 + ["good"] * 7


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "parts.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 50, (256, 256))
    for i in range(10):
        writer.write(np.full((256, 256, 3), 20 * i, np.uint8))
    writer.release()
    return path


def test_video_skips_to_the_right_frame(video):
    source = VideoSource(video)
    assert source.rate == 50
    frame = source._read(6)
    assert np.asarray(frame.image).mean() == pytest.approx(120, abs=4)
    with pytest.raises(ValueError, match="cannot open"):
        VideoSource(video.with_name("missing.avi"))


class FakeCamera:
    """Delivers numbered pictures quickly, then stops."""

    def __init__(self, count):
        self.count, self.number, self.released = count, 0, False

    def isOpened(self):  # noqa: N802 - OpenCV's name
        return True

    def get(self, _):
        return 0

    def read(self):
        time.sleep(0.005)
        self.number += 1
        if self.number > self.count:
            return False, None
        return True, np.full((8, 8, 3), self.number, np.uint8)

    def release(self):
        self.released = True


def test_camera_always_gives_the_newest_picture():
    camera = FakeCamera(40)
    values = []
    for frame in CameraSource(camera).frames():
        values.append(int(np.asarray(frame.image).max()))
        time.sleep(0.03)
    assert values == sorted(set(values))
    assert len(values) < 40  # older ones were dropped instead of queued
    assert camera.released


def test_run_draws_counts_and_stops(inspector):
    pictures = [picture(), picture(spot=True), picture()]
    source = TimedSource(lambda i: Frame(pictures[i], str(i), "good"), 3, 1000.0)
    source.frames = lambda: (Frame(p, "x", "good", missed=1) for p in pictures)
    panels = []
    counts = stream.run(source, inspector, "washer", lambda p, _: panels.append(p) or True)
    assert (counts.accepted, counts.rejected, counts.missed) == (2, 1, 3)
    assert tuple(panels[0][5, 5]) == stream.GREEN
    assert tuple(panels[1][5, 5]) == stream.RED

    source.frames = lambda: (Frame(p, "x") for p in pictures)
    stopped = stream.run(source, inspector, "washer", lambda *_: False)
    assert stopped.accepted == 1


def test_fps_over_the_last_parts():
    counts = Counts()
    assert counts.fps == 0
    for i in range(20):
        counts.add(Frame(picture(), "x"), make_inspection(), now=i * 0.25)
    assert counts.fps == pytest.approx(4)


def test_cut():
    assert cut(picture(), (10, 20, 100, 50)).size == (100, 50)
    assert cut(picture(), None).size == (256, 256)
    with pytest.raises(ValueError, match="does not fit"):
        cut(picture(), (200, 0, 100, 50))


def test_command_line():
    arguments = stream.parse_arguments(["--rate", "8", "--area", "1", "2", "3", "4"])
    assert arguments.area == [1, 2, 3, 4]
    with pytest.raises(SystemExit):
        stream.parse_arguments(["--rate", "0"])


def test_capture_helpers(tmp_path):
    assert central_square(np.zeros((480, 640, 3)), 0.5) == (200, 120, 240)
    assert next_path(tmp_path).name == "000.png"
    (tmp_path / "007.png").touch()
    assert next_path(tmp_path).name == "008.png"
    sharp = draw_washer("good", 0)[0]
    assert photo_problems(sharp) == []
    assert "blurred?" in photo_problems(cv2.GaussianBlur(sharp, (31, 31), 0))
    assert "too dark" in photo_problems(sharp // 8)
    assert "too bright" in photo_problems(np.full((50, 50, 3), 255, np.uint8))
