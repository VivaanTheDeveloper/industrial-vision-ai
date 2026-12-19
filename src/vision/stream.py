"""Live inspection of a simulated conveyor, a video file or a camera.

Nothing waits for the model here, just like in a factory. If a part comes while the model is still
busy with the one before, it passes without inspection and is counted as missed. A demo that quietly
slows down instead would hide that the model is too slow.
"""

import argparse
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from vision.config import Config, load_config
from vision.data.transforms import read_image
from vision.inference import Inspection, Inspector

GREEN, RED, WHITE, GRAY = (40, 150, 80), (200, 45, 45), (255, 255, 255), (170, 175, 180)
DARK = (28, 32, 38)
SIDE = 448  # side of each picture on the panel


@dataclass(frozen=True)
class Frame:
    """One picture from a source."""

    image: Image.Image
    name: str
    truth: str = ""  # the true label, if the source knows it
    missed: int = 0  # pictures that passed since the last one, without being inspected


class Source(Protocol):
    """Anything that delivers pictures at its own pace."""

    rate: float

    def frames(self) -> Iterator[Frame]:
        """Yield the newest picture each time, until the source ends."""


class TimedSource:
    """Pictures that arrive at a fixed rate, such as parts on a conveyor."""

    def __init__(
        self,
        load: Callable[[int], Frame],
        count: int,
        rate: float,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Take a function that loads picture number i. Clock and sleep are replaced in tests."""
        self.load, self.count, self.rate = load, count, rate
        self.clock, self.sleep = clock, sleep

    def frames(self) -> Iterator[Frame]:
        """Yield each picture when it is due. Picture i arrives i / rate seconds after the start."""
        started = self.clock()
        following = 0
        while True:
            # Parts that came and went while the model was busy can no longer be inspected.
            passed = int((self.clock() - started) * self.rate)
            current = max(following, passed)
            if current >= self.count:
                return
            wait = started + current / self.rate - self.clock()
            if wait > 0:
                self.sleep(wait)
            frame = self.load(current)
            yield Frame(frame.image, frame.name, frame.truth, current - following)
            following = current + 1


def conveyor(
    config: Config, category: str, rate: float, defect_share: float, limit: int | None = None
) -> TimedSource:
    """Replay held-out images of one category in random order.

    This only shows the finished model. Nothing is measured or chosen here. Most held-out images are
    defective, so only some of them are used, to look more like a real line.
    """
    splits = pd.read_csv(config.data.splits, keep_default_na=False)
    rows = splits[(splits["category"] == category) & (splits["part"] == "held_out")]
    good, defects = (rows[rows["label"] == label] for label in ("good", "defect"))
    wanted = round(len(good) * defect_share / (1 - defect_share))
    defects = defects.sample(min(wanted, len(defects)), random_state=config.seed)
    rows = pd.concat([good, defects]).sample(frac=1, random_state=config.seed).head(limit)

    def load(index: int) -> Frame:
        row = rows.iloc[index]
        return Frame(read_image(config.data.root / row["path"]), row["path"], row["defect_type"])

    return TimedSource(load, len(rows), rate)


class VideoSource:
    """A video file, played at its own speed."""

    def __init__(self, path: Path) -> None:
        """Open the file."""
        self.video = cv2.VideoCapture(str(path))
        if not self.video.isOpened():
            raise ValueError(f"cannot open {path}")
        self.name = path.name
        self.rate = self.video.get(cv2.CAP_PROP_FPS) or 25.0
        self.position = 0

    def frames(self) -> Iterator[Frame]:
        """Yield the frame that is due now and skip the ones that are over."""
        count = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT))
        with closing(TimedSource(self._read, count, self.rate).frames()) as frames:
            yield from frames
        self.video.release()

    def _read(self, index: int) -> Frame:
        while self.position < index:
            self.video.grab()  # moves on without decoding the picture, which is faster
            self.position += 1
        found, picture = self.video.read()
        self.position += 1
        if not found:
            raise OSError(f"{self.name} cannot be read at frame {index}")
        image = Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
        return Frame(image, f"{self.name}, frame {index}")


class CameraSource:
    """A webcam. A thread always keeps the newest picture.

    Without it, the camera's queue fills while the model works, and the view lags further and
    further behind.
    """

    def __init__(self, camera: cv2.VideoCapture) -> None:
        """Take an opened camera."""
        if not camera.isOpened():
            raise ValueError("cannot open the camera")
        self.camera = camera
        self.rate = camera.get(cv2.CAP_PROP_FPS) or 30.0
        self.newest: np.ndarray | None = None
        self.number = 0
        self.running = True
        self.changed = threading.Condition()

    def _collect(self) -> None:
        while self.running:
            found, picture = self.camera.read()
            with self.changed:
                if found:
                    self.newest, self.number = picture, self.number + 1
                else:
                    self.running = False
                self.changed.notify_all()

    def frames(self) -> Iterator[Frame]:
        """Yield the newest picture. Camera pictures are no parts, so none count as missed."""
        thread = threading.Thread(target=self._collect, daemon=True)
        thread.start()
        seen = 0
        try:
            while True:
                with self.changed:
                    while self.number == seen and self.running:
                        self.changed.wait()
                    if self.number == seen:
                        return
                    picture, seen = self.newest, self.number
                image = Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
                yield Frame(image, f"camera, picture {seen}")
        finally:
            self.running = False
            thread.join()
            self.camera.release()


@dataclass
class Counts:
    """Running totals of a session."""

    accepted: int = 0
    rejected: int = 0
    missed: int = 0
    finished: deque = field(default_factory=lambda: deque(maxlen=10))

    def add(self, frame: Frame, inspection: Inspection, now: float) -> None:
        """Count one inspected part."""
        self.missed += frame.missed
        self.finished.append(now)
        if inspection.rejected:
            self.rejected += 1
        else:
            self.accepted += 1

    @property
    def fps(self) -> float:
        """Return the parts per second, over the last ten."""
        if len(self.finished) < 2:
            return 0.0
        return (len(self.finished) - 1) / (self.finished[-1] - self.finished[0])


def draw_panel(frame: Frame, inspection: Inspection, counts: Counts) -> np.ndarray:
    """Draw decision, pictures and numbers as one RGB picture."""
    width = 2 * SIDE + 3 * 16
    panel = np.full((SIDE + 72 + 108, width, 3), DARK, np.uint8)

    def write(text: str, x: int, y: int, size: float, colour: tuple, weight: int = 1) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(panel, text, (x, y), font, size, colour, weight, cv2.LINE_AA)

    panel[:56] = RED if inspection.rejected else GREEN
    write("REJECT" if inspection.rejected else "ACCEPT", 16, 40, 1.1, WHITE, 2)
    score = f"score {inspection.score:.2f}   limit {inspection.threshold:.2f}"
    write(score, SIDE + 32, 37, 0.7, WHITE)

    for picture, left in ((inspection.marked_photo(), 16), (inspection.heatmap(), SIDE + 32)):
        large = cv2.resize(picture, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
        panel[72 : 72 + SIDE, left : left + SIDE] = large

    y = 72 + SIDE + 34
    write(f"accepted {counts.accepted}   rejected {counts.rejected}", 16, y, 0.65, WHITE)
    missed_colour = RED if counts.missed else GRAY
    write(f"missed, model too slow: {counts.missed}", 16, y + 30, 0.6, missed_colour)
    write(f"{counts.fps:.1f} per second", SIDE + 32, y, 0.65, WHITE)
    write(f"{inspection.latency_ms:.0f} ms for this one", SIDE + 32, y + 30, 0.6, GRAY)
    label = f"true label: {frame.truth}" if frame.truth else frame.name
    write(label, 16, y + 58, 0.5, GRAY)
    return panel


def cut(image: Image.Image, area: tuple[int, int, int, int] | None) -> Image.Image:
    """Cut out the region of interest, given as left, top, width and height."""
    if area is None:
        return image
    left, top, width, height = area
    if left < 0 or top < 0 or left + width > image.width or top + height > image.height:
        raise ValueError(f"the area {area} does not fit into a {image.size} picture")
    return image.crop((left, top, left + width, top + height))


def run(
    source: Source,
    inspector: Inspector,
    category: str,
    show: Callable[[np.ndarray, Frame], bool],
    area: tuple[int, int, int, int] | None = None,
) -> Counts:
    """Inspect pictures until the source ends or ``show`` returns False."""
    inspector.prepare(category)  # before the clock starts
    counts = Counts()
    with closing(source.frames()) as frames:
        for frame in frames:
            inspection = inspector.inspect(cut(frame.image, area), category)
            counts.add(frame, inspection, time.perf_counter())
            if not show(draw_panel(frame, inspection, counts), frame):
                break
    return counts


def parse_arguments(words: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--category", default="cable")
    parser.add_argument("--source", default="conveyor", help="conveyor, a camera number or a video")
    parser.add_argument("--rate", type=float, default=2.0, help="parts per second on the conveyor")
    parser.add_argument("--defects", type=float, default=0.2, help="share of defective parts")
    parser.add_argument("--limit", type=int, help="stop the conveyor after this many parts")
    parser.add_argument("--area", type=int, nargs=4, metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"))
    parser.add_argument("--engine", choices=("onnx", "torch"), default="onnx")
    parser.add_argument("--save", type=Path, help="also write an .mp4. Keep MVTec images private")
    parser.add_argument("--no-window", action="store_true")
    arguments = parser.parse_args(words)
    if arguments.rate <= 0 or not 0 <= arguments.defects < 1:
        parser.error("--rate must be above 0, and --defects from 0 to below 1")
    return arguments


def main() -> None:
    """Run the live inspection."""
    arguments = parse_arguments()
    config = load_config()
    inspector = Inspector(config, arguments.engine)
    if arguments.source == "conveyor":
        source = conveyor(
            config, arguments.category, arguments.rate, arguments.defects, arguments.limit
        )
    elif arguments.source.isdigit():
        source = CameraSource(cv2.VideoCapture(int(arguments.source)))
    else:
        source = VideoSource(Path(arguments.source))

    window = None
    if not arguments.no_window:
        from vision.window import Window  # a computer without a screen may not have tkinter

        window = Window(f"Inspection: {arguments.category}")
    writer = None

    def show(panel: np.ndarray, frame: Frame) -> bool:
        nonlocal writer
        if arguments.save:
            if writer is None:
                arguments.save.parent.mkdir(parents=True, exist_ok=True)
                code, size = cv2.VideoWriter_fourcc(*"mp4v"), panel.shape[1::-1]
                writer = cv2.VideoWriter(str(arguments.save), code, source.rate, size)
            # Repeat the picture for every missed part, so the video keeps the real speed.
            for _ in range(1 + frame.missed):
                writer.write(cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        if window:
            window.show(panel)
            return window.is_open
        return True

    counts = run(source, inspector, arguments.category, show, arguments.area)
    if writer:
        writer.release()
    if window:
        window.close()
    total = counts.accepted + counts.rejected
    print(
        f"Inspected {total}: {counts.accepted} accepted, {counts.rejected} rejected. "
        f"Missed {counts.missed}."
    )


if __name__ == "__main__":
    main()
