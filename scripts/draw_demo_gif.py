"""Record the live view as a GIF for the README, with the washer model from ``make demo-model``.

The washers are drawn in code, because MVTec images must not be published. The GIF shows how the
system looks. It says nothing about accuracy or speed with the MVTec models.
"""

import cv2
import numpy as np
from PIL import Image

from scripts.make_demo_model import CATEGORY, FOLDER, SAMPLES
from vision.config import PROJECT_ROOT, load_config
from vision.inference import Inspector
from vision.stream import Frame, TimedSource, run
from vision.synthetic import draw_washer

GIF = PROJECT_ROOT / "docs" / "images" / "live_demo.gif"
PARTS = ("good", "scratch", "good", "good", "stain", "good", "missing_hole", "good")
RATE = 1.0  # parts per second
WIDTH = 640


def main() -> None:
    """Inspect eight washers that the model has not seen, and save what the window would show."""
    inspector = Inspector(
        load_config(FOLDER / "settings.yaml"),
        thresholds=FOLDER / "thresholds.json",
        models=FOLDER / "onnx",
    )
    seeds = {kind: iter(numbers) for kind, numbers in SAMPLES.items()}
    parts = [(kind, next(seeds[kind])) for kind in PARTS]  # the first ones, not the best ones

    def load(index: int) -> Frame:
        kind, seed = parts[index]
        return Frame(Image.fromarray(draw_washer(kind, seed)[0][..., ::-1]), str(seed), kind)

    pictures = []

    def keep(panel: np.ndarray, _: Frame) -> bool:
        height = round(panel.shape[0] * WIDTH / panel.shape[1])
        small = cv2.resize(panel, (WIDTH, height), interpolation=cv2.INTER_AREA)
        pictures.append(Image.fromarray(small).quantize(128, dither=Image.Dither.NONE))
        return True

    run(TimedSource(load, len(parts), RATE), inspector, CATEGORY, keep)
    GIF.parent.mkdir(parents=True, exist_ok=True)
    pictures[0].save(
        GIF, save_all=True, append_images=pictures[1:], duration=round(1000 / RATE), loop=0
    )
    print(f"Wrote {GIF}, {GIF.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
