"""Take photos of your own object, for a model that fits your webcam.

Example: ``uv run python scripts/capture.py coin train good``

PatchCore learns from good parts only. Take them like this:
* ``train good``: 50 to 150 photos. Use several good objects, and turn and move them a little.
* ``test good``: 10 to 30 photos of good objects that are not in the training photos.
* ``test scratch``, ``test missing_piece`` and so on: 10 to 30 photos of real defects.

Light and position matter more than the camera:
* Fix the camera, for example on a pile of books, looking straight down. Do not move it again.
* Use one lamp from the side and a plain, dark background. Close the curtains: daylight changes.
* Take good and defective photos in turns, in the same session. Otherwise the model may learn the
  light instead of the defect. MVTec has this problem in some categories.

Space takes a photo, Escape ends. The square shows what is saved.
"""

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from vision.config import PROJECT_ROOT

CUSTOM_DATA = PROJECT_ROOT / "data" / "custom"  # ignored by git


def central_square(picture: np.ndarray, share: float) -> tuple[int, int, int]:
    """Return left, top and side of a square in the middle. ``share`` is its part of the height."""
    height, width = picture.shape[:2]
    side = int(min(height, width) * share)
    return (width - side) // 2, (height - side) // 2, side


def photo_problems(photo: np.ndarray) -> list[str]:
    """Return what is wrong with a photo, so that bad ones are noticed at once."""
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    problems = []
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 20:  # few sharp edges
        problems.append("blurred?")
    if (gray > 250).mean() > 0.05:
        problems.append("too bright")
    if gray.mean() < 25:
        problems.append("too dark")
    return problems


def next_path(folder: Path) -> Path:
    """Return the first free name: 000.png, 001.png and so on. Never overwrites a photo."""
    numbers = [int(path.stem) for path in folder.glob("*.png") if path.stem.isdigit()]
    return folder / f"{max(numbers, default=-1) + 1:03}.png"


def main() -> None:
    """Show the camera and save a photo at every press of the space key."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("object", help="for example coin")
    parser.add_argument("split", choices=("train", "test"))
    parser.add_argument("kind", help="good, or the name of the defect")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--share", type=float, default=0.8, help="size of the square, 0 to 1")
    arguments = parser.parse_args()
    for name in (arguments.object, arguments.kind):
        if not re.fullmatch(r"[a-z0-9_]+", name):
            parser.error(f"{name!r}: use only small letters, digits and _")
    if arguments.split == "train" and arguments.kind != "good":
        parser.error("the training photos must all be good")
    if not 0 < arguments.share <= 1:
        parser.error("--share must be above 0 and at most 1")

    from vision.window import Window

    folder = CUSTOM_DATA / arguments.object / arguments.split / arguments.kind
    folder.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(arguments.camera)
    window = Window(f"{arguments.object}: {arguments.split} {arguments.kind}")
    message = "Space: photo   Escape: end"
    while window.is_open:
        found, picture = camera.read()
        if not found:
            print("The camera gives no picture. Is another program using it?")
            break
        left, top, side = central_square(picture, arguments.share)
        photo = picture[top : top + side, left : left + side].copy()
        problems = photo_problems(photo)
        if window.take_key() == "space":
            path = next_path(folder)
            cv2.imwrite(str(path), photo)
            message = f"saved {path.name}"
        cv2.rectangle(picture, (left, top), (left + side, top + side), (80, 200, 80), 2)
        for line, text in enumerate([message, *problems]):
            place = (12, 30 + 28 * line)
            cv2.putText(picture, text, place, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        window.show(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
    camera.release()
    window.close()
    print(f"{len(list(folder.glob('*.png')))} photos in {folder}")


if __name__ == "__main__":
    main()
