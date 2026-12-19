"""List every image of the dataset in one CSV file.

Why a manifest: every later step reads this table instead of searching folders, so all steps agree
on what each image is. The hashes let a test prove that no image is in two splits.
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from vision.config import load_config

COLUMNS = [
    "path", "category", "split", "label", "defect_type", "mask_path", "sha256", "width", "height",
    "channels",
]  # fmt: skip


def describe_image(path: Path, root: Path) -> dict[str, object]:
    """Describe one image. Its folder names say what it is: category/split/defect type/file.png."""
    category, split, defect_type, _ = path.relative_to(root).parts
    data = path.read_bytes()
    # Decoding the whole image, not just its header, also finds files that are cut off.
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) if data else None
    if image is None:
        raise ValueError(f"Cannot read image {path}")

    mask = root / category / "ground_truth" / defect_type / f"{path.stem}_mask.png"
    return {
        "path": path.relative_to(root).as_posix(),
        "category": category,
        "split": split,
        "label": "good" if defect_type == "good" else "defect",
        "defect_type": defect_type,
        "mask_path": mask.relative_to(root).as_posix() if mask.exists() else "",
        "sha256": sha256(data).hexdigest(),
        "width": image.shape[1],
        "height": image.shape[0],
        "channels": 1 if image.ndim == 2 else image.shape[2],
    }


def build_manifest(root: Path) -> pd.DataFrame:
    """Describe all train and test images, sorted by path so the file is the same every time."""
    paths = sorted(p for split in ("train", "test") for p in root.glob(f"*/{split}/*/*.png"))
    if not paths:
        raise FileNotFoundError(f"No images in {root}. Run `make data` first.")
    # Reading files and decoding PNGs both release Python's lock, so threads really run in parallel.
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(lambda path: describe_image(path, root), paths))
    return pd.DataFrame(rows, columns=COLUMNS).sort_values("path", ignore_index=True)


def read_manifest(path: Path) -> pd.DataFrame:
    """Read the manifest. Empty mask paths stay empty strings instead of turning into NaN."""
    return pd.read_csv(path, keep_default_na=False)


def main() -> None:
    """Write the manifest named in the settings."""
    data = load_config().data
    manifest = build_manifest(data.root)
    manifest.to_csv(data.manifest, index=False, lineterminator="\n")
    print(f"Wrote {len(manifest)} images to {data.manifest}")


if __name__ == "__main__":
    main()
