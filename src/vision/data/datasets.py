"""Feed prepared images to PyTorch."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from vision.config import ImageConfig
from vision.data.transforms import prepare_image, prepare_mask, read_image


class InspectionDataset(Dataset):
    """Images with their masks and labels, in the order of the given table rows."""

    def __init__(self, rows: pd.DataFrame, root: Path, size: ImageConfig) -> None:
        """Take rows with the columns ``path``, ``label`` and ``mask_path``."""
        self.rows = rows[["path", "label", "mask_path"]].to_dict("records")
        self.root = root
        self.size = size

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        """Load one image. Good images get an empty mask."""
        row = self.rows[index]
        if row["mask_path"]:
            with Image.open(self.root / row["mask_path"]) as mask_file:
                mask = prepare_mask(mask_file, self.size)
        else:
            mask = np.zeros((self.size.crop, self.size.crop), bool)
        return {
            "image": torch.from_numpy(
                prepare_image(read_image(self.root / row["path"]), self.size)
            ),
            "mask": torch.from_numpy(mask),
            "is_defect": row["label"] == "defect",
            "path": row["path"],
        }


def batches(dataset: InspectionDataset, size: int = 16) -> Iterator[dict[str, object]]:
    """Yield the images in order, in batches.

    Threads load the images, because Pillow works in parallel there. PyTorch's DataLoader would
    start extra processes instead, and each needs hundreds of megabytes of memory on Windows.
    """
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(dataset), size):
            items = list(
                pool.map(dataset.__getitem__, range(start, min(start + size, len(dataset))))
            )
            yield {
                "image": torch.stack([item["image"] for item in items]),
                "mask": torch.stack([item["mask"] for item in items]),
                "is_defect": torch.tensor([item["is_defect"] for item in items]),
                "path": [item["path"] for item in items],
            }
