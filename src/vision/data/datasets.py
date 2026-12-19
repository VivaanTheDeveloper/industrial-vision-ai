"""Feed prepared images to PyTorch."""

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
