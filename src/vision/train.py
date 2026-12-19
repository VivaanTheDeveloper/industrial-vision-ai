"""Build the memory bank that the demo uses, one per category.

Uses only the ``fit`` part of the splits. The standard benchmark fits its own models on all training
images, because papers do. Those models are not saved.
"""

from pathlib import Path

import pandas as pd
import torch

from vision.config import PROJECT_ROOT, Config, load_config, seed_everything
from vision.data.datasets import InspectionDataset, batches
from vision.models.patchcore import PatchCore


def bank_path(category: str) -> Path:
    """Return where the memory bank of a category is saved. Git ignores this folder."""
    return PROJECT_ROOT / "models" / "patchcore" / f"{category}.pt"


def fit_category(images: pd.DataFrame, config: Config, device: str) -> PatchCore:
    """Fit PatchCore on the ``fit`` images of one category."""
    seed_everything(config.seed)
    fit = InspectionDataset(images[images["part"] == "fit"], config.data.root, config.image)
    model = PatchCore(config.patchcore).to(device)
    model.fit((batch["image"] for batch in batches(fit)), config.seed)
    return model


def main() -> None:
    """Build and save all memory banks."""
    config = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = pd.read_csv(config.data.splits, keep_default_na=False)
    for category, images in splits.groupby("category"):
        model = fit_category(images, config, device)
        model.save(bank_path(category))
        print(f"{category}: {len(model.bank)} patches, {model.bank_megabytes:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
