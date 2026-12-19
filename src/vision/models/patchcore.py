"""PatchCore: find defects by comparing patches with good ones.

Paper: Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022.

The idea in four steps:
1. Cut each good image into patches and describe each patch with a pretrained network.
2. Keep a small, representative set of these descriptions: the memory bank.
3. Describe each patch of a new image in the same way, and find the most similar stored patch.
4. If even the best match is far away, the patch looks like nothing seen on good parts: an anomaly.

There is no training in the usual sense. "Fitting" only means filling the memory bank.

Differences from the paper, chosen to keep the code simple:
* Neighbourhoods are averaged per channel and the two layers are joined at full length (1,536
  numbers), as anomalib does. The paper's code also squeezes both to 1,024 numbers.
* The image score is the highest patch score, without the paper's extra weighting.
"""

from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from vision.config import PatchCoreConfig
from vision.models.backbone import Backbone
from vision.models.coreset import greedy_coreset, project


class PatchCore(nn.Module):
    """One detector for one category of parts."""

    def __init__(self, config: PatchCoreConfig, weights: str | None = None) -> None:
        """Create an empty detector. ``weights`` replaces the configured weights, for tests."""
        super().__init__()
        self.config = config
        self.backbone = Backbone(config.backbone, config.layers, weights or config.weights)
        self.register_buffer("bank", torch.empty(0))

    # ---- Describing patches ----

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """Describe every patch of every image.

        Args:
            images: Prepared images, shape (images, 3, 224, 224).

        Returns:
            Shape (images, length, 28, 28): one description per position on a 28 x 28 grid.
        """
        size = self.config.neighbourhood
        # Averaging over the 3 x 3 neighbours lets each patch know its surroundings, and makes the
        # result less sensitive to the part being moved by a few pixels.
        layers = [
            F.avg_pool2d(features, size, stride=1, padding=size // 2)
            for features in self.backbone(images)
        ]
        # Layer 2 is finer (28 x 28) and sees texture. Layer 3 is coarser (14 x 14) and sees shape.
        # Enlarging layer 3 lines them up, so that each position gets both descriptions.
        grid = layers[0].shape[-2:]
        resized = [F.interpolate(f, grid, mode="bilinear", align_corners=False) for f in layers]
        return torch.cat(resized, dim=1)

    # ---- Filling the memory bank ----

    @torch.inference_mode()
    def fit(self, batches: Iterable[torch.Tensor], seed: int) -> None:
        """Fill the memory bank from batches of good images."""
        kept, projected = [], []
        for images in batches:
            patches = _as_rows(self.embed(images.to(self.device)))
            projected.append(project(patches, self.config.projection_size, seed))
            # Half precision halves the memory. Hundreds of images make gigabytes of patches.
            kept.append(patches.half().cpu())
        patches = torch.cat(kept)
        count = max(1, int(len(patches) * self.config.coreset_ratio))
        chosen = greedy_coreset(torch.cat(projected), count, seed)
        self.bank = patches[chosen.cpu()].float().to(self.device)

    # ---- Judging new images ----

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Score a batch of prepared images.

        Returns:
            The image scores, shape (images,), and the anomaly maps, shape (images, 224, 224).
            Higher means more unusual. The scores are distances, not probabilities.
        """
        if not len(self.bank):
            raise RuntimeError("The memory bank is empty. Call fit() or load() first.")
        features = self.embed(images.to(self.device))
        count, _, height, width = features.shape
        distances = nearest_distance(_as_rows(features), self.bank)
        grid = distances.reshape(count, 1, height, width)

        # One bad patch is enough to reject a part, so the worst patch decides.
        scores = grid.amax(dim=(1, 2, 3))
        maps = F.interpolate(grid, images.shape[-2:], mode="bilinear", align_corners=False)
        return scores, gaussian_blur(maps, self.config.smoothing_sigma)[:, 0]

    # ---- Saving and loading ----

    def save(self, path: Path) -> None:
        """Save the memory bank and its settings. The public backbone weights are not included."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"bank": self.bank.half().cpu(), "config": self.config.model_dump(mode="json")}, path
        )

    def load(self, path: Path) -> None:
        """Load a memory bank. Refuse one that was made with other settings."""
        saved = torch.load(path, weights_only=True)
        if saved["config"] != self.config.model_dump(mode="json"):
            raise ValueError(f"{path} was made with different PatchCore settings")
        self.bank = saved["bank"].float().to(self.device)

    @property
    def device(self) -> torch.device:
        """Say where the model runs."""
        return next(self.backbone.parameters()).device

    @property
    def bank_megabytes(self) -> float:
        """Return the memory the bank needs while running."""
        return self.bank.numel() * self.bank.element_size() / 1024**2


def _as_rows(features: torch.Tensor) -> torch.Tensor:
    """Turn (images, length, height, width) into one row per patch."""
    return features.permute(0, 2, 3, 1).flatten(0, 2)


def nearest_distance(patches: torch.Tensor, bank: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Return the distance from each patch to the most similar row of the bank.

    Patches are handled in chunks, because the full distance table would not fit in GPU memory.
    """
    return torch.cat([torch.cdist(part, bank).amin(dim=1) for part in patches.split(chunk)])


def gaussian_blur(maps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Smooth maps of shape (images, 1, height, width), to hide the blocky patch grid."""
    radius = int(4 * sigma + 0.5)
    offsets = torch.arange(-radius, radius + 1, device=maps.device, dtype=maps.dtype)
    weights = torch.exp(-(offsets**2) / (2 * sigma**2))
    weights = weights / weights.sum()
    # Blurring rows and then columns gives the same result as one square blur, with less work.
    maps = F.conv2d(F.pad(maps, (radius, radius, 0, 0), "reflect"), weights.view(1, 1, 1, -1))
    return F.conv2d(F.pad(maps, (0, 0, radius, radius), "reflect"), weights.view(1, 1, -1, 1))
