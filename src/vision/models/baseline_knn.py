"""The simple baseline: PatchCore's idea applied to whole images instead of patches.

Each image becomes one description. The score is the distance to the most similar good image. The
difference to PatchCore therefore shows what looking at patches adds. This model cannot say where a
defect is.
"""

from collections.abc import Iterable

import torch
from torch import nn

from vision.models.backbone import Backbone
from vision.models.patchcore import nearest_distance


class WholeImageBaseline(nn.Module):
    """Nearest-neighbour anomaly detector on whole-image descriptions."""

    def __init__(self, backbone: str, weights: str | None) -> None:
        """Use the network's last average, its summary of the entire image."""
        super().__init__()
        self.backbone = Backbone(backbone, ("avgpool",), weights)
        self.register_buffer("bank", torch.empty(0))

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """Return one description per image."""
        device = next(self.backbone.parameters()).device
        return self.backbone(images.to(device))[0].flatten(1)

    @torch.inference_mode()
    def fit(self, batches: Iterable[torch.Tensor]) -> None:
        """Remember every good image."""
        self.bank = torch.cat([self.embed(images) for images in batches])

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return one score per image. Higher means more unusual."""
        return nearest_distance(self.embed(images), self.bank)
