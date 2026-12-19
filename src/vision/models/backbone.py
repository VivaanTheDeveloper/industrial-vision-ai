"""A pretrained network, used only to describe images.

The network learned on ImageNet to tell 1,000 everyday things apart. To do that it had to learn to
see edges, textures and shapes, and these descriptions also work for metal nuts. We never train it.
"""

import torch
from torch import nn
from torchvision.models import get_model
from torchvision.models.feature_extraction import create_feature_extractor


class Backbone(nn.Module):
    """Return the output of chosen layers for a batch of images."""

    def __init__(self, name: str, layers: tuple[str, ...], weights: str | None) -> None:
        """Load a torchvision model and drop everything after the last chosen layer.

        Args:
            name: torchvision model name.
            layers: Names of the layers to return, for example ``layer2``.
            weights: torchvision weights name, or None for random weights (tests only).
        """
        super().__init__()
        self.layers = layers
        self.network = create_feature_extractor(get_model(name, weights=weights), list(layers))
        # Evaluation mode: batch normalisation uses stored averages, so the result for one image
        # does not depend on which other images are in the batch.
        self.eval().requires_grad_(False)

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Return one tensor per layer, shape (images, channels, height, width)."""
        found = self.network(images)
        return [found[layer] for layer in self.layers]
