"""Let PyTorch stand in for the exported model. Useful with a GPU, or before exporting."""

import numpy as np
import torch

from vision.config import PatchCoreConfig
from vision.models.patchcore import PatchCore
from vision.train import bank_path


class TorchEngine:
    """PatchCore with the same interface as ``OnnxPatchCore``."""

    def __init__(self, config: PatchCoreConfig) -> None:
        """Load the network, on the GPU if there is one."""
        self.model = PatchCore(config).to("cuda" if torch.cuda.is_available() else "cpu")

    def load(self, category: str) -> None:
        """Load the memory bank of a category."""
        self.model.load(bank_path(category))

    def bank_shape(self, category: str) -> tuple[int, int]:
        """Return the number and length of the stored patches."""
        self.load(category)
        return tuple(self.model.bank.shape)

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return image scores and anomaly maps."""
        scores, maps = self.model(torch.from_numpy(images))
        return scores.cpu().numpy(), maps.cpu().numpy()
