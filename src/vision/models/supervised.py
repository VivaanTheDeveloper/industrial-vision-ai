"""The supervised comparison: a pretrained ResNet-18, fine-tuned on labelled images.

PatchCore only learns what good parts look like. This classifier also sees defects, and learns what
separates the two. That is powerful for defects like those it has seen. Nothing in its training
says what to do with a new kind of defect.

Fine-tuning (transfer learning) means starting from a network that already knows edges, textures and
shapes, and adjusting all its weights a little. From scratch, a few dozen defects would not be
enough.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import get_model

from vision.config import SupervisedConfig
from vision.data.transforms import IMAGENET_MEAN, IMAGENET_STD


def augment(
    images: torch.Tensor,
    crop: int,
    config: SupervisedConfig,
    quarter_turns: bool,
    generator: torch.Generator,
) -> torch.Tensor:
    """Return randomly changed copies, so the network cannot learn the photos by heart.

    Every change must keep a good part good and a defect visible:
    * No mirroring. A mirrored metal nut looks like one lying upside down, which is the defect
      ``flip``. A mirrored cable has its colours in the wrong order, which is ``cable_swap``.
    * Quarter turns only where parts lie in any direction anyway.
    * Small turns and shifts, less than the margin around the crop, so no empty border appears.
    * Brightness and contrast, so that the lamp is not a clue. Not the hue: some defects are stains.

    Args:
        images: Values from 0 to 1, shape (images, 3, size, size), larger than the crop.
        crop: Side of the returned images.
        config: Strength of the changes.
        quarter_turns: Whether to also turn by 0, 90, 180 or 270 degrees.
        generator: Source of the random numbers, on the CPU.
    """
    count, size = len(images), images.shape[-1]

    def between(limit: float) -> torch.Tensor:
        return (torch.rand(count, generator=generator) * 2 - 1) * limit

    angle = torch.deg2rad(between(config.max_rotation_degrees))
    if quarter_turns:
        angle = angle + torch.randint(4, (count,), generator=generator) * math.pi / 2
    cos, sin, zoom = angle.cos(), angle.sin(), crop / size
    # The grid runs from -1 to 1, so one image side is 2 units long.
    shift_x, shift_y = between(2 * config.max_shift), between(2 * config.max_shift)
    rows = [cos * zoom, -sin * zoom, shift_x, sin * zoom, cos * zoom, shift_y]
    matrix = torch.stack(rows, dim=1).view(count, 2, 3).to(images)
    grid = F.affine_grid(matrix, [count, 3, crop, crop], align_corners=False)
    changed = F.grid_sample(images, grid, padding_mode="border", align_corners=False)

    contrast = 1 + between(config.max_contrast_change).to(images).view(-1, 1, 1, 1)
    brightness = 1 + between(config.max_brightness_change).to(images).view(-1, 1, 1, 1)
    average = changed.mean(dim=(1, 2, 3), keepdim=True)
    return (((changed - average) * contrast + average) * brightness).clamp(0, 1)


def normalise(images: torch.Tensor) -> torch.Tensor:
    """Scale the colours the way the pretrained network expects them."""
    mean = torch.as_tensor(IMAGENET_MEAN).to(images).view(3, 1, 1)
    std = torch.as_tensor(IMAGENET_STD).to(images).view(3, 1, 1)
    return (images - mean) / std


def fit_classifier(
    images: torch.Tensor,
    labels: np.ndarray,
    config: SupervisedConfig,
    crop: int,
    quarter_turns: bool,
    seed: int,
    device: str,
) -> nn.Module:
    """Fine-tune the network.

    It runs for a fixed number of steps. Stopping at the best validation score would need more
    defects than we have: the best moment would mostly be luck.

    Args:
        images: uint8, shape (images, 3, size, size), larger than the crop.
        labels: Class number of each image, starting at 0.
        config: Training settings.
        crop: Side of the square the network sees.
        quarter_turns: See ``augment``.
        seed: Makes the order, the augmentation and the new last layer repeatable.
        device: Where to train.
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    labels = torch.as_tensor(labels, dtype=torch.long)
    counts = torch.bincount(labels)

    model = get_model(config.backbone, weights=config.weights)
    model.fc = nn.Linear(model.fc.in_features, len(counts))
    model.to(device).train()

    # There are far more good parts than defects. Without weights, "always good" would be a cheap
    # answer. With them, all classes matter the same in total.
    weights = (len(labels) / (len(counts) * counts)).float().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.steps)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    order = torch.empty(0, dtype=torch.long)
    for _ in range(config.steps):
        while len(order) < config.batch_size:  # go through all images before repeating any
            order = torch.cat([order, torch.randperm(len(images), generator=generator)])
        chosen, order = order[: config.batch_size], order[config.batch_size :]
        batch = images[chosen].to(device).float() / 255
        batch = normalise(augment(batch, crop, config, quarter_turns, generator))
        with torch.autocast(device, enabled=device == "cuda"):
            loss = F.cross_entropy(model(batch), labels[chosen].to(device), weight=weights)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
    return model.eval()


@torch.inference_mode()
def predict(model: nn.Module, images: torch.Tensor, crop: int) -> np.ndarray:
    """Return the raw outputs, shape (images, classes), for the unchanged central crops."""
    device = next(model.parameters()).device
    edge = (images.shape[-1] - crop) // 2
    centre = images[..., edge : edge + crop, edge : edge + crop]
    found = [model(normalise(part.to(device).float() / 255)).cpu() for part in centre.split(64)]
    return torch.cat(found).numpy()
