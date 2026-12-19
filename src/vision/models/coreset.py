"""Shrink a memory bank while keeping it representative.

Thousands of patches of plain metal look the same, so storing them all wastes memory and time. But a
random sample would mostly contain plain metal and miss rare normal patches, such as a logo, which
would then raise false alarms. Greedy selection avoids this: it always adds the patch that is
furthest from everything chosen so far, so rare patches are picked early.
"""

import torch


def project(features: torch.Tensor, size: int, seed: int) -> torch.Tensor:
    """Squeeze long vectors into ``size`` numbers with a random matrix.

    Random projection roughly keeps the distances between vectors (Johnson-Lindenstrauss lemma).
    That is enough to choose patches, and makes choosing them much faster.
    """
    if features.shape[1] <= size:
        return features
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.randn(features.shape[1], size, generator=generator) / size**0.5
    return features @ matrix.to(features)


def greedy_coreset(features: torch.Tensor, count: int, seed: int) -> torch.Tensor:
    """Choose ``count`` rows that cover all rows as evenly as possible.

    Args:
        features: One row per patch.
        count: How many rows to keep.
        seed: Decides the first row. The rest follows from it.

    Returns:
        The chosen row numbers, in the order in which they were chosen.
    """
    if not 0 < count <= len(features):
        raise ValueError(f"cannot choose {count} of {len(features)} rows")
    generator = torch.Generator().manual_seed(seed)
    current = torch.randint(len(features), (1,), generator=generator).to(features.device)
    chosen = torch.empty(count, dtype=torch.long, device=features.device)
    lengths = features.square().sum(1)
    nearest = torch.full_like(lengths, torch.inf)  # squared distance to the closest chosen row
    for i in range(count):
        chosen[i] = current
        # |a - b|^2 = |a|^2 + |b|^2 - 2ab, which avoids building the large difference a - b.
        distance = lengths + lengths[current] - 2 * (features @ features[current[0]])
        nearest = torch.minimum(nearest, distance)
        nearest[current] = -torch.inf  # never choose the same row twice
        current = nearest.argmax(dim=0, keepdim=True)
    return chosen
