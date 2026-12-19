"""Find photos that show the same physical part.

MVTec photographed some parts more than once, for example a tile before and after it was damaged.
Such photos have different file hashes, so the hash test cannot see them. If one lands in
calibration and the other in held-out, the held-out result looks better than it should.

Method: compare every two images of a category, allowing for shifts, quarter turns and mirroring.
The result is a list of pairs that the split code keeps together.

Limits: parts turned by other angles are not found. A pair of different parts that merely look alike
does little harm, because it only ties two images together.
"""

import numpy as np
import pandas as pd
import torch
from PIL import Image

from vision.config import load_config, seed_everything
from vision.data.manifest import read_manifest

SIZE = 128

# Pairs above these similarities are treated as the same part. How alike two different parts look
# depends on the category, so each has its own limit, placed by looking at the pairs around it.
# cable, capsule and grid are missing because no pair stood out from the rest there.
LIMITS = {
    "bottle": 0.98,
    "carpet": 0.55,
    "hazelnut": 0.58,
    "leather": 0.45,
    "metal_nut": 0.95,
    "pill": 0.975,
    "screw": 0.94,
    "tile": 0.50,
    "toothbrush": 0.98,
    "transistor": 0.955,
    "wood": 0.45,
    "zipper": 0.965,
}


def similarity_matrix(images: torch.Tensor) -> np.ndarray:
    """Compare all images with each other. 1 means the same picture.

    Correlation multiplies two images pixel by pixel and adds up the result, which is large if
    bright and dark areas coincide. The Fourier transform gives this for every possible shift at
    once, and we keep the best one.

    Args:
        images: Grayscale images, shape (count, side, side).
    """
    images = images.float()
    # Remove slow brightness changes, so that only the pattern counts and not the light.
    shading = torch.nn.functional.avg_pool2d(
        images[:, None], 15, stride=1, padding=7, count_include_pad=False
    )[:, 0]
    images = images - shading
    images = images - images.mean((1, 2), keepdim=True)
    images = images / images.flatten(1).norm(dim=1).clamp_min(1e-6)[:, None, None]

    spectra = torch.fft.rfft2(images)
    best = torch.zeros(len(images), len(images), device=images.device)
    for mirrored in (images, images.flip(2)):
        for turns in range(4):
            other = torch.fft.rfft2(torch.rot90(mirrored, turns, (1, 2))).conj()
            for i, spectrum in enumerate(spectra):
                for start in range(0, len(images), 128):
                    part = slice(start, start + 128)
                    shifts = torch.fft.irfft2(spectrum * other[part], s=images.shape[1:])
                    best[i, part] = torch.maximum(best[i, part], shifts.amax((1, 2)))
    return torch.maximum(best, best.T).cpu().numpy()


def pairs_above(similarity: np.ndarray, paths: list[str], limit: float) -> pd.DataFrame:
    """List the pairs of images that are more alike than the limit."""
    first, second = np.triu_indices(len(paths), k=1)
    chosen = similarity[first, second] > limit
    return pd.DataFrame(
        {
            "path_a": np.array(paths, dtype=object)[first[chosen]],
            "path_b": np.array(paths, dtype=object)[second[chosen]],
            "similarity": similarity[first, second][chosen].round(3),
        }
    )


def main() -> None:
    """Write the pairs for all categories to the file named in the settings."""
    config = load_config()
    seed_everything(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = read_manifest(config.data.manifest)
    found = []
    for category, limit in LIMITS.items():
        paths = manifest.loc[manifest["category"] == category, "path"].tolist()
        images = []
        for path in paths:
            with Image.open(config.data.root / path) as image:
                small = image.convert("L").resize((SIZE, SIZE), Image.Resampling.BOX)
                images.append(np.asarray(small))
        stack = torch.from_numpy(np.stack(images)).to(device)
        found.append(pairs_above(similarity_matrix(stack), paths, limit))
        print(f"{category}: {len(found[-1])} pairs", flush=True)
    pairs = pd.concat(found)
    pairs.to_csv(config.data.same_part_pairs, index=False, lineterminator="\n")
    print(f"Wrote {len(pairs)} pairs to {config.data.same_part_pairs}")


if __name__ == "__main__":
    main()
