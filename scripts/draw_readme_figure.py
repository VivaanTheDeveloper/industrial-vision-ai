"""Draw the README example with washers made in code, because MVTec images must not be published.

It shows what the output looks like. It says nothing about performance on real parts.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from vision.calibration import pixel_threshold
from vision.config import PROJECT_ROOT, load_config
from vision.data.transforms import prepare_image, prepare_mask, resize_and_crop
from vision.localisation_report import draw_examples
from vision.models.patchcore import PatchCore
from vision.synthetic import draw_washer

FIGURE = PROJECT_ROOT / "docs" / "images" / "localisation.png"


def main() -> None:
    """Fit on good washers, choose a threshold on other good ones, and draw four new washers."""
    config = load_config()
    model = PatchCore(config.patchcore).to("cuda" if torch.cuda.is_available() else "cpu")

    def photo(kind: str, seed: int) -> Image.Image:
        return Image.fromarray(draw_washer(kind, seed)[0][..., ::-1])

    def prepared(kind: str, seeds: range) -> torch.Tensor:
        images = [prepare_image(photo(kind, seed), config.image) for seed in seeds]
        return torch.from_numpy(np.stack(images))

    model.fit(prepared("good", range(60)).split(16), config.seed)
    good_maps = [m for part in prepared("good", range(100, 140)).split(16) for m in model(part)[1]]
    threshold = pixel_threshold(
        [m.cpu().numpy() for m in good_maps],
        config.localisation.min_area,
        config.calibration.max_false_reject_rate,
    )

    examples = []
    for kind in ("good", "scratch", "stain", "missing_hole"):
        mask = Image.fromarray(draw_washer(kind, 200)[1])
        examples.append(
            (
                kind,
                resize_and_crop(photo(kind, 200), config.image, Image.Resampling.BILINEAR),
                prepare_mask(mask, config.image),
                model(prepared(kind, range(200, 201)))[1][0].cpu().numpy(),
            )
        )
    figure = draw_examples(examples, threshold, config)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE, dpi=90)
    plt.close(figure)
    print(f"Wrote {FIGURE}")


if __name__ == "__main__":
    main()
