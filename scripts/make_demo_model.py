"""Train a small PatchCore on drawn washers, so that the demo and CI run without MVTec.

It uses the real training, calibration and export code. Only the pretrained network is smaller. The
results say nothing about real parts. Everything is written to ``models/demo/``, which git ignores.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from vision.calibration import pixel_threshold, score_threshold
from vision.config import DEFAULT_CONFIG, PROJECT_ROOT, Config, load_config
from vision.data.transforms import prepare_image
from vision.freeze import MARGIN, file_hash
from vision.models.export_onnx import export_bank, export_networks
from vision.models.patchcore import PatchCore
from vision.synthetic import draw_washer

FOLDER = PROJECT_ROOT / "models" / "demo"
CATEGORY = "washer"
TRAINING = range(30)
CALIBRATION = range(100, 140)
SAMPLES = {
    "good": range(200, 220),
    "scratch": range(300, 305),
    "stain": range(400, 405),
    "missing_hole": range(500, 505),
}


def washers(seeds: range, config: Config) -> torch.Tensor:
    """Draw good washers and prepare them for the model."""
    photos = [Image.fromarray(draw_washer("good", seed)[0][..., ::-1]) for seed in seeds]
    return torch.from_numpy(np.stack([prepare_image(photo, config.image) for photo in photos]))


def write_settings(folder: Path) -> Config:
    """Write the normal settings with a smaller network, and paths to the drawn samples."""
    settings = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    settings["patchcore"]["backbone"] = "resnet18"
    settings["data"] |= {"root": "data/images", "focus_categories": [CATEGORY]}
    path = folder / "settings.yaml"
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8", newline="\n")
    return load_config(path)


def write_samples(folder: Path) -> None:
    """Draw washers to try out. The model has seen none of them."""
    rows = []
    for defect, seeds in SAMPLES.items():
        for seed in seeds:
            name = f"{CATEGORY}/{defect}/{seed}.png"
            path = folder / "data" / "images" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), draw_washer(defect, seed)[0])
            label = "good" if defect == "good" else "defect"
            rows.append((name, CATEGORY, label, defect, "held_out"))
    table = pd.DataFrame(rows, columns=["path", "category", "label", "defect_type", "part"])
    table.to_csv(folder / "data" / "splits.csv", index=False)


def main(folder: Path = FOLDER) -> None:
    """Train, choose thresholds on other good washers, export and draw samples."""
    folder.mkdir(parents=True, exist_ok=True)
    config = write_settings(folder)
    model = PatchCore(config.patchcore)
    model.fit([washers(TRAINING, config)], seed=config.seed)

    scores, maps = model(washers(CALIBRATION, config))
    rate = config.calibration.max_false_reject_rate
    marked = pixel_threshold(maps.numpy(), config.localisation.min_area, rate)
    export_networks(model, folder / "onnx", config.image.crop)
    export_bank(model, CATEGORY, folder / "onnx")
    limits = {
        "image_threshold": score_threshold(scores.tolist(), rate) + MARGIN,
        "pixel_threshold": marked + MARGIN,
        "good_parts": len(scores),
        "model_sha256": file_hash(folder / "onnx" / "banks" / f"{CATEGORY}.npy"),
    }
    text = json.dumps({"patchcore": {CATEGORY: limits}}, indent=2) + "\n"
    (folder / "thresholds.json").write_text(text, encoding="utf-8", newline="\n")
    write_samples(folder)
    print(f"Wrote {folder}")


if __name__ == "__main__":
    main()
