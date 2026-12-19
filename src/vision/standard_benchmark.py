"""Compare the anomaly models on all 15 categories, in the same way as published papers.

This uses MVTec's official split: fit on all its training images, test on all its test images. The
metrics need no threshold. Nothing is tuned on the results: the settings were fixed beforehand.

The deployed models are different. They keep some good images aside for calibration, see splits.py.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from vision.config import PROJECT_ROOT, Config, load_config, seed_everything
from vision.data.datasets import InspectionDataset, batches
from vision.data.manifest import read_manifest
from vision.evaluate import aupro, image_auroc, pixel_auroc
from vision.models.baseline_knn import WholeImageBaseline
from vision.models.patchcore import PatchCore

RESULTS = PROJECT_ROOT / "results" / "benchmark.json"
TABLE = PROJECT_ROOT / "results" / "benchmark.md"
TEXTURES = ("carpet", "grid", "leather", "tile", "wood")


def run_category(images: pd.DataFrame, config: Config, device: str) -> dict[str, float]:
    """Fit both models on one category and measure them on its test set."""
    seed_everything(config.seed)
    train = InspectionDataset(images[images["split"] == "train"], config.data.root, config.image)
    test = InspectionDataset(images[images["split"] == "test"], config.data.root, config.image)
    settings = config.patchcore

    started = time.perf_counter()
    baseline = WholeImageBaseline(settings.backbone, settings.weights).to(device)
    baseline.fit(batch["image"] for batch in batches(train))
    patchcore = PatchCore(settings).to(device)
    patchcore.fit((batch["image"] for batch in batches(train)), config.seed)
    fit_seconds = time.perf_counter() - started

    found = {"baseline": [], "scores": [], "maps": [], "masks": [], "is_defect": []}
    for batch in batches(test):
        scores, maps = patchcore(batch["image"])
        found["baseline"].append(baseline(batch["image"]).cpu().numpy())
        found["scores"].append(scores.cpu().numpy())
        found["maps"].append(maps.cpu().numpy())
        found["masks"].append(batch["mask"].numpy())
        found["is_defect"].append(batch["is_defect"].numpy())
    found = {name: np.concatenate(parts) for name, parts in found.items()}

    return {
        "baseline_image_auroc": image_auroc(found["baseline"], found["is_defect"]),
        "patchcore_image_auroc": image_auroc(found["scores"], found["is_defect"]),
        "patchcore_pixel_auroc": pixel_auroc(found["maps"], found["masks"]),
        "patchcore_aupro": aupro(found["maps"], found["masks"]),
        "train_images": len(train),
        "test_images": len(test),
        "bank_patches": len(patchcore.bank),
        "bank_megabytes": patchcore.bank_megabytes,
        "fit_seconds": fit_seconds,
    }


def write_table(results: dict[str, dict[str, float]], path: Path) -> None:
    """Write the results as a Markdown table, with averages."""
    table = pd.DataFrame(results).T
    objects = [name for name in table.index if name not in TEXTURES]
    rows = [(name, table.loc[name]) for name in table.index]
    rows += [
        ("**Textures**", table.drop(index=objects).mean()),
        ("**Objects**", table.loc[objects].mean()),
        ("**All 15**", table.mean()),
    ]
    metrics = [
        "baseline_image_auroc",
        "patchcore_image_auroc",
        "patchcore_pixel_auroc",
        "patchcore_aupro",
    ]
    lines = [
        "# Benchmark on MVTec AD",
        "",
        "Official split, one run, all values in percent. Written by `make benchmark-accuracy`.",
        "",
        "| Category | Baseline: image AUROC | PatchCore: image AUROC | PatchCore: pixel AUROC "
        "| PatchCore: AUPRO | Memory bank |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in rows:
        values = " | ".join(f"{100 * row[metric]:.2f}" for metric in metrics)
        lines.append(f"| {name} | {values} | {row['bank_megabytes']:.0f} MB |")
    lines += [
        "",
        "For comparison, the PatchCore paper (arXiv 2106.08265, tables S1 to S3, 10% coreset) "
        "reports averages of 99.0 image AUROC, 98.1 pixel AUROC and 93.5 PRO.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    """Run all categories. Each one is saved when done, so an interrupted run can continue."""
    config = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    settings = config.model_dump(mode="json", include={"seed", "image", "patchcore"})
    results = {}
    if RESULTS.exists():
        saved = json.loads(RESULTS.read_text(encoding="utf-8"))
        if saved["settings"] == settings:
            results = saved["categories"]

    manifest = read_manifest(config.data.manifest)
    for category, images in manifest.groupby("category"):
        if category in results:
            continue
        results[category] = run_category(images, config, device)
        report = {"settings": settings, "categories": dict(sorted(results.items()))}
        RESULTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
        shown = {k: round(v, 4) for k, v in results[category].items()}
        print(category, shown, flush=True)
    write_table(dict(sorted(results.items())), TABLE)
    print(f"Wrote {RESULTS} and {TABLE}")


if __name__ == "__main__":
    main()
