"""Check the dataset against what we expect, and write the findings to results/data_report.json."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from vision.config import PROJECT_ROOT, ImageConfig, load_config
from vision.data.manifest import read_manifest

REPORT = PROJECT_ROOT / "results" / "data_report.json"

# From section 4.1 of the PatchCore paper (arXiv 2106.08265) and MVTec's dataset page.
EXPECTED = {"categories": 15, "images": 5354, "test_images": 1725}


def totals(manifest: pd.DataFrame) -> dict[str, int]:
    """Count what the published numbers describe."""
    return {
        "categories": int(manifest["category"].nunique()),
        "images": len(manifest),
        "test_images": int((manifest["split"] == "test").sum()),
    }


def label_problems(manifest: pd.DataFrame) -> list[str]:
    """Find images that break the dataset's rules on labels and masks."""
    has_mask = manifest["mask_path"] != ""
    is_defect = manifest["label"] == "defect"
    rules = {
        "defective image in the training set": is_defect & (manifest["split"] == "train"),
        "defective image without a mask": is_defect & ~has_mask,
        "good image with a mask": ~is_defect & has_mask,
    }
    return [
        f"{rule}: {path}" for rule, broken in rules.items() for path in manifest[broken]["path"]
    ]


def duplicate_groups(manifest: pd.DataFrame) -> list[list[str]]:
    """Group images whose files are byte-for-byte the same."""
    groups = manifest.groupby("sha256")["path"].agg(list)
    return sorted(group for group in groups if len(group) > 1)


def share_lost_to_crop(mask: np.ndarray, image: ImageConfig) -> float:
    """Return the share of defect pixels that resizing and centre cropping cut away.

    The crop removes the same fraction from each side whatever the image size, so it can be
    measured on the full-size mask.
    """
    edge = (image.resize - image.crop) / 2 / image.resize
    top, left = (round(side * edge) for side in mask.shape)
    kept = mask[top : mask.shape[0] - top, left : mask.shape[1] - left]
    return 1 - np.count_nonzero(kept) / np.count_nonzero(mask)


def check_masks(
    manifest: pd.DataFrame, root: Path, image: ImageConfig
) -> tuple[pd.DataFrame, list[str]]:
    """Measure every mask. Return one row per usable mask, and a list of problems."""
    rows, problems = [], []
    for item in manifest[manifest["mask_path"] != ""].itertuples():
        mask = cv2.imread(str(root / item.mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            problems.append(f"unreadable mask: {item.mask_path}")
            continue
        if mask.shape != (item.height, item.width):
            problems.append(f"mask {mask.shape} does not fit its image: {item.mask_path}")
            continue
        if not mask.any():
            problems.append(f"empty mask: {item.mask_path}")
            continue
        if not np.isin(mask, (0, 255)).all():
            problems.append(f"mask has values other than 0 and 255: {item.mask_path}")
        rows.append(
            {
                "path": item.path,
                "category": item.category,
                "defect_type": item.defect_type,
                "defect_share": np.count_nonzero(mask) / mask.size,
                "lost_to_crop": share_lost_to_crop(mask, image),
            }
        )
    return pd.DataFrame(rows), problems


def build_report(manifest: pd.DataFrame, root: Path, image: ImageConfig) -> dict[str, object]:
    """Run all checks and collect the findings."""
    masks, mask_problems = check_masks(manifest, root, image)
    found = totals(manifest)

    categories = {}
    for name, images in manifest.groupby("category"):
        test = images[images["split"] == "test"]
        defects = {}
        for defect_type, group in masks[masks["category"] == name].groupby("defect_type"):
            lost = group["lost_to_crop"]
            defects[defect_type] = {
                "images": len(group),
                "median_defect_share": round(float(group["defect_share"].median()), 5),
                "mean_lost_to_crop": round(float(lost.mean()), 4),
                "images_over_half_lost": int((lost > 0.5).sum()),
                "images_fully_lost": int((lost == 1).sum()),
            }
        categories[name] = {
            "train_good": int((images["split"] == "train").sum()),
            "test_good": int((test["label"] == "good").sum()),
            "test_defect": int((test["label"] == "defect").sum()),
            "sizes": sorted({f"{w}x{h}" for w, h in zip(images.width, images.height, strict=True)}),
            "channels": sorted({int(c) for c in images["channels"]}),
            "defect_types": defects,
        }
    return {
        "expected": EXPECTED,
        "found": found,
        "matches_expected": found == EXPECTED,
        "problems": label_problems(manifest) + mask_problems,
        "duplicate_files": duplicate_groups(manifest),
        "crop": {"resize": image.resize, "crop": image.crop},
        "categories": categories,
    }


def main() -> None:
    """Check the dataset named in the settings and write the report."""
    config = load_config()
    report = build_report(read_manifest(config.data.manifest), config.data.root, config.image)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Found {report['found']}, as expected: {report['matches_expected']}")
    print(f"Problems: {len(report['problems'])}, duplicates: {len(report['duplicate_files'])}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
