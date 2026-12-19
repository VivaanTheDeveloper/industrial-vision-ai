"""Measure how well the boxes find real defects, and draw examples.

Uses the calibration and validation images only. The held-out images stay untouched until the final
test. The threshold is chosen on the good calibration images, so their share with a false box is
low by design. The validation images give a second opinion. Defects play no part in the choice.
"""

import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from vision.calibration import pixel_threshold
from vision.config import PROJECT_ROOT, Config, load_config
from vision.data.datasets import InspectionDataset, batches
from vision.data.transforms import read_image, resize_and_crop
from vision.localisation import draw_boxes, draw_heatmap, find_defects
from vision.models.patchcore import PatchCore
from vision.train import bank_path

REPORT = PROJECT_ROOT / "results" / "localisation.json"
TABLE = PROJECT_ROOT / "results" / "localisation.md"
FIGURES = PROJECT_ROOT / "results" / "local" / "localisation"  # dataset images: ignored by git


def compare_with_truth(
    anomaly_map: np.ndarray, truth: np.ndarray, threshold: float, area: int
) -> dict[str, float]:
    """Compare the marked areas of one image with the true defect mask.

    A defect counts as found if a marked area touches it. A box is right if its marked area touches
    a defect. Overlap (intersection over union) is stricter: it also punishes marking too much.
    """
    mask, boxes = find_defects(anomaly_map, threshold, area)
    regions, region_labels = cv2.connectedComponents(truth.astype(np.uint8), connectivity=8)
    marked, marked_labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    both = mask & truth
    return {
        "defects": regions - 1,
        "defects_found": len(np.unique(region_labels[both])),
        "boxes": len(boxes),
        "boxes_right": len(np.unique(marked_labels[both])),
        "image_found": bool(both.any()),
        "overlap": float(both.sum() / max(1, (mask | truth).sum())),
    }


def measure_category(
    images: pd.DataFrame, model: PatchCore, config: Config
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Choose the pixel threshold of one category and measure its boxes.

    Returns:
        The results, and the calibration anomaly maps by image path.
    """
    rows = images[images["part"].isin(["validation", "calibration"])]
    maps, truths = {}, {}
    for batch in batches(InspectionDataset(rows, config.data.root, config.image)):
        _, batch_maps = model(batch["image"])
        maps |= zip(batch["path"], batch_maps.cpu().numpy(), strict=True)
        truths |= zip(batch["path"], batch["mask"].numpy(), strict=True)

    area = config.localisation.min_area
    calibration = rows[rows["part"] == "calibration"]
    good = calibration.loc[calibration["label"] == "good", "path"]
    validation = rows.loc[rows["part"] == "validation", "path"]
    threshold = pixel_threshold(
        [maps[path] for path in good], area, config.calibration.max_false_reject_rate
    )

    def with_box(paths: pd.Series) -> int:
        return sum(bool(find_defects(maps[path], threshold, area)[1]) for path in paths)

    defective = calibration[calibration["label"] == "defect"]
    # A defect can lie outside the central crop. The model never sees it, so nothing can mark it.
    visible = defective[[truths[path].any() for path in defective["path"]]]
    found = pd.DataFrame(
        [compare_with_truth(maps[path], truths[path], threshold, area) for path in visible["path"]]
    )
    by_type = found.groupby(visible["defect_type"].to_numpy())["image_found"].agg(["sum", "size"])
    result = {
        "threshold": threshold,
        "good_images": len(good),
        "good_with_box": with_box(good),
        "validation_images": len(validation),
        "validation_with_box": with_box(validation),
        "defective_images": len(visible),
        "defective_images_outside_crop": len(defective) - len(visible),
        "defective_images_found": int(found["image_found"].sum()),
        "defects": int(found["defects"].sum()),
        "defects_found": int(found["defects_found"].sum()),
        "boxes": int(found["boxes"].sum()),
        "boxes_right": int(found["boxes_right"].sum()),
        "mean_overlap": float(found["overlap"].mean()),
        "images_found_by_type": {
            name: f"{int(row['sum'])} of {int(row['size'])}" for name, row in by_type.iterrows()
        },
    }
    return result, {path: maps[path] for path in calibration["path"]}


def draw_examples(
    examples: list[tuple[str, Image.Image, np.ndarray, np.ndarray]],
    threshold: float,
    config: Config,
) -> plt.Figure:
    """Draw one row per example: photo, true defect, heatmap, and our boxes.

    Args:
        examples: Title, photo cut to the area the model sees, true mask and anomaly map.
        threshold: The pixel threshold.
        config: For the smallest area that gets a box.
    """
    figure, axes = plt.subplots(
        len(examples), 4, figsize=(9, 2.4 * len(examples)), squeeze=False, layout="constrained"
    )
    for row, (title, image, truth, anomaly_map) in zip(axes, examples, strict=True):
        photo = np.asarray(image)
        mask, boxes = find_defects(anomaly_map, threshold, config.localisation.min_area)
        marked = photo.copy()
        marked[mask] = marked[mask] // 2 + np.array([127, 0, 0], np.uint8)
        pictures = [
            photo,
            truth,
            draw_heatmap(photo, anomaly_map, threshold),
            draw_boxes(marked, boxes),
        ]
        for axis, picture in zip(row, pictures, strict=True):
            axis.imshow(picture, cmap="gray", vmin=0, vmax=1 if picture is truth else 255)
            axis.set(xticks=[], yticks=[])
        row[0].set_ylabel(title)
    for axis, title in zip(axes[0], ("Photo", "True defect", "Heatmap", "Found"), strict=True):
        axis.set_title(title)
    return figure


def dataset_examples(images: pd.DataFrame, maps: dict[str, np.ndarray], config: Config) -> list:
    """Take the first calibration image of each type. Not picked by how good the result looks."""
    first = images[images["part"] == "calibration"].sort_values("path").groupby("defect_type")
    rows = InspectionDataset(first.head(1), config.data.root, config.image)
    return [
        (
            item["path"].split("/")[-2],
            resize_and_crop(
                read_image(config.data.root / item["path"]),
                config.image,
                Image.Resampling.BILINEAR,
            ),
            item["mask"].numpy(),
            maps[item["path"]],
        )
        for item in (rows[i] for i in range(len(rows)))
    ]


def write_table(results: dict[str, dict], config: Config) -> None:
    """Write the results as a Markdown table, with counts."""
    total = pd.DataFrame(results).T.drop(columns=["threshold", "images_found_by_type"])
    overlap = total.pop("mean_overlap")
    rows = [(name, total.loc[name], overlap[name]) for name in total.index]
    rows.append(("**All 15**", total.sum(), overlap.mean()))
    limit = config.calibration.max_false_reject_rate
    lines = [
        "# Boxes on the calibration images",
        "",
        f"Written by `make localise`. These are not final numbers. The threshold allows a box on "
        f"at most {limit:.0%} of the good calibration images. The held-out images were not used.",
        "",
        "| Category | Defective images with a box on the defect | Defects found | Boxes on a defect"
        " | Mean overlap | Good images with a box: calibration | Same: validation |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, row, mean in rows:
        lines.append(
            f"| {name} | {row['defective_images_found']} of {row['defective_images']} "
            f"| {row['defects_found']} of {row['defects']} | {row['boxes_right']} of {row['boxes']}"
            f" | {mean:.2f} | {row['good_with_box']} of {row['good_images']} "
            f"| {row['validation_with_box']} of {row['validation_images']} |"
        )
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    """Measure all categories, and draw examples of each."""
    config = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = pd.read_csv(config.data.splits, keep_default_na=False)
    model = PatchCore(config.patchcore).to(device)
    FIGURES.mkdir(parents=True, exist_ok=True)
    results = {}
    for category, images in splits.groupby("category"):
        model.load(bank_path(category))
        results[category], maps = measure_category(images, model, config)
        examples = dataset_examples(images, maps, config)
        figure = draw_examples(examples, results[category]["threshold"], config)
        figure.savefig(FIGURES / f"{category}.png", dpi=110)
        plt.close(figure)
        print(category, results[category], flush=True)
    settings = config.model_dump(mode="json", include={"seed", "image", "patchcore"})
    settings |= config.model_dump(mode="json", include={"localisation", "calibration", "splits"})
    report = {"settings": settings, "categories": results}
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_table(results, config)
    print(f"Wrote {REPORT}, {TABLE} and {FIGURES}")


if __name__ == "__main__":
    main()
