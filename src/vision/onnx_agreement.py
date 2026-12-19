"""Check that the exported models give the same answers as the tested PyTorch models.

An export can go wrong quietly: the program runs, but the numbers differ a little. Then the frozen
thresholds and the final test would say nothing about the exported model.

Uses the calibration images of all categories, and compares twice:
* With PyTorch on the CPU. This shows whether the export is right, because both do the same
  arithmetic.
* With PyTorch on the GPU, where the final test ran. The GPU calculates convolutions with fewer
  digits, so PyTorch itself differs a little between GPU and CPU.
"""

import json

import numpy as np
import pandas as pd
import torch

from vision.config import ONNX_FOLDER, PROJECT_ROOT, THRESHOLDS, Config, load_config
from vision.data.datasets import InspectionDataset, batches
from vision.freeze import classifier_path, load_classifier
from vision.localisation import find_defects
from vision.models.patchcore import PatchCore
from vision.onnx_model import OnnxPatchCore, OnnxTypeNamer
from vision.train import bank_path

REPORT = PROJECT_ROOT / "results" / "onnx_agreement.json"
TOLERANCE = 0.01  # largest accepted difference. Thresholds are between about 1.3 and 2.4


def compare(
    ours: tuple[np.ndarray, np.ndarray], theirs: tuple[np.ndarray, np.ndarray], limits: dict
) -> dict[str, float]:
    """Compare scores, maps and decisions of two models on the same images."""
    decisions = [scores > limits["image_threshold"] for scores, _ in (ours, theirs)]
    boxes = [
        [len(find_defects(m, limits["pixel_threshold"], limits["min_area"])[1]) for m in maps]
        for _, maps in (ours, theirs)
    ]
    return {
        "images": len(ours[0]),
        "largest_score_difference": float(np.abs(ours[0] - theirs[0]).max()),
        "largest_map_difference": float(np.abs(ours[1] - theirs[1]).max()),
        "different_decisions": int((decisions[0] != decisions[1]).sum()),
        "different_box_counts": int(np.sum(np.array(boxes[0]) != np.array(boxes[1]))),
    }


def combine(parts: list[dict[str, float]]) -> dict[str, float]:
    """Join the results of several comparisons: the largest differences, and the summed counts."""
    table = pd.DataFrame(parts)
    return {
        name: (table[name].max() if name.startswith("largest") else table[name].sum()).item()
        for name in table
    }


def compare_type_names(rows: pd.DataFrame, category: str, config: Config) -> dict[str, int]:
    """Count how often the exported type classifier suggests another name than the original."""
    model, names = load_classifier(classifier_path(f"{category}_types"), config, "cpu")
    exported = OnnxTypeNamer(ONNX_FOLDER / "types" / f"{category}.onnx")
    different = count = 0
    for batch in batches(InspectionDataset(rows, config.data.root, config.image), size=1):
        with torch.inference_mode():
            name = names[int(model(batch["image"]).argmax())]
        different += name != exported(batch["image"].numpy())
        count += 1
    return {"images": count, "different_names": different}


def main() -> None:
    """Compare all categories. Stop with an error if any difference is too large."""
    config = load_config()
    splits = pd.read_csv(config.data.splits, keep_default_na=False)
    frozen = json.loads(THRESHOLDS.read_text(encoding="utf-8"))["patchcore"]
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    references = {device: PatchCore(config.patchcore).to(device) for device in devices}
    exported = OnnxPatchCore(ONNX_FOLDER, config.patchcore)

    results = {device: {} for device in devices}
    for category, rows in splits[splits["part"] == "calibration"].groupby("category"):
        exported.load(category)
        for reference in references.values():
            reference.load(bank_path(category))
        limits = frozen[category] | {"min_area": config.localisation.min_area}
        parts = {device: [] for device in devices}
        for batch in batches(InspectionDataset(rows, config.data.root, config.image), size=8):
            theirs = exported(batch["image"].numpy())
            for device, reference in references.items():
                scores, maps = reference(batch["image"])
                ours = scores.cpu().numpy(), maps.cpu().numpy()
                parts[device].append(compare(ours, theirs, limits))
        for device in devices:
            results[device][category] = combine(parts[device])
            print(category, device, results[device][category], flush=True)

    report = {"tolerance": TOLERANCE}
    for device in devices:
        total = combine(list(results[device].values()))
        report[f"compared_with_pytorch_on_{device}"] = total | {"categories": results[device]}
        print(device, total)
    calibration = splits[splits["part"] == "calibration"]
    report["type_names"] = {}
    for category in config.supervised.type_naming_categories:
        rows = calibration[calibration["category"] == category]
        report["type_names"][category] = compare_type_names(rows, category, config)
    print(report["type_names"])
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for device in devices:
        total = report[f"compared_with_pytorch_on_{device}"]
        if max(total["largest_score_difference"], total["largest_map_difference"]) > TOLERANCE:
            raise SystemExit(f"The exported models differ too much from PyTorch on {device}")
    if any(result["different_names"] for result in report["type_names"].values()):
        raise SystemExit("The exported type classifier gives other names")


if __name__ == "__main__":
    main()
