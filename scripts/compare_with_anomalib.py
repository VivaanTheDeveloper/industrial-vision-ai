"""Check our PatchCore against anomalib's, on the same prepared images and with the same settings.

anomalib is only a reference and not a dependency of this project. ``make compare-anomalib``
installs it in a temporary environment.

Two comparisons:
* ``same_settings``: same weights and same scoring rule. Differences can only come from bugs or from
  the random projection used to choose the coreset.
* ``anomalib_default``: anomalib's own weights and its weighted image score.
"""

import json
import sys
from collections.abc import Callable

import numpy as np
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel

from vision.config import PROJECT_ROOT, Config, load_config, seed_everything
from vision.data.datasets import InspectionDataset, batches
from vision.data.manifest import read_manifest
from vision.evaluate import aupro, image_auroc, pixel_auroc
from vision.models.patchcore import PatchCore

REPORT = PROJECT_ROOT / "results" / "anomalib_comparison.json"
CATEGORIES = ("cable", "metal_nut", "transistor", "screw", "tile")


def reference(
    backbone: str, neighbours: int, config: Config, train: InspectionDataset
) -> PatchcoreModel:
    """Fit anomalib's PatchCore."""
    seed_everything(config.seed)
    layers = config.patchcore.layers
    model = PatchcoreModel(layers=layers, backbone=backbone, num_neighbors=neighbours).cuda()
    model.train()
    for batch in batches(train):
        # Collected in main memory, because a 4 GB card cannot hold all patches plus the search.
        model(batch["image"].cuda())
        model.embedding_store[-1] = model.embedding_store[-1].cpu()
    patches = torch.vstack(model.embedding_store)
    model.embedding_store = [patches.cuda()]
    del patches
    model.subsample_embedding(config.patchcore.coreset_ratio)
    model.eval()
    return model


def measure(predict: Callable, test: InspectionDataset) -> tuple[dict[str, float], np.ndarray]:
    """Return the metrics and the image scores."""
    scores, maps, masks, is_defect = [], [], [], []
    with torch.inference_mode():
        for batch in batches(test):
            score, anomaly_map = predict(batch["image"].cuda())
            scores.append(score.flatten().cpu().numpy())
            maps.append(anomaly_map.reshape(batch["mask"].shape).cpu().numpy())
            masks.append(batch["mask"].numpy())
            is_defect.append(batch["is_defect"].numpy())
    scores, maps, masks, is_defect = map(np.concatenate, (scores, maps, masks, is_defect))
    metrics = {
        "image_auroc": image_auroc(scores, is_defect),
        "pixel_auroc": pixel_auroc(maps, masks),
        "aupro": aupro(maps, masks),
    }
    return {name: round(value, 4) for name, value in metrics.items()}, scores


def main() -> None:
    """Compare on the categories given on the command line, or on the default ones."""
    config = load_config()
    manifest = read_manifest(config.data.manifest)
    report = {}
    for category in sys.argv[1:] or CATEGORIES:
        images = manifest[manifest["category"] == category]
        train, test = (
            InspectionDataset(images[images["split"] == split], config.data.root, config.image)
            for split in ("train", "test")
        )
        seed_everything(config.seed)
        ours = PatchCore(config.patchcore).cuda()
        ours.fit((batch["image"] for batch in batches(train)), config.seed)
        result, our_scores = measure(ours, test)
        report[category] = {"ours": result}
        del ours
        torch.cuda.empty_cache()

        for name, backbone, neighbours in (
            ("same_settings", "wide_resnet50_2.tv_in1k", 1),
            ("anomalib_default", "wide_resnet50_2", 9),
        ):
            model = reference(backbone, neighbours, config, train)

            def predict(x: torch.Tensor, model: PatchcoreModel = model) -> tuple:
                output = model(x)
                return output.pred_score, output.anomaly_map

            report[category][name], scores = measure(predict, test)
            if name == "same_settings":
                report[category]["score_correlation"] = round(
                    float(np.corrcoef(our_scores, scores)[0, 1]), 4
                )
            del model, predict
            torch.cuda.empty_cache()
        print(category, json.dumps(report[category]), flush=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
