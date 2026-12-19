"""Choose every threshold and train the final models, before the held-out images are opened.

The result, ``results/thresholds.json``, is committed before the final test. Git then shows that
nothing was adjusted afterwards. The file also holds a hash of every model, and the final test
refuses to run with other ones.

Where the thresholds come from:
* PatchCore and the whole-image baseline use the good ``calibration`` parts. They learned from none
  of them. MVTec's training photos would be a worse choice: they were partly taken under other
  conditions, and thresholds from them rejected far more good parts than intended.
* Supervised models learn from most of those parts. They use the good parts of their validation
  set, which are mostly MVTec training photos. Their thresholds are therefore less reliable.
"""

import json
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline
from torch import nn
from torchvision.models import get_model

from vision.calibration import pixel_threshold, score_threshold
from vision.config import PROJECT_ROOT, Config, load_config, seed_everything
from vision.data.datasets import InspectionDataset, batches
from vision.models.patchcore import PatchCore
from vision.supervised_comparison import CategoryExperiment, logistic
from vision.train import bank_path

THRESHOLDS = PROJECT_ROOT / "results" / "thresholds.json"
LEARNS_FROM_DEFECTS = ("trivial", "logistic", "finetuned")
# A threshold is the score of a real good part. Computing that score again can give a result that
# is 0.00001 higher, and the part would be rejected. This margin prevents it.
MARGIN = 0.001


def classifier_path(name: str) -> Path:
    """Return where a fine-tuned classifier is saved. Git ignores this folder."""
    return PROJECT_ROOT / "models" / "supervised" / f"{name}.pt"


def linear_path(category: str) -> Path:
    """Return where the two logistic regressions of a category are saved."""
    return classifier_path(category).with_name(f"{category}_linear.joblib")


def file_hash(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return sha256(path.read_bytes()).hexdigest()


def patchcore_outputs(model: PatchCore, rows: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Return the rows with the columns ``score``, ``map`` and ``truth``."""
    scores, maps, truths = [], [], []
    for batch in batches(InspectionDataset(rows, config.data.root, config.image)):
        batch_scores, batch_maps = model(batch["image"])
        scores += batch_scores.tolist()
        maps += list(batch_maps.cpu().numpy())
        truths += list(batch["mask"].numpy())
    return rows.assign(score=scores, map=maps, truth=truths)


def patchcore_thresholds(outputs: pd.DataFrame, config: Config) -> dict[str, float]:
    """Choose the threshold for rejecting a part, and the one for marking pixels."""
    good = outputs[(outputs["part"] == "calibration") & (outputs["label"] == "good")]
    rate = config.calibration.max_false_reject_rate
    marked = pixel_threshold(good["map"], config.localisation.min_area, rate)
    return {
        "image_threshold": score_threshold(good["score"], rate) + MARGIN,
        "pixel_threshold": marked + MARGIN,
        "good_parts": len(good),
    }


def load_classifier(path: Path, config: Config, device: str) -> tuple[nn.Module, list[str]]:
    """Load a saved classifier and the names of its classes."""
    saved = torch.load(path, weights_only=True)
    model = get_model(config.supervised.backbone, weights=None, num_classes=len(saved["classes"]))
    model.load_state_dict(saved["weights"])
    return model.to(device).eval(), saved["classes"]


def save_classifier(model: nn.Module, classes: list[str], path: Path) -> None:
    """Save the weights and the class names."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": model.cpu().state_dict(), "classes": classes}, path)


def fit_linear(experiment: CategoryExperiment, train: np.ndarray) -> dict[str, Pipeline]:
    """Fit the two logistic regressions: on network features, and on trivial numbers."""
    y = experiment.is_defect[train].astype(int)
    return {
        "logistic": logistic().fit(experiment.embeddings[train], y),
        "trivial": logistic(squares=True).fit(experiment.trivial[train], y),
    }


def comparison_scores(
    experiment: CategoryExperiment, linear: dict[str, Pipeline], network: nn.Module
) -> dict[str, np.ndarray]:
    """Score all images with all compared models."""
    outputs = experiment.predict(network)
    return experiment.fixed_scores | {
        "trivial": linear["trivial"].decision_function(experiment.trivial),
        "logistic": linear["logistic"].decision_function(experiment.embeddings),
        "finetuned": outputs[:, 1] - outputs[:, 0],
    }


def comparison_thresholds(
    experiment: CategoryExperiment, scores: dict[str, np.ndarray]
) -> dict[str, float]:
    """Choose the threshold of every compared model, from good parts it did not learn from."""
    rows, good = experiment.rows, ~experiment.is_defect
    usable = {
        True: good & (rows["supervised"] == "validation").to_numpy(),
        False: good & (rows["part"] == "calibration").to_numpy(),
    }
    rate = experiment.config.calibration.max_false_reject_rate
    return {
        model: score_threshold(values[usable[model in LEARNS_FROM_DEFECTS]], rate) + MARGIN
        for model, values in scores.items()
    }


def main() -> None:
    """Calibrate all categories, train the final classifiers and write the thresholds."""
    config = load_config()
    seed_everything(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = pd.read_csv(config.data.splits, keep_default_na=False)
    splits = splits[splits["part"] != "held_out"]
    pairs = pd.read_csv(config.data.same_part_pairs)
    report = {
        "settings": config.model_dump(mode="json", exclude={"data"}),
        "splits_sha256": file_hash(config.data.splits),
        "patchcore": {},
        "supervised": {},
    }

    model = PatchCore(config.patchcore).to(device)
    for category, rows in splits.groupby("category"):
        model.load(bank_path(category))
        good = rows[(rows["part"] == "calibration") & (rows["label"] == "good")]
        result = patchcore_thresholds(patchcore_outputs(model, good, config), config)
        report["patchcore"][category] = result | {"model_sha256": file_hash(bank_path(category))}
        print(category, result, flush=True)

    for category in config.data.focus_categories:
        rows = splits[splits["category"] == category]
        experiment = CategoryExperiment(rows, pairs, config, device)
        train = (experiment.rows["supervised"] == "train").to_numpy()
        network = experiment.train_network(train, experiment.is_defect.astype(int), config.seed)
        linear = fit_linear(experiment, train)
        scores = comparison_scores(experiment, linear, network)
        save_classifier(network, ["good", "defect"], classifier_path(category))
        joblib.dump(linear, linear_path(category))
        result = {"thresholds": comparison_thresholds(experiment, scores)}
        result["model_sha256"] = file_hash(classifier_path(category))
        result["linear_sha256"] = file_hash(linear_path(category))
        if category in config.supervised.type_naming_categories:
            # Naming types is not compared with a threshold, so it can use all known defects.
            path = classifier_path(f"{category}_types")
            types = experiment.rows["defect_type"].to_numpy(str)
            names = np.unique(types[experiment.is_defect])
            labels = np.searchsorted(names, types).clip(max=len(names) - 1)
            network = experiment.train_network(experiment.is_defect, labels, config.seed)
            save_classifier(network, names.tolist(), path)
            result["types_model_sha256"] = file_hash(path)
        report["supervised"][category] = result
        print(category, result, flush=True)

    THRESHOLDS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {THRESHOLDS}. Commit it before running the final test.")


if __name__ == "__main__":
    main()
