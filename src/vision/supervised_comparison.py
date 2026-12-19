"""Compare PatchCore with models that learn from labelled defects.

MVTec has no defects in its training set, so the supervised models learn from part of its test set.
These results are therefore not comparable with published ones. They use the calibration images
only. The held-out images stay untouched until the final test.

Two questions:
1. ``seen``: how good is each model when every defect type is in the training images? The
   calibration images are cut into five folds. Each fold is judged by a model that learned from the
   other four.
2. ``unseen``: what if a defect type is new? All images of one type are kept out of training, and
   the model is judged on them. ``combined`` images are kept out too, because they can contain any
   type.

All models get the same rule: reject at most 5% of the ``validation`` good parts, which no model
learned from. False rejects are then counted on good calibration parts the model has not seen.
"""

import json
from functools import cached_property

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import nn

from vision.calibration import score_threshold
from vision.config import PROJECT_ROOT, Config, ImageConfig, load_config, seed_everything
from vision.data.datasets import InspectionDataset, batches
from vision.data.splits import part_groups
from vision.data.transforms import read_image, resize_and_crop
from vision.evaluate import image_auroc
from vision.models.baseline_knn import WholeImageBaseline
from vision.models.patchcore import PatchCore
from vision.models.supervised import fit_classifier, predict
from vision.shortcuts import FEATURES, trivial_features
from vision.train import bank_path

REPORT = PROJECT_ROOT / "results" / "supervised_comparison.json"
TABLE = PROJECT_ROOT / "results" / "comparison.md"
SCORES = PROJECT_ROOT / "results" / "local" / "supervised_scores.csv"
FOLDS = 5
UNSEEN_RUNS = 3  # each with another random seed and other good parts kept out
MIXED = "combined"  # this type mixes other types in one image
NAMES = {
    "trivial": "Brightness and other trivial numbers",
    "baseline": "A0: nearest good image",
    "patchcore": "A1: PatchCore",
    "logistic": "S0: logistic regression",
    "finetuned": "S1: fine-tuned ResNet-18",
}


def assign_folds(rows: pd.DataFrame, groups: np.ndarray, seed: int) -> np.ndarray:
    """Give every calibration image a fold from 0 to 4, and every other image -1.

    Defect types are spread evenly. Photos of the same part stay in one fold.
    """
    folds = np.full(len(rows), -1)
    chosen = np.flatnonzero(rows["part"] == "calibration")
    splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
    types = rows["defect_type"].to_numpy(str)[chosen]
    for fold, (_, test) in enumerate(splitter.split(chosen, types, groups[chosen])):
        folds[chosen[test]] = fold
    return folds


def choose_images(
    rows: pd.DataFrame, folds: np.ndarray, groups: np.ndarray, fold: int, left_out: str | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return which images a run trains on, and which it is judged on (both True/False)."""
    types = rows["defect_type"].to_numpy(str)
    test = folds == fold
    banned = test
    if left_out is not None:
        # Judge on every image of the new type, and on one fold of good parts for false rejects.
        test = ((types == left_out) & (folds >= 0)) | ((types == "good") & test)
        banned = test | np.isin(types, [left_out, MIXED])
    train = rows["part"].isin(["fit", "calibration"]).to_numpy() & ~banned
    # Another photo of a test part would be a leak.
    return train & ~np.isin(groups, groups[test]), test


def load_pixels(rows: pd.DataFrame, config: Config) -> torch.Tensor:
    """Load resized images as uint8. The margin around the crop is kept for the augmentation."""
    size = ImageConfig(resize=config.image.resize, crop=config.image.resize)
    pixels = [
        np.asarray(
            resize_and_crop(read_image(config.data.root / path), size, Image.Resampling.BILINEAR)
        )
        for path in rows["path"]
    ]
    return torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2)


def logistic(squares: bool = False) -> Pipeline:
    """Return a logistic regression. Squares let "too dark" and "too bright" both count."""
    steps = [StandardScaler()]
    if squares:
        steps += [PolynomialFeatures(2, include_bias=False), StandardScaler()]
    return make_pipeline(*steps, LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))


class CategoryExperiment:
    """All models and images of one category."""

    def __init__(
        self,
        rows: pd.DataFrame,
        pairs: pd.DataFrame,
        config: Config,
        device: str,
        final_test: bool = False,
    ) -> None:
        """Prepare everything that does not change between runs."""
        if rows["part"].eq("held_out").any() and not final_test:
            raise ValueError("held-out images must not be used here")
        self.rows = rows.reset_index(drop=True)
        self.config = config
        self.device = device
        self.category = self.rows["category"].iloc[0]
        self.is_defect = (self.rows["label"] == "defect").to_numpy()
        self.is_validation = (self.rows["part"] == "validation").to_numpy()
        self.groups = part_groups(self.rows["path"], pairs)
        self.pixels = load_pixels(self.rows, config)
        paths = [config.data.root / path for path in self.rows["path"]]
        self.trivial = pd.DataFrame([trivial_features(path) for path in paths])[FEATURES].to_numpy()
        self.embeddings, self.fixed_scores = self._score_anomaly_models()

    @cached_property
    def folds(self) -> np.ndarray:
        """Return the cross-validation fold of every image. The final test does not need them."""
        return assign_folds(self.rows, self.groups, self.config.seed)

    def _score_anomaly_models(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Run the models that never see a label. Their scores are the same in every run."""
        settings = self.config.patchcore
        patchcore = PatchCore(settings).to(self.device)
        patchcore.load(bank_path(self.category))
        baseline = WholeImageBaseline(settings.backbone, settings.weights).to(self.device)
        embeddings, scores = [], []
        for batch in batches(
            InspectionDataset(self.rows, self.config.data.root, self.config.image)
        ):
            scores.append(patchcore(batch["image"])[0].cpu())
            with torch.inference_mode():
                embeddings.append(baseline.embed(batch["image"]).cpu())
        embeddings = torch.cat(embeddings)
        good = embeddings[torch.tensor((self.rows["part"] == "fit").to_numpy())]
        nearest = torch.cdist(embeddings, good).amin(dim=1)
        return embeddings.numpy(), {
            "baseline": nearest.numpy(),
            "patchcore": torch.cat(scores).numpy(),
        }

    def train_network(self, train: np.ndarray, labels: np.ndarray, seed: int) -> nn.Module:
        """Fine-tune on the chosen images."""
        settings, crop = self.config.supervised, self.config.image.crop
        turns = self.category in settings.quarter_turn_categories
        pixels = self.pixels[torch.tensor(train)]
        return fit_classifier(pixels, labels[train], settings, crop, turns, seed, self.device)

    def predict(self, network: nn.Module) -> np.ndarray:
        """Return a network's raw outputs for all images."""
        return predict(network.to(self.device), self.pixels, self.config.image.crop)

    def run(self, fold: int, left_out: str | None) -> pd.DataFrame:
        """Train the supervised models once, and judge all models on the same images."""
        train, test = choose_images(self.rows, self.folds, self.groups, fold, left_out)
        y = self.is_defect.astype(int)
        linear = logistic().fit(self.embeddings[train], y[train])
        simple = logistic(squares=True).fit(self.trivial[train], y[train])
        outputs = self.predict(self.train_network(train, y, self.config.seed + fold))
        scores = self.fixed_scores | {
            "trivial": simple.decision_function(self.trivial),
            "logistic": linear.decision_function(self.embeddings),
            "finetuned": outputs[:, 1] - outputs[:, 0],
        }
        rate = self.config.calibration.max_false_reject_rate
        parts = []
        for model, values in scores.items():
            threshold = score_threshold(values[self.is_validation], rate)
            part = self.rows.loc[test, ["category", "path", "defect_type"]]
            parts.append(
                part.assign(
                    model=model,
                    fold=fold,
                    left_out=left_out or "",
                    score=values[test],
                    rejected=values[test] > threshold,
                )
            )
        return pd.concat(parts)

    def name_types(self) -> dict[str, object]:
        """S2: let a classifier name the defect type, with the same five folds."""
        defects = self.is_defect & (self.folds >= 0)
        names, kind = np.unique(
            self.rows["defect_type"].to_numpy(str)[defects], return_inverse=True
        )
        labels = np.zeros(len(self.rows), int)
        labels[defects] = kind
        guesses = {"logistic": np.full(len(labels), -1), "finetuned": np.full(len(labels), -1)}
        for fold in range(FOLDS):
            test = defects & (self.folds == fold)
            train = defects & (self.folds != fold)
            linear = logistic().fit(self.embeddings[train], labels[train])
            guesses["logistic"][test] = linear.predict(self.embeddings[test])
            outputs = self.predict(self.train_network(train, labels, self.config.seed + fold))
            guesses["finetuned"][test] = outputs[test].argmax(axis=1)
        result = {"images": int(defects.sum()), "types": names.tolist()}
        for model, guess in guesses.items():
            table = pd.crosstab(names[labels[defects]], names[guess[defects]])
            table = table.reindex(index=names, columns=names, fill_value=0)
            result[model] = {
                "correct": int((guess == labels)[defects].sum()),
                "confusion_rows_are_true": table.to_numpy().tolist(),
            }
        return result


def summarise(scores: pd.DataFrame) -> dict[str, object]:
    """Count catches and false rejects per model."""

    def share_rejected(rows: pd.DataFrame, kind: str) -> float:
        return round(float(rows.loc[rows["defect_type"] == kind, "rejected"].mean()), 4)

    def mean_auroc(runs: pd.DataFrame) -> float:
        # Scores of different runs are on different scales, so each run is measured by itself.
        values = [
            image_auroc(run["score"].to_numpy(), (run["defect_type"] != "good").to_numpy())
            for _, run in runs.groupby("fold")
        ]
        return round(float(np.mean(values)), 4)

    result = {"seen": {}, "unseen": {}}
    seen, unseen = scores[scores["left_out"] == ""], scores[scores["left_out"] != ""]
    for model, rows in seen.groupby("model"):
        good = rows["defect_type"] == "good"
        result["seen"][model] = {
            "image_auroc": round(image_auroc(rows["score"].to_numpy(), ~good.to_numpy()), 4),
            "defects": int((~good).sum()),
            "defects_caught": int(rows.loc[~good, "rejected"].sum()),
            "good_parts": int(good.sum()),
            "good_parts_rejected": int(rows.loc[good, "rejected"].sum()),
        }
    for kind, rows in unseen.groupby("left_out"):
        entry = {"images": int(rows.loc[rows["defect_type"] == kind, "path"].nunique())}
        for model in NAMES:
            # The same images, judged by models that did and did not know this type.
            known, new = seen[seen["model"] == model], rows[rows["model"] == model]
            entry[model] = {
                "caught_when_seen": share_rejected(known, kind),
                "caught_when_unseen": share_rejected(new, kind),
                "good_parts_rejected": share_rejected(new, "good"),
                "auroc_when_unseen": mean_auroc(new),
            }
        result["unseen"][kind] = entry
    return result


def average_unseen(results: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Average over the types that are really unseen. Every type counts the same."""
    kinds = [row for r in results.values() for kind, row in r["unseen"].items() if kind != MIXED]
    return {
        model: {
            key: round(float(np.mean([row[model][key] for row in kinds])), 4)
            for key in kinds[0][model]
        }
        for model in NAMES
    }


def write_table(results: dict[str, dict], names: dict[str, dict]) -> None:
    """Write the results as Markdown tables."""

    def unseen_cells(row: dict[str, dict[str, float]]) -> str:
        cells = [f"{row['patchcore']['caught_when_unseen']:.0%}"]
        for model in ("logistic", "finetuned"):
            new, known = row[model]["caught_when_unseen"], row[model]["caught_when_seen"]
            cells.append(f"{new:.0%} ({known:.0%})")
        return " | ".join(cells)

    lines = [
        "# PatchCore and supervised models",
        "",
        "Written by `make compare-supervised`. Not comparable with published results, because the "
        "supervised models learn from part of MVTec's test set. Calibration images only, so these "
        "are not the final numbers.",
        "",
        "## All defect types known",
        "",
        "Five folds. Every image is judged by a model that did not learn from it.",
        "",
        "| Category | Model | Image AUROC | Defects caught | Good parts rejected |",
        "|---|---|---|---|---|",
    ]
    for category, result in results.items():
        for model, title in NAMES.items():
            row = result["seen"][model]
            lines.append(
                f"| {category} | {title} | {100 * row['image_auroc']:.2f} "
                f"| {row['defects_caught']} of {row['defects']} "
                f"| {row['good_parts_rejected']} of {row['good_parts']} |"
            )
    lines += [
        "",
        "## Defect type never seen in training",
        "",
        f"Share of the images caught, average of {UNSEEN_RUNS} runs. In brackets: the same images "
        "when their type is known. PatchCore never learns from defects, so it has one value.",
        "",
        "| Category | Left out | Images | PatchCore | S0 | S1 |",
        "|---|---|---|---|---|---|",
    ]
    for category, result in results.items():
        for kind, row in result["unseen"].items():
            name = f"{kind} \\*" if kind == MIXED else kind
            lines.append(f"| {category} | {name} | {row['images']} | {unseen_cells(row)} |")
    average = average_unseen(results)
    ranking = ", ".join(
        f"{title} {100 * average[model]['auroc_when_unseen']:.2f}"
        for model, title in (("patchcore", "PatchCore"), ("logistic", "S0"), ("finetuned", "S1"))
    )
    lines += [
        f"| **Average** | without {MIXED} | | {unseen_cells(average)} |",
        "",
        f"Without a threshold, unseen types against good parts, average image AUROC: {ranking}.",
        "",
        f"\\* `{MIXED}` mixes types that are in training, so it is not really unseen.",
        "",
        "## Naming the defect type (S2)",
        "",
    ]
    for category, result in names.items():
        for model, title in (("logistic", "on frozen features"), ("finetuned", "fine-tuned")):
            right = f"{result[model]['correct']} of {result['images']}"
            lines.append(f"- {category}, {title}: {right} right")
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    """Run the comparison for the focus categories."""
    config = load_config()
    seed_everything(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = pd.read_csv(config.data.splits, keep_default_na=False)
    pairs = pd.read_csv(config.data.same_part_pairs)
    everything, names = [], {}
    for category in config.data.focus_categories:
        rows = splits[(splits["category"] == category) & (splits["part"] != "held_out")]
        experiment = CategoryExperiment(rows, pairs, config, device)
        kinds = sorted(set(rows["defect_type"]) - {"good"})
        runs = [(fold, None) for fold in range(FOLDS)]
        runs += [(fold, kind) for kind in kinds for fold in range(UNSEEN_RUNS)]
        for fold, left_out in runs:
            everything.append(experiment.run(fold, left_out))
            print(category, "fold", fold, "left out:", left_out, flush=True)
        if category in config.supervised.type_naming_categories:
            names[category] = experiment.name_types()

    scores = pd.concat(everything)
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(SCORES, index=False, lineterminator="\n")
    results = {name: summarise(part) for name, part in scores.groupby("category")}
    included = {"seed", "image", "patchcore", "supervised", "calibration"}
    report = {
        "settings": config.model_dump(mode="json", include=included),
        "categories": results,
        "average_unseen": average_unseen(results),
        "type_names": names,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_table(results, names)
    print(f"Wrote {REPORT} and {TABLE}")


if __name__ == "__main__":
    main()
