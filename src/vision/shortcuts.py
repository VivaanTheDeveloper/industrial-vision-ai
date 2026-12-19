"""Check whether something trivial gives the answer away.

If a model can tell good from defective by average brightness, a high score later may say more about
how the photos were taken than about defects. So we try to cheat on purpose, using only numbers that
ignore what the part looks like in detail, and see how far that gets.

Two questions per category:
1. ``defect``: can trivial numbers separate good and defective test images?
2. ``session``: can they separate MVTec's training good images from its test good images? Both are
   good parts, so they should not. If they can, the two sets were photographed differently. That is
   a trap for a classifier that gets its good examples from one set and its defects from the other.

This describes the data. It chooses no model, setting or threshold, so it may use all test images.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vision.config import PROJECT_ROOT, load_config
from vision.data.manifest import read_manifest

REPORT = PROJECT_ROOT / "results" / "shortcut_report.json"
BACKGROUND = ["corner_brightness", "corner_contrast"]
FEATURES = ["file_kb", "brightness", "contrast", *BACKGROUND, "centre_x", "centre_y"]
FOLDS = 5
SHUFFLES = 200
_ENDS = (slice(0, 16), slice(-16, None))  # the first and last 16 rows or columns


def trivial_features(path: Path) -> dict[str, float]:
    """Describe an image without looking at any detail of the part."""
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L").resize((256, 256), Image.Resampling.BOX), float)
    # In pictures of objects the corners show only background. In textures they show the material.
    corners = np.stack([gray[y, x] for y in _ENDS for x in _ENDS])
    weight = np.abs(gray - corners.mean())  # large where the part is
    position = np.arange(256)
    return {
        "file_kb": path.stat().st_size / 1024,
        "brightness": gray.mean(),
        "contrast": gray.std(),
        "corner_brightness": corners.mean(),
        "corner_contrast": corners.std(),
        "centre_x": (weight.sum(0) * position).sum() / weight.sum(),
        "centre_y": (weight.sum(1) * position).sum() / weight.sum(),
    }


def cheat_score(x: np.ndarray, y: np.ndarray, seed: int) -> float:
    """Return the AUROC of a simple classifier on images it was not trained on.

    AUROC is the chance that a random defective image gets a higher score than a random good one.
    0.5 is guessing. Squares are added so that both "too dark" and "too bright" can count.
    """
    x = StandardScaler().fit_transform(x)
    x = np.hstack([x, x**2])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced"))
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    return roc_auc_score(y, cross_val_predict(model, x, y, cv=folds, method="decision_function"))


def compare(table: pd.DataFrame, y: np.ndarray, features: list[str], seed: int) -> dict[str, float]:
    """Score the features, and find what pure luck reaches with so few images.

    For the luck part, the labels are shuffled, which destroys any real connection. Only a score
    above nearly all shuffled ones means something.
    """
    x = table[features].to_numpy()
    rng = np.random.default_rng(seed)
    lucky = [cheat_score(x, rng.permutation(y), seed) for _ in range(SHUFFLES)]
    return {
        "auroc": round(float(np.mean([cheat_score(x, y, seed + i) for i in range(5)])), 3),
        "luck_95": round(float(np.quantile(lucky, 0.95)), 3),
    }


def build_report(table: pd.DataFrame, seed: int) -> dict[str, dict[str, object]]:
    """Answer both questions for every category."""
    report = {}
    for category, images in table.groupby("category"):
        test = images[images["split"] == "test"]
        good = images[images["label"] == "good"]
        is_defect = (test["label"] == "defect").to_numpy(int)
        is_test = (good["split"] == "test").to_numpy(int)
        report[category] = {
            "defect": compare(test, is_defect, FEATURES, seed),
            "defect_background_only": compare(test, is_defect, BACKGROUND, seed),
            "session": compare(good, is_test, FEATURES, seed),
            "session_best_feature": max(
                (round(max(a, 1 - a), 3), name)
                for name in FEATURES
                for a in [roc_auc_score(is_test, good[name])]
            )[::-1],
        }
    return report


def main() -> None:
    """Run the check on the dataset named in the settings."""
    config = load_config()
    manifest = read_manifest(config.data.manifest)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = [config.data.root / path for path in manifest["path"]]
        numbers = pd.DataFrame(list(pool.map(trivial_features, paths)))
    report = build_report(pd.concat([manifest, numbers], axis=1), config.seed)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for category, result in report.items():
        scores = "  ".join(
            f"{name} {result[name]['auroc']:.2f} (luck {result[name]['luck_95']:.2f})"
            for name in ("defect", "defect_background_only", "session")
        )
        print(f"{category:11} {scores}  {result['session_best_feature']}")


if __name__ == "__main__":
    main()
