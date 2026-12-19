"""Decide once which image is used for what, and prove that nothing leaks.

| Part        | Comes from         | Used for                                            |
|-------------|--------------------|-----------------------------------------------------|
| fit         | training good, 85% | memory bank of the deployed model                   |
| validation  | training good, 15% | calibration: good parts the model has not seen      |
| calibration | test, 50%          | choosing the threshold; training the classifier     |
| held_out    | test, 50%          | final numbers, once                                 |

Why the threshold needs its own data: a threshold picked on the images it is judged on fits their
accidents. The result looks better than what the next part on the line will get.

The standard benchmark ignores these parts. It uses MVTec's own train and test sets, like papers do.
"""

import json
from hashlib import sha256
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from vision.config import PROJECT_ROOT, Config, load_config
from vision.data.manifest import read_manifest

REPORT = PROJECT_ROOT / "results" / "split_report.json"


def part_groups(paths: pd.Series, pairs: pd.DataFrame) -> np.ndarray:
    """Number the images so that photos of the same part share a number.

    Links add up: if A matches B and B matches C, all three belong together.
    """
    position = {path: i for i, path in enumerate(paths)}
    linked = pairs[pairs["path_a"].isin(position) & pairs["path_b"].isin(position)]
    first = linked["path_a"].map(position).to_numpy(int)
    second = linked["path_b"].map(position).to_numpy(int)
    links = coo_array((np.ones(len(first)), (first, second)), shape=(len(paths), len(paths)))
    return connected_components(links, directed=False)[1]


def pick_share(
    types: np.ndarray, groups: np.ndarray, fraction: float, rng: np.random.Generator
) -> np.ndarray:
    """Pick a random share of the images of every defect type, without breaking up groups.

    Returns:
        True for picked images. Each type gives ``fraction`` of its images, rounded down. It can be
        slightly less if large groups leave no exact solution.
    """
    names, kind = np.unique(types, return_inverse=True)
    room = np.floor(np.bincount(kind) * fraction + 1e-9).astype(int)
    picked = np.zeros(len(types), bool)

    # Groups go first, while there is room for them. Single images then fill what is left.
    members = [np.flatnonzero(groups == group) for group in rng.permutation(np.unique(groups))]
    several = [m for m in members if len(m) > 1]
    single = [m for m in members if len(m) == 1]
    skipped = []
    for images in several:
        needed = np.bincount(kind[images], minlength=len(names))
        if rng.random() < fraction and (needed <= room).all():
            picked[images] = True
            room -= needed
        else:
            skipped.append((images, needed))
    # If chance skipped so many groups that single images cannot fill the room, add some back.
    available = np.bincount(kind[[m[0] for m in single]], minlength=len(names))
    for images, needed in skipped:
        if (needed[room > available] > 0).any() and (needed <= room).all():
            picked[images] = True
            room -= needed
    for images in single:
        if room[kind[images[0]]] > 0:
            picked[images] = True
            room[kind[images[0]]] -= 1
    return picked


def make_splits(manifest: pd.DataFrame, pairs: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Add the columns ``part`` and ``supervised`` to the manifest.

    ``supervised`` says how the classifier uses an image: train, validation or held_out. It is empty
    outside the focus categories. Its held-out images are the same as PatchCore's, so both models
    are judged on identical images.
    """
    settings = config.splits
    splits = manifest.assign(part="", supervised="")
    groups = part_groups(splits["path"], pairs)

    def choose(rows: pd.Index, fraction: float, purpose: str) -> pd.Index:
        # Every choice has its own random numbers, so changing one category leaves the rest alone.
        rng = np.random.default_rng([config.seed, crc32(purpose.encode())])
        types = splits.loc[rows, "defect_type"].to_numpy(str)
        return rows[pick_share(types, groups[rows], fraction, rng)]

    for category, images in splits.groupby("category"):
        train = images.index[images["split"] == "train"]
        test = images.index[images["split"] == "test"]
        splits.loc[train, "part"] = "fit"
        splits.loc[test, "part"] = "held_out"
        validation = choose(train, settings.good_validation_fraction, f"{category}/validation")
        calibration = choose(test, settings.calibration_fraction, f"{category}/calibration")
        splits.loc[validation, "part"] = "validation"
        splits.loc[calibration, "part"] = "calibration"

        if category in config.data.focus_categories:
            splits.loc[images.index, "supervised"] = splits.loc[images.index, "part"].replace(
                {"fit": "train", "calibration": "train"}
            )
            share = settings.supervised_validation_fraction
            chosen = choose(calibration, share, f"{category}/supervised")
            splits.loc[chosen, "supervised"] = "validation"
    return splits


def leaks(splits: pd.DataFrame, pairs: pd.DataFrame) -> list[str]:
    """List every image, or photo of the same part, that crosses a border we control.

    Pairs between MVTec's own training and test sets are not listed: those sets are fixed, and
    moving images would make the results incomparable with published ones. They are counted in the
    report instead.
    """
    problems = []
    for column in ("split", "part", "supervised"):
        used = splits[splits[column] != ""]
        parts = used.groupby("sha256")[column].nunique()
        repeated = used[used["sha256"].isin(parts.index[parts > 1])]
        problems += [f"same file in two {column} sets: {path}" for path in repeated["path"]]

    info = splits.set_index("path")
    for pair in pairs.itertuples():
        a, b = info.loc[pair.path_a], info.loc[pair.path_b]
        if a["split"] == b["split"]:
            problems += [
                f"same part in two {column} sets: {pair.path_a} and {pair.path_b}"
                for column in ("part", "supervised")
                if a[column] != b[column]
            ]
    return problems


def build_report(splits: pd.DataFrame, pairs: pd.DataFrame) -> dict[str, object]:
    """Count the images in every part."""

    def count(column: str, rows: pd.DataFrame) -> dict[str, dict[str, dict[str, int]]]:
        tables = {}
        for category, images in rows.groupby("category"):
            table = pd.crosstab(images[column], images["defect_type"])
            tables[category] = {
                part: {kind: int(n) for kind, n in line.items() if n}
                for part, line in table.iterrows()
            }
        return tables

    sides = splits.set_index("path")["split"]
    crossing = pairs[pairs["path_a"].map(sides) != pairs["path_b"].map(sides)]
    return {
        "leaks": leaks(splits, pairs),
        "same_part_pairs": len(pairs),
        "same_part_pairs_across_mvtec_train_and_test": crossing["path_a"]
        .str.split("/")
        .str[0]
        .value_counts()
        .to_dict(),
        "parts": count("part", splits),
        "supervised": count("supervised", splits[splits["supervised"] != ""]),
    }


def write_splits(splits: pd.DataFrame, path: Path) -> str:
    """Write the table and return its hash, which changes if any image changes its part."""
    splits.to_csv(path, index=False, lineterminator="\n")
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Create the splits named in the settings. Stop without writing them if anything leaks."""
    config = load_config()
    pairs = pd.read_csv(config.data.same_part_pairs)
    splits = make_splits(read_manifest(config.data.manifest), pairs, config)
    report = build_report(splits, pairs)
    if report["leaks"]:
        raise SystemExit("\n".join(["Leaks found, nothing written:", *report["leaks"]]))
    report = {
        "seed": config.seed,
        "splits_sha256": write_splits(splits, config.data.splits),
    } | report
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(splits["part"].value_counts().to_string())
    print(f"No leaks. Wrote {config.data.splits} and {REPORT}")


if __name__ == "__main__":
    main()
