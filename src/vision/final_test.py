"""The final test on the held-out images. Its numbers are computed once.

All thresholds and models are fixed beforehand by ``vision.freeze``. This module checks that they
are still the same, and chooses nothing itself.

``results/final_test.json`` is never overwritten. Running again writes to ``results/local/``, so a
repeat can confirm the numbers but not replace them. ``--rehearsal`` runs everything on calibration
images, to find mistakes in the code without opening the held-out ones.
"""

import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from vision.config import PROJECT_ROOT, Config, load_config, seed_everything
from vision.evaluate import image_auroc
from vision.freeze import (
    THRESHOLDS,
    classifier_path,
    comparison_scores,
    comparison_thresholds,
    file_hash,
    fit_linear,
    linear_path,
    load_classifier,
    patchcore_outputs,
    patchcore_thresholds,
)
from vision.localisation import find_defects
from vision.localisation_report import compare_with_truth
from vision.models.patchcore import PatchCore
from vision.supervised_comparison import MIXED, NAMES, UNSEEN_RUNS, CategoryExperiment
from vision.train import bank_path

RESULTS = PROJECT_ROOT / "results"
MISSING_PARTS = {"cable": ["missing_cable", "missing_wire"], "transistor": ["misplaced"]}


def likely_range(count: int, total: int) -> list[float]:
    """Return the 95% Wilson interval of a share.

    10 of 10 does not prove 100%. With so few images, the true value can be clearly lower, and this
    shows by how much.
    """
    if not total:
        return [0.0, 1.0]
    z, share = 1.96, count / total
    centre = share + z**2 / (2 * total)
    spread = z * math.sqrt(share * (1 - share) / total + z**2 / (4 * total**2))
    scale = 1 + z**2 / total
    return [
        round(max(0.0, (centre - spread) / scale), 4),
        round(min(1.0, (centre + spread) / scale), 4),
    ]


def operational(rejected: np.ndarray, rows: pd.DataFrame) -> dict[str, object]:
    """Return what a factory wants to know about accept/reject decisions."""
    defect = (rows["label"] == "defect").to_numpy()
    caught, false_rejects = int((rejected & defect).sum()), int((rejected & ~defect).sum())
    defects, good = int(defect.sum()), int((~defect).sum())
    types = rows["defect_type"].to_numpy(str)
    return {
        "defects": defects,
        "defects_caught": caught,
        "defects_missed": defects - caught,
        "good_parts": good,
        "good_parts_rejected": false_rejects,
        "recall": round(caught / defects, 4),
        "recall_range": likely_range(caught, defects),
        "escape_rate": round((defects - caught) / defects, 4),
        "false_reject_rate": round(false_rejects / good, 4),
        "false_reject_range": likely_range(false_rejects, good),
        # Depends on the share of defects, which is far higher here than in a factory.
        "precision": round(caught / max(1, caught + false_rejects), 4),
        "caught_by_type": {
            str(kind): [int(rejected[types == kind].sum()), int((types == kind).sum())]
            for kind in np.unique(types[defect])
        },
    }


def check_same(found: dict[str, float], frozen: dict[str, float], what: str) -> None:
    """Stop if thresholds computed again differ from the frozen ones."""
    for name, value in found.items():
        if not math.isclose(value, frozen[name], rel_tol=1e-3, abs_tol=1e-3):
            raise SystemExit(f"{what}: {name} is {value}, but {frozen[name]} was frozen")


def check_hash(path: Path, expected: str) -> None:
    """Stop if a file is not the frozen one."""
    if file_hash(path) != expected:
        raise SystemExit(f"{path} is not the frozen file")


def check_patchcore(
    model: PatchCore, rows: pd.DataFrame, frozen: dict, config: Config, test_part: str
) -> tuple[dict[str, object], pd.DataFrame]:
    """Judge PatchCore's decisions and boxes in one category, with the frozen thresholds."""
    category = rows["category"].iloc[0]
    check_hash(bank_path(category), frozen["model_sha256"])
    model.load(bank_path(category))
    good = rows[(rows["part"] == "calibration") & (rows["label"] == "good")]
    check_same(
        patchcore_thresholds(patchcore_outputs(model, good, config), config), frozen, category
    )

    test = patchcore_outputs(model, rows[rows["part"] == test_part], config)
    rejected = (test["score"] > frozen["image_threshold"]).to_numpy()
    defect = (test["label"] == "defect").to_numpy()
    threshold, area = frozen["pixel_threshold"], config.localisation.min_area
    has_box = np.array([bool(find_defects(m, threshold, area)[1]) for m in test["map"]])
    visible = test[[truth.any() for truth in test["truth"]]]
    boxes = pd.DataFrame(
        [
            compare_with_truth(row["map"], row["truth"], threshold, area)
            for _, row in visible.iterrows()
        ]
    )
    result = operational(rejected, test) | {
        "image_auroc": round(image_auroc(test["score"].to_numpy(), defect), 4),
        "boxes": int(boxes["boxes"].sum()),
        "boxes_on_a_defect": int(boxes["boxes_right"].sum()),
        "defective_images_in_view": len(visible),
        "defective_images_with_box_on_defect": int(boxes["image_found"].sum()),
        "good_parts_with_box": int((has_box & ~defect).sum()),
        "rejected_without_box": int((rejected & ~has_box).sum()),
    }
    scores = test[["category", "path", "defect_type", "score"]].assign(rejected=rejected)
    return result, scores


def compare_models(
    experiment: CategoryExperiment, frozen: dict, test: np.ndarray
) -> dict[str, object]:
    """Judge all models of one focus category on the same held-out images."""
    config, rows = experiment.config, experiment.rows
    path = classifier_path(experiment.category)
    check_hash(path, frozen["model_sha256"])
    network, _ = load_classifier(path, config, experiment.device)
    train = (rows["supervised"] == "train").to_numpy()
    check_hash(linear_path(experiment.category), frozen["linear_sha256"])
    linear = joblib.load(linear_path(experiment.category))  # our own file: the hash was checked
    scores = comparison_scores(experiment, linear, network)
    check_same(comparison_thresholds(experiment, scores), frozen["thresholds"], experiment.category)

    known = {}
    for model, values in scores.items():
        rejected = values[test] > frozen["thresholds"][model]
        known[model] = operational(rejected, rows[test]) | {
            "image_auroc": round(image_auroc(values[test], experiment.is_defect[test]), 4)
        }
    result = {"types_known": known, "type_unseen": {}}

    types = rows["defect_type"].to_numpy(str)
    for kind in sorted(set(types[test]) - {"good", MIXED}):
        # The same training images as before, without this type and without mixed images.
        without = train & ~np.isin(types, [kind, MIXED])
        judged = test & np.isin(types, [kind, "good"])
        new = judged & (types == kind)
        runs = []
        for run in range(UNSEEN_RUNS):
            labels = experiment.is_defect.astype(int)
            network = experiment.train_network(without, labels, config.seed + run)
            values = comparison_scores(experiment, fit_linear(experiment, without), network)
            limits = comparison_thresholds(experiment, values)
            runs.append(
                {
                    model: (
                        float((values[model][new] > limits[model]).mean()),
                        image_auroc(values[model][judged], types[judged] == kind),
                    )
                    for model in values
                }
            )
        entry = {"images": int(new.sum())}
        for model in NAMES:
            caught, total = known[model]["caught_by_type"][kind]
            entry[model] = {
                "caught_when_seen": round(caught / total, 4),
                "caught_when_unseen": round(float(np.mean([r[model][0] for r in runs])), 4),
                "auroc_when_unseen": round(float(np.mean([r[model][1] for r in runs])), 4),
            }
        result["type_unseen"][kind] = entry
        print(experiment.category, "without", kind, entry["finetuned"], flush=True)

    if "types_model_sha256" in frozen:
        path = classifier_path(f"{experiment.category}_types")
        check_hash(path, frozen["types_model_sha256"])
        network, names = load_classifier(path, config, experiment.device)
        guess = np.array(names)[experiment.predict(network).argmax(axis=1)]
        defects = test & experiment.is_defect
        table = pd.crosstab(types[defects], guess[defects])
        table = table.reindex(index=names, columns=names, fill_value=0)
        result["type_naming"] = {
            "images": int(defects.sum()),
            "correct": int((guess == types)[defects].sum()),
            "types": names,
            "confusion_rows_are_true": table.to_numpy().tolist(),
        }
    return result


def totals(patchcore: dict[str, dict]) -> dict[str, object]:
    """Add up the counts of all categories."""
    table = pd.DataFrame(patchcore).T
    count = {
        key: int(table[key].sum())
        for key in ("defects", "defects_caught", "good_parts", "good_parts_rejected")
    }
    return count | {
        "recall": round(count["defects_caught"] / count["defects"], 4),
        "recall_range": likely_range(count["defects_caught"], count["defects"]),
        "false_reject_rate": round(count["good_parts_rejected"] / count["good_parts"], 4),
        "false_reject_range": likely_range(count["good_parts_rejected"], count["good_parts"]),
    }


def average_unseen(comparison: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Average over all left-out types. Every type counts the same."""
    entries = [entry for r in comparison.values() for entry in r["type_unseen"].values()]
    return {
        model: {
            key: round(float(np.mean([entry[model][key] for entry in entries])), 4)
            for key in ("caught_when_seen", "caught_when_unseen", "auroc_when_unseen")
        }
        for model in NAMES
    }


def write_table(report: dict, path: Path) -> None:
    """Write the results as Markdown tables."""

    def share(count: int, total: int) -> str:
        return f"{count} of {total} ({count / total:.1%})"

    lines = [
        "# Final test",
        "",
        "Held-out images, used once. Thresholds and models were fixed and committed before, in "
        "[`thresholds.json`](thresholds.json). Written by `make final-test`.",
        "",
        "## PatchCore",
        "",
        "| Category | Image AUROC | Defects caught | Defects missed | Good parts rejected "
        "| Precision | Defective images with a box on the defect |",
        "|---|---|---|---|---|---|---|",
    ]
    for category, row in report["patchcore"].items():
        lines.append(
            f"| {category} | {100 * row['image_auroc']:.2f} "
            f"| {share(row['defects_caught'], row['defects'])} | {row['defects_missed']} "
            f"| {share(row['good_parts_rejected'], row['good_parts'])} | {row['precision']:.1%} "
            f"| {row['defective_images_with_box_on_defect']} of {row['defective_images_in_view']} |"
        )
    total = report["patchcore_total"]
    lines += [
        f"| **All 15** | | {share(total['defects_caught'], total['defects'])} "
        f"| {total['defects'] - total['defects_caught']} "
        f"| {share(total['good_parts_rejected'], total['good_parts'])} | | |",
        "",
        "Precision depends on how many parts are defective. Here most are, in a factory very few "
        "are. With few images, the true values can differ: `final_test.json` gives 95% ranges.",
        "",
        "### Missing or misplaced parts",
        "",
    ]
    for category, kinds in MISSING_PARTS.items():
        for kind in kinds:
            if kind in report["patchcore"].get(category, {}).get("caught_by_type", {}):
                caught, count = report["patchcore"][category]["caught_by_type"][kind]
                lines.append(f"- {category}, `{kind}`: {caught} of {count} caught")
    lines += [
        "",
        "## All models on the same images",
        "",
        "Supervised models had to take their thresholds from less suitable good parts. Image AUROC "
        "needs no threshold, so it is the fairer comparison.",
        "",
        "| Category | Model | Image AUROC | Defects caught | Good parts rejected |",
        "|---|---|---|---|---|",
    ]
    for category, result in report["comparison"].items():
        for model, title in NAMES.items():
            row = result["types_known"][model]
            lines.append(
                f"| {category} | {title} | {100 * row['image_auroc']:.2f} "
                f"| {row['defects_caught']} of {row['defects']} "
                f"| {row['good_parts_rejected']} of {row['good_parts']} |"
            )
    lines += [
        "",
        "## Defect type never seen in training",
        "",
        f"Average of {UNSEEN_RUNS} runs. In brackets: share caught when the type is known.",
        "",
        "| Category | Left out | Images | PatchCore caught | S1 caught | PatchCore AUROC "
        "| S1 AUROC |",
        "|---|---|---|---|---|---|---|",
    ]

    def cells(entry: dict) -> str:
        one, two = entry["patchcore"], entry["finetuned"]
        return (
            f"{one['caught_when_unseen']:.0%} "
            f"| {two['caught_when_unseen']:.0%} ({two['caught_when_seen']:.0%}) "
            f"| {100 * one['auroc_when_unseen']:.2f} | {100 * two['auroc_when_unseen']:.2f} |"
        )

    for category, result in report["comparison"].items():
        for kind, entry in result["type_unseen"].items():
            lines.append(f"| {category} | {kind} | {entry['images']} | {cells(entry)}")
    lines += [f"| **Average** | | | {cells(report['average_unseen'])}", ""]
    for category, result in report["comparison"].items():
        if "type_naming" in result:
            naming = result["type_naming"]
            lines += [
                "## Naming the defect type (S2)",
                "",
                f"{category}: {naming['correct']} of {naming['images']} right.",
            ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def run(config: Config, frozen: dict, test_part: str, device: str) -> tuple[dict, pd.DataFrame]:
    """Run the whole test and return the report and the score of every image."""
    check_hash(config.data.splits, frozen["splits_sha256"])
    if config.model_dump(mode="json", exclude={"data"}) != frozen["settings"]:
        raise SystemExit("The settings changed after the thresholds were frozen")
    splits = pd.read_csv(config.data.splits, keep_default_na=False)
    pairs = pd.read_csv(config.data.same_part_pairs)

    report = {"images": test_part, "patchcore": {}, "comparison": {}}
    scores = []
    model = PatchCore(config.patchcore).to(device)
    for category, rows in splits.groupby("category"):
        result, found = check_patchcore(
            model, rows, frozen["patchcore"][category], config, test_part
        )
        report["patchcore"][category] = result
        scores.append(found)
        print(category, {k: v for k, v in result.items() if k != "caught_by_type"}, flush=True)
    report["patchcore_total"] = totals(report["patchcore"])

    for category in config.data.focus_categories:
        rows = splits[splits["category"] == category]
        experiment = CategoryExperiment(rows, pairs, config, device, final_test=True)
        test = (experiment.rows["part"] == test_part).to_numpy()
        report["comparison"][category] = compare_models(
            experiment, frozen["supervised"][category], test
        )
    report["average_unseen"] = average_unseen(report["comparison"])
    return report, pd.concat(scores)


def main(rehearsal: bool) -> None:
    """Run the final test, or a rehearsal on calibration images."""
    config = load_config()
    seed_everything(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frozen = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    local = RESULTS / "local"
    local.mkdir(parents=True, exist_ok=True)
    if rehearsal:
        folder, name, part = local, "rehearsal", "calibration"
    elif (RESULTS / "final_test.json").exists():
        print("The final test was already done. This repeat goes to results/local/.")
        folder, name, part = local, "final_test_repeat", "held_out"
    else:
        folder, name, part = RESULTS, "final_test", "held_out"

    report, scores = run(config, frozen, part, device)
    text = json.dumps(report, indent=2) + "\n"
    (folder / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")
    scores.to_csv(local / f"{name}_scores.csv", index=False, lineterminator="\n")
    write_table(report, folder / f"{name}.md")
    print(f"Wrote {folder / name}.json and .md")


if __name__ == "__main__":
    main(rehearsal="--rehearsal" in sys.argv[1:])
