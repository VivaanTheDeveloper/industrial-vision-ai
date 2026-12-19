from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
import torch

from vision.config import load_config
from vision.data.same_part import pairs_above, similarity_matrix
from vision.data.splits import build_report, leaks, make_splits, part_groups, pick_share
from vision.synthetic import draw_washer

NO_PAIRS = pd.DataFrame({"path_a": [], "path_b": []}, dtype=object)


@pytest.fixture
def manifest():
    """Fake rows: 'cable' is a focus category, 'bottle' is not."""
    rows = []
    for category in ("bottle", "cable"):
        for folder, count in {
            "train/good": 40,
            "test/good": 21,
            "test/scratch": 20,
            "test/dent": 10,
        }.items():
            split, kind = folder.split("/")
            for i in range(count):
                path = f"{category}/{folder}/{i:03}.png"
                rows.append((path, category, split, kind, sha256(path.encode()).hexdigest()))
    table = pd.DataFrame(rows, columns=["path", "category", "split", "defect_type", "sha256"])
    return table.assign(label=np.where(table["defect_type"] == "good", "good", "defect"))


def pairs_of(*pairs):
    return pd.DataFrame(pairs, columns=["path_a", "path_b"])


def test_split_sizes(manifest):
    splits = make_splits(manifest, NO_PAIRS, load_config())
    sizes = splits[splits["category"] == "bottle"].groupby(["part", "defect_type"]).size()
    assert sizes.to_dict() == {
        ("fit", "good"): 34,
        ("validation", "good"): 6,
        ("calibration", "good"): 10,
        ("calibration", "scratch"): 10,
        ("calibration", "dent"): 5,
        ("held_out", "good"): 11,
        ("held_out", "scratch"): 10,
        ("held_out", "dent"): 5,
    }
    assert leaks(splits, NO_PAIRS) == []


def test_classifier_and_patchcore_share_the_held_out_images(manifest):
    splits = make_splits(manifest, NO_PAIRS, load_config())
    assert (splits.loc[splits["category"] == "bottle", "supervised"] == "").all()
    cable = splits[splits["category"] == "cable"]
    assert ((cable["supervised"] == "held_out") == (cable["part"] == "held_out")).all()
    assert set(cable.loc[cable["part"] == "validation", "supervised"]) == {"validation"}
    train = cable[cable["supervised"] == "train"]
    assert set(train["defect_type"]) == {"good", "scratch", "dent"}


def test_splits_repeat_and_categories_are_independent(manifest):
    config = load_config()
    both = make_splits(manifest, NO_PAIRS, config)
    assert both.equals(make_splits(manifest, NO_PAIRS, config))
    alone = manifest[manifest["category"] == "cable"].reset_index(drop=True)
    alone = make_splits(alone, NO_PAIRS, config)
    expected = both[both["category"] == "cable"].reset_index(drop=True)
    assert alone.equals(expected)


def test_photos_of_the_same_part_stay_together(manifest):
    pairs = pairs_of(
        *[(f"cable/test/scratch/{i:03}.png", f"cable/test/dent/{i:03}.png") for i in range(6)],
        ("cable/test/scratch/000.png", "cable/test/scratch/010.png"),
        ("cable/train/good/000.png", "cable/train/good/001.png"),
    )
    for seed in range(20):
        config = load_config().model_copy(update={"seed": seed})
        splits = make_splits(manifest, pairs, config)
        assert leaks(splits, pairs) == []
        held_out = splits[(splits["category"] == "cable") & (splits["part"] == "held_out")]
        assert held_out["defect_type"].value_counts().to_dict() == {
            "good": 11,
            "scratch": 10,
            "dent": 5,
        }


def test_leaks_are_found(manifest):
    splits = make_splits(manifest, NO_PAIRS, load_config())
    bottle = splits[splits["category"] == "bottle"]
    a = bottle.index[bottle["part"] == "calibration"][0]
    b = bottle.index[bottle["part"] == "held_out"][0]

    pair = pairs_of((splits.loc[a, "path"], splits.loc[b, "path"]))
    assert [p.split(":")[0] for p in leaks(splits, pair)] == ["same part in two part sets"]

    copied = splits.copy()
    copied.loc[b, "sha256"] = copied.loc[a, "sha256"]
    assert len(leaks(copied, NO_PAIRS)) == 2


def test_pairs_across_mvtecs_own_sets_are_counted_not_blocked(manifest):
    pairs = pairs_of(("cable/train/good/000.png", "cable/test/scratch/000.png"))
    splits = make_splits(manifest, pairs, load_config())
    report = build_report(splits, pairs)
    assert report["leaks"] == []
    assert report["same_part_pairs_across_mvtec_train_and_test"] == {"cable": 1}


def test_part_groups_follow_chains():
    groups = part_groups(pd.Series(list("abcde")), pairs_of(("a", "b"), ("b", "c"), ("x", "e")))
    assert groups[0] == groups[1] == groups[2]
    assert len(set(groups)) == 3


def test_pick_share_rounds_down():
    picked = pick_share(np.array(["a"] * 5), np.arange(5), 0.5, np.random.default_rng(0))
    assert picked.sum() == 2


def test_same_part_search_finds_moved_and_turned_photos():
    rng = np.random.default_rng(0)
    plank, other = (rng.normal(128, 40, (64, 64)) for _ in range(2))
    noise = rng.normal(0, 10, (64, 64))
    photos = np.stack([plank, np.roll(plank, (9, 20), (0, 1)) + noise, np.rot90(plank), other])
    similarity = similarity_matrix(torch.from_numpy(photos))
    pairs = pairs_above(similarity, list("abcd"), 0.5)
    assert list(zip(pairs["path_a"], pairs["path_b"], strict=True)) == [
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
    ]


def test_same_part_search_ignores_brightness():
    photos = [draw_washer("good", 1, brightness)[0][..., 0] for brightness in (1.0, 0.6)]
    assert similarity_matrix(torch.from_numpy(np.stack(photos)))[0, 1] > 0.95


def test_real_splits_do_not_leak():
    data = load_config().data
    if not data.splits.exists():
        pytest.skip("needs the dataset: run `make data splits`")
    splits = pd.read_csv(data.splits, keep_default_na=False)
    assert leaks(splits, pd.read_csv(data.same_part_pairs)) == []
    assert set(splits["part"]) == {"fit", "validation", "calibration", "held_out"}
    assert (splits.loc[splits["split"] == "train", "part"].isin(["fit", "validation"])).all()
