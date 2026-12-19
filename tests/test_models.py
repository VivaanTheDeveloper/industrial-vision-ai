import numpy as np
import pytest
import torch
from PIL import Image

from vision.config import ImageConfig, load_config
from vision.data.transforms import prepare_image
from vision.models.backbone import Backbone
from vision.models.baseline_knn import WholeImageBaseline
from vision.models.coreset import greedy_coreset, project
from vision.models.patchcore import PatchCore, gaussian_blur, nearest_distance
from vision.synthetic import draw_washer


@pytest.fixture
def tiny(monkeypatch):
    """PatchCore with a small untrained network, so that tests need no download."""
    torch.manual_seed(0)
    monkeypatch.setattr("vision.models.backbone.get_model", small_random_network)
    config = load_config().patchcore.model_copy(update={"backbone": "resnet18"})
    return PatchCore(config)


def small_random_network(name, weights):
    from torchvision.models import get_model

    return get_model(name, weights=None)


def washers(kind, seeds):
    size = ImageConfig(resize=256, crop=224)
    images = [draw_washer(kind, seed) for seed in seeds]
    prepared = [prepare_image(Image.fromarray(image[..., ::-1]), size) for image, _ in images]
    masks = np.stack([mask[16:-16, 16:-16] > 0 for _, mask in images])
    return torch.from_numpy(np.stack(prepared)), masks


def test_coreset_covers_rare_rows():
    torch.manual_seed(0)
    crowd = torch.randn(500, 8) * 0.01
    rare = torch.eye(8)[:3] * 10
    chosen = greedy_coreset(torch.cat([crowd, rare]), 5, seed=0)
    assert {500, 501, 502} <= set(chosen.tolist())


def test_coreset_size_repeatability_and_uniqueness():
    rows = torch.randn(100, 8, generator=torch.Generator().manual_seed(0))
    chosen = greedy_coreset(rows, 100, seed=3)
    assert sorted(chosen.tolist()) == list(range(100))
    assert torch.equal(chosen[:20], greedy_coreset(rows, 20, seed=3))
    with pytest.raises(ValueError, match="cannot choose"):
        greedy_coreset(rows, 101, seed=3)


def test_coreset_equals_the_textbook_version():
    rows = torch.randn(60, 5, generator=torch.Generator().manual_seed(1))
    chosen = greedy_coreset(rows, 15, seed=0).tolist()
    expected = chosen[:1]
    while len(expected) < 15:
        expected.append(int(torch.cdist(rows, rows[expected]).amin(1).argmax()))
    assert chosen == expected


def test_projection_roughly_keeps_distances():
    rows = torch.randn(50, 1536, generator=torch.Generator().manual_seed(0))
    ratio = torch.pdist(project(rows, 128, seed=0)) / torch.pdist(rows)
    assert ratio.mean() == pytest.approx(1, abs=0.05)
    assert ratio.std() < 0.1
    assert project(rows[:, :64], 128, seed=0).shape == (50, 64)


def test_nearest_distance():
    bank = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    patches = torch.tensor([[3.0, 4.0], [10.0, 1.0], [0.0, 0.0]])
    assert nearest_distance(patches, bank, chunk=2).tolist() == pytest.approx([5, 1, 0])


def test_blur_keeps_flat_maps_and_matches_scipy():
    from scipy.ndimage import gaussian_filter

    maps = torch.rand(2, 1, 60, 70, dtype=torch.float64)
    ours = gaussian_blur(maps, 4)
    expected = [gaussian_filter(m[0].numpy(), 4, mode="mirror") for m in maps]
    assert np.allclose(ours[:, 0].numpy(), np.stack(expected))


def test_patchcore_shapes_and_bank_size(tiny):
    good, _ = washers("good", range(4))
    assert tiny.embed(good).shape == (4, 128 + 256, 28, 28)
    tiny.fit(good.split(2), seed=0)
    assert tiny.bank.shape == (4 * 28 * 28 // 10, 384)
    assert tiny.bank_megabytes == pytest.approx(313 * 384 * 4 / 1024**2)
    scores, maps = tiny(good)
    assert scores.shape == (4,)
    assert maps.shape == (4, 224, 224)


def test_patchcore_points_at_the_defect(tiny):
    tiny.fit([washers("good", range(8))[0]], seed=0)
    good_scores, _ = tiny(washers("good", range(50, 54))[0])
    images, masks = washers("missing_hole", range(60, 64))
    scores, maps = tiny(images)
    assert scores.min() > good_scores.max()
    for anomaly_map, mask in zip(maps.numpy(), masks, strict=True):
        assert mask[np.unravel_index(anomaly_map.argmax(), mask.shape)]


def test_patchcore_needs_a_bank(tiny):
    with pytest.raises(RuntimeError, match="empty"):
        tiny(washers("good", [0])[0])


def test_save_and_load(tiny, tmp_path):
    good, _ = washers("good", range(3))
    tiny.fit([good], seed=0)
    tiny.save(tmp_path / "washer" / "bank.pt")
    before, _ = tiny(good)
    tiny.bank = torch.empty(0)
    tiny.load(tmp_path / "washer" / "bank.pt")
    assert torch.allclose(tiny(good)[0], before, atol=0.01)

    tiny.config = tiny.config.model_copy(update={"coreset_ratio": 0.5})
    with pytest.raises(ValueError, match="different PatchCore settings"):
        tiny.load(tmp_path / "washer" / "bank.pt")


def test_backbone_is_frozen_and_ignores_the_rest_of_the_batch():
    backbone = Backbone("resnet18", ("layer2",), weights=None)
    assert not any(p.requires_grad for p in backbone.parameters())
    images = torch.rand(3, 3, 64, 64)
    together, alone = backbone(images)[0][:1], backbone(images[:1])[0]
    assert torch.allclose(together, alone, atol=1e-5)


def test_whole_image_baseline():
    torch.manual_seed(0)
    model = WholeImageBaseline("resnet18", weights=None)
    good, _ = washers("good", range(6))
    model.fit(good.split(4))
    assert model.bank.shape == (6, 512)
    assert model(good).max() < 1e-2  # known images have distance zero
    assert model(washers("missing_hole", [9])[0]) > model(washers("good", [9])[0])
