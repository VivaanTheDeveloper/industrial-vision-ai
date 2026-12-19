import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import v2

from vision.config import ImageConfig
from vision.data.datasets import InspectionDataset
from vision.data.manifest import build_manifest
from vision.data.transforms import prepare_image, prepare_mask, read_image
from vision.synthetic import draw_washer

SIZE = ImageConfig(resize=256, crop=224)


@pytest.mark.parametrize("shape", [(900, 900), (700, 1024), (301, 257)])
def test_same_result_as_torchvision(shape):
    pixels = np.random.default_rng(0).integers(0, 256, (*shape, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    reference = v2.Compose(
        [
            v2.Resize(256),
            v2.CenterCrop(224),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    ours = prepare_image(image, SIZE)
    assert ours.shape == (3, 224, 224)
    assert ours.dtype == np.float32
    assert np.abs(ours - reference(image).numpy()).max() < 1e-5


def test_grayscale_becomes_three_equal_channels(tmp_path):
    Image.fromarray(np.full((300, 300), 128, np.uint8)).save(tmp_path / "gray.png")
    image = read_image(tmp_path / "gray.png")
    assert image.mode == "RGB"
    assert len(set(image.getpixel((5, 5)))) == 1


def test_mask_lines_up_with_the_image():
    # A white square on black: where the mask is True, the image must be white.
    pixels = np.zeros((1000, 1000), np.uint8)
    pixels[300:500, 600:900] = 255
    image, mask = (
        prepare_image(Image.fromarray(pixels), SIZE),
        prepare_mask(Image.fromarray(pixels), SIZE),
    )
    assert mask.dtype == bool
    assert mask.shape == (224, 224)
    white = image[0] > (image[0].min() + image[0].max()) / 2
    assert (white != mask).mean() < 0.005  # only the blurred edge may differ


def test_dataset(tiny_dataset):
    dataset = InspectionDataset(build_manifest(tiny_dataset), tiny_dataset, SIZE)
    items = {item["path"]: item for item in (dataset[i] for i in range(len(dataset)))}
    assert len(items) == 10
    scratch = items["washer/test/scratch/000.png"]
    assert scratch["image"].shape == (3, 224, 224)
    assert scratch["is_defect"]
    expected = prepare_mask(Image.fromarray(draw_washer("scratch", 20)[1]), SIZE)
    assert np.array_equal(scratch["mask"].numpy(), expected)
    assert expected.any()
    good = items["washer/train/good/000.png"]
    assert not good["is_defect"]
    assert not good["mask"].any()
