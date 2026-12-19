"""Measure how long one inspection takes, with PyTorch and with ONNX Runtime.

One image at a time, as on a conveyor. Reading the file is not included, because a camera delivers
the picture in memory. The first runs are not counted: programs are slower while they warm up.

p50 is the typical time. p95 is the time that 95% of the images stay below. A conveyor must be slow
enough for the p95, not for the average.
"""

import json
import os
import platform
import time
from collections.abc import Callable

import numpy as np
import onnxruntime
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from vision.config import PROJECT_ROOT, Config, load_config
from vision.data.transforms import prepare_image, read_image
from vision.localisation import find_defects
from vision.models.export_onnx import ONNX_FOLDER
from vision.models.patchcore import PatchCore, gaussian_blur, nearest_distance
from vision.onnx_model import OnnxPatchCore
from vision.train import bank_path

REPORT = PROJECT_ROOT / "results" / "speed.json"
TABLE = PROJECT_ROOT / "results" / "speed.md"
STEPS = ("preprocessing", "network", "search", "postprocessing")
WARM_UP = 10
IMAGES = 100
CORESET_SHARES = (0.01, 0.025, 0.05, 0.10)
Stages = list[Callable]


def torch_stages(model: PatchCore) -> Stages:
    """Return PatchCore's three model steps. Each one waits until the GPU is done."""

    def wait() -> None:
        if model.device.type == "cuda":
            torch.cuda.synchronize()

    def network(images: np.ndarray) -> torch.Tensor:
        features = model.embed(torch.from_numpy(images).to(model.device))
        wait()
        return features

    def search(features: torch.Tensor) -> torch.Tensor:
        patches = features.permute(0, 2, 3, 1).flatten(0, 2)
        distances = nearest_distance(patches, model.bank)
        wait()
        return distances.reshape(1, 1, *features.shape[-2:])

    def finish(grid: torch.Tensor, size: int) -> tuple[float, np.ndarray]:
        maps = F.interpolate(grid, (size, size), mode="bilinear", align_corners=False)
        maps = gaussian_blur(maps, model.config.smoothing_sigma)
        return grid.max().item(), maps[0, 0].cpu().numpy()

    return [network, search, finish]


def onnx_stages(model: OnnxPatchCore) -> Stages:
    """Return the same three steps for the exported model."""

    def finish(grid: np.ndarray, size: int) -> tuple[float, np.ndarray]:
        scores, maps = model.finish(grid, (size, size))
        return scores[0].item(), maps[0]

    return [model.describe, model.find_nearest, finish]


@torch.inference_mode()
def time_stages(
    photos: list[Image.Image], stages: Stages, config: Config, warm_up: int = WARM_UP
) -> pd.DataFrame:
    """Inspect the photos one by one. Return the milliseconds of each step, one row per photo."""
    network, search, finish = stages
    rows = []
    for photo in photos[:warm_up] + photos:
        marks = [time.perf_counter()]
        image = prepare_image(photo, config.image)[None]
        marks.append(time.perf_counter())
        features = network(image)
        marks.append(time.perf_counter())
        grid = search(features)
        marks.append(time.perf_counter())
        _, anomaly_map = finish(grid, config.image.crop)
        find_defects(anomaly_map, float(np.median(anomaly_map)) * 1.5, config.localisation.min_area)
        marks.append(time.perf_counter())
        rows.append(np.diff(marks) * 1000)
    table = pd.DataFrame(rows[warm_up:], columns=STEPS)
    return table.assign(total=table.sum(axis=1))


def summarise(table: pd.DataFrame) -> dict[str, float]:
    """Return p50, p95 and frames per second of the whole inspection, and the p50 of each step."""
    return {
        "p50_ms": round(float(table["total"].quantile(0.5)), 1),
        "p95_ms": round(float(table["total"].quantile(0.95)), 1),
        # From the average, because that is how many parts get done in a longer time.
        "fps": round(float(1000 / table["total"].mean()), 1),
        "steps_p50_ms": {step: round(float(table[step].quantile(0.5)), 1) for step in STEPS},
    }


def cpu_name() -> str:
    """Return the name on the box, such as "Intel Core i5", where the system tells it."""
    if platform.system() == "Windows":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def hardware() -> dict[str, object]:
    """Describe the machine, because times mean nothing without it."""
    return {
        "cpu": cpu_name(),
        "logical_cores": os.cpu_count(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "system": platform.platform(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "onnxruntime": onnxruntime.__version__,
    }


def write_table(report: dict) -> None:
    """Write the results as Markdown tables."""

    def line(name: str, row: dict) -> str:
        steps = " | ".join(f"{row['steps_p50_ms'][step]:.1f}" for step in STEPS)
        return (
            f"| {name} | {row['p50_ms']:.1f} | {row['p95_ms']:.1f} | {row['fps']:.1f} | {steps} |"
        )

    head = "p50 | p95 | FPS | Preprocessing | Network | Search | Postprocessing |"
    machine = report["hardware"]
    lines = [
        "# Speed",
        "",
        f"Written by `make benchmark`. One image at a time, {report['images']} images of "
        f"`{report['category']}`, all times in milliseconds. Image size {report['image_size']}, "
        f"memory bank {report['bank_patches']} patches ({report['bank_megabytes']:.0f} MB).",
        "",
        f"CPU: {machine['cpu']}, {machine['logical_cores']} logical cores. GPU: {machine['gpu']}.",
        "",
        f"| Runs with | {head}",
        "|---|---|---|---|---|---|---|---|",
        *(line(name, row) for name, row in report["runtimes"].items()),
        "",
        "## Smaller memory banks (ONNX Runtime, CPU)",
        "",
        "Speed only. The final test used 10%. Its results do not apply to the other sizes.",
        "",
        f"| Share of patches kept | {head}",
        "|---|---|---|---|---|---|---|---|",
        *(line(name, row) for name, row in report["bank_sizes"].items()),
    ]
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    """Time all runtimes on calibration images of the first focus category."""
    config = load_config()
    category = config.data.focus_categories[0]
    splits = pd.read_csv(config.data.splits, keep_default_na=False)
    rows = splits[(splits["category"] == category) & (splits["part"] == "calibration")]
    paths = rows["path"].sample(IMAGES, replace=len(rows) < IMAGES, random_state=config.seed)
    photos = [read_image(config.data.root / path) for path in paths]

    runtimes = {}
    devices = {"PyTorch, GPU": "cuda", "PyTorch, CPU": "cpu"}
    if not torch.cuda.is_available():
        del devices["PyTorch, GPU"]
    for name, device in devices.items():
        model = PatchCore(config.patchcore).to(device)
        model.load(bank_path(category))
        runtimes[name] = summarise(time_stages(photos, torch_stages(model), config))
        print(name, runtimes[name], flush=True)

    exported = OnnxPatchCore(ONNX_FOLDER, config.patchcore)
    exported.load(category)
    runtimes["ONNX Runtime, CPU"] = summarise(time_stages(photos, onnx_stages(exported), config))
    print("ONNX Runtime, CPU", runtimes["ONNX Runtime, CPU"], flush=True)

    # The coreset was built step by step, so its beginning is exactly the smaller coreset.
    bank, sizes = exported.bank, {}
    for share in CORESET_SHARES:
        exported.bank = bank[: round(len(bank) * share / config.patchcore.coreset_ratio)]
        sizes[f"{share:.1%}"] = summarise(time_stages(photos, onnx_stages(exported), config))
        print(f"{share:.1%}", sizes[f"{share:.1%}"], flush=True)

    report = {
        "category": category,
        "images": len(photos),
        "photo_size": list(photos[0].size),
        "image_size": f"{config.image.crop} x {config.image.crop}",
        "bank_patches": len(bank),
        "bank_megabytes": round(bank.nbytes / 1024**2, 1),
        "hardware": hardware(),
        "runtimes": runtimes,
        "bank_sizes": sizes,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_table(report)
    print(f"Wrote {REPORT} and {TABLE}")


if __name__ == "__main__":
    main()
