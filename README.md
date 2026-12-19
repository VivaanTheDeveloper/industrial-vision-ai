# Industrial Vision AI

A visual inspection system that learns what good parts look like, rejects parts that deviate, and
shows where the suspicious region is.

**Status:** in development. PatchCore works and is benchmarked. The supervised comparison, thresholds,
ONNX export, API and dashboard are still to come.

## Results so far

Average over all 15 MVTec AD categories, official split, one run:

| Model | Image AUROC | Pixel AUROC | AUPRO |
|---|---|---|---|
| Baseline: nearest good image | 86.15 | - | - |
| **PatchCore (this repository)** | **98.80** | **97.88** | **90.91** |
| PatchCore paper, same backbone, image size and coreset | 99.0 | 98.1 | 93.5 |

Both models use the same pretrained network and the same nearest-neighbour idea. Only PatchCore
compares patches instead of whole images. [All categories](results/benchmark.md)

**Is the implementation right?** On five categories it was compared with
[anomalib](https://github.com/open-edge-platform/anomalib), using the same weights and settings. All
metrics agree within 0.3 points, also on `tile`, where AUPRO is far below the paper's 87.4. So the
AUPRO gap to the paper is not specific to this code. Its cause is not known. The AUPRO calculation
itself gives the same values as MVTec's evaluation code.
[Comparison](results/anomalib_comparison.json)

**Read these numbers with care.** They need no threshold, so they do not say how many good parts would
be rejected. MVTec's images have [known problems](data/README.md#two-problems-in-the-dataset) too.

## Plan

- PatchCore anomaly detection, trained on defect-free images only, on the 15 MVTec AD categories
- A supervised classifier as a comparison, including on a defect type it has never seen
- ONNX export, a simulated conveyor, a FastAPI service and a Streamlit dashboard

## Setup

Needs [uv](https://docs.astral.sh/uv/) and `make`.

| Command | What it does |
|---|---|
| `make setup` | Install everything. Add `TORCH=cpu` to this and other commands if you have no NVIDIA GPU |
| `make gpu-check` | Show whether PyTorch can use the GPU |
| `make data` | Check, unpack and describe the dataset. [How to download it](data/README.md) |
| `make splits` | Divide the images into parts, and stop if anything leaks |
| `make shortcuts` | Test whether trivial image statistics give the answer away |
| `make benchmark-accuracy` | Benchmark the baseline and PatchCore on all 15 categories |
| `make compare-anomalib` | Compare our PatchCore with anomalib's |
| `make eda` | Run the dataset notebook. The copy with pictures stays in `results/local/` |
| `make test` | Run the tests |
| `make lint` | Check code style |
| `make check-private` | Check that no private file, dataset image or weight is in the git history |

## Learning notebooks

The first two use washers drawn in code, so they run without the dataset.

- [`00_opencv_basics`](notebooks/00_opencv_basics.ipynb): find a scratch with classic image
  processing, then see where that approach breaks
- [`01_cv_tasks_overview`](notebooks/01_cv_tasks_overview.ipynb): classification, detection,
  segmentation and anomaly detection on the same part
- [`02_mvtec_eda`](notebooks/02_mvtec_eda.ipynb): a first look at MVTec AD. Committed without
  pictures because of the dataset's licence

Run `make notebooks` to execute the first two again.

## Settings

All settings are in [`configs/default.yaml`](configs/default.yaml).

## Licence

The code is under the [MIT licence](LICENSE). The
[MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) is under CC BY-NC-SA 4.0
and is not included here. Models trained on it are for non-commercial, research and portfolio use
only.
