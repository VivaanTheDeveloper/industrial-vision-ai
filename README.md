# Industrial Vision AI

A visual inspection system that learns what good parts look like, rejects parts that deviate, and
shows where the suspicious region is.

**Status:** in development. The dataset is checked and split; no model has been trained yet, so
there are no results to report.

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
