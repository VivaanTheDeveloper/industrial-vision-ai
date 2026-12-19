# Industrial Vision AI

A visual inspection system that learns what good parts look like, rejects parts that deviate, and
shows where the suspicious region is.

**Status:** in development. PatchCore works, is benchmarked shows where defects are, and is compared
with supervised models. Final thresholds, ONNX export, API and dashboard are still to come.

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

### Where is the defect?

![Photo, true defect, heatmap and box for four drawn washers](docs/images/localisation.png)

These washers are drawn in code, because the dataset's licence does not allow its images here. Run
`make train localise` to get the same pictures for MVTec in `results/local/`.

Heatmap colours are tied to the threshold, so a good part stays blue. Pixels above the threshold form
the mask, and each connected area gets a box. On calibration images, which are not the final test:

| Category | Defective images with a box on the defect | Boxes on a defect | Unseen good training images with a box |
|---|---|---|---|
| cable | 44 of 45 | 47 of 48 | 2 of 33 |
| metal_nut | 42 of 45 | 52 of 53 | 0 of 33 |
| transistor | 20 of 20 | 21 of 21 | 0 of 31 |

- **Boxes show the place, not the exact outline.** Marked areas are often larger than the defect.
- **Not every category works this well.** In `capsule`, 32 of 53 defective images get a box on the defect, and in
  `pill` 40 of 68. [All categories](results/localisation.md)

### What about a defect nobody has seen before?

A classifier learns from labelled defects. So we left one defect type out of its training at a time,
and tested on exactly that type: 15 types in `cable`, `metal_nut` and `transistor`.

| Model | Caught, type known | Caught, type never seen | Image AUROC, type never seen |
|---|---|---|---|
| PatchCore, learns from good parts only | 99% | 99% | 99.55 |
| Fine-tuned ResNet-18 | 96% | 81% | 91.21 |
| Logistic regression on frozen features | 73% | 52% | 78.64 |

- **The classifier is good at what it knows.** In `metal_nut` it caught 45 of 45 defects and rejected
  0 of 11 good parts. It also needs labelled defects, which PatchCore does not.
- **The classifier can name the defect.** In `metal_nut` it named 37 of 45 types correctly.
- **The thresholds here are not final.** In `transistor`, PatchCore rejected 9 of 30 good parts instead of
  the intended 5%. The AUROC column does not depend on a threshold.

These are calibration images, 5 to 12 per type. Supervised models learn from part of MVTec's test
set, so the numbers are not comparable with published ones. [All results](results/comparison.md)

## Plan

- PatchCore anomaly detection, trained on defect-free images only, on the 15 MVTec AD categories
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
| `make train` | Build the memory banks that the demo uses |
| `make localise` | Choose pixel thresholds, measure the boxes and draw examples |
| `make compare-supervised` | Compare PatchCore with supervised models. Takes about 35 minutes |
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
