# Industrial Vision AI

A visual inspection system that learns what good parts look like, rejects parts that deviate, and
shows where the suspicious region is.

![Washers pass one by one. Good ones are accepted, damaged ones rejected with a box and a heatmap](docs/images/live_demo.gif)

*Washers drawn in code, inspected by a small demo model. The numbers below come from real photos.*

- **Learns from good parts only**, with PatchCore, implemented here from the paper. No labelled defects needed
- **Final test on unseen photos of 15 products:** 581 of 648 defects caught, 12 of 236 good parts rejected
- **Finds new kinds of defects:** 98.3% caught on three products, against 75.7% for a classifier that had
  not seen the type
- **Runs without PyTorch or a GPU:** 4.2 images per second on a laptop CPU with ONNX Runtime
- **Complete:** live view, API, dashboard with history, Docker, automatic tests

**Try it without the dataset:** [Docker demo](#docker). **Details on the model:**
[model card](models/model_card.md).

## How it works

```mermaid
flowchart LR
    A[Photo] --> B[Pretrained network<br>describes 28 x 28 patches]
    B --> C[Compare each patch with<br>patches of good parts]
    C --> D[Heatmap:<br>distance per patch]
    D --> E[Score:<br>the worst patch]
    E --> F{Above the<br>threshold?}
    F -->|no| G[Accept]
    F -->|yes| H[Reject,<br>with boxes]
```

A factory has thousands of good parts and few defective ones, and new defects appear that nobody has
labelled. So the system stores what good patches look like, and rejects a part if one of its patches
is far from all of them.

## Results

### Final test: accept or reject?

On held-out images that were used once. All thresholds and models were
[fixed and committed](results/thresholds.json) before.

| Category | Defects caught | Good parts rejected |
|---|---|---|
| `cable` | 47 of 47 | 1 of 29 |
| `metal_nut` | 45 of 48 | 0 of 11 |
| `transistor` | 20 of 20 | 3 of 30 |
| **All 15 categories** | **581 of 648 (89.7%)** | **12 of 236 (5.1%)** |

- **The target was to reject at most 5% of good parts.** With this many images, the true share can be
  anywhere from 3 to 9%, and the true share of defects caught from 87 to 92%.
- **Missing or misplaced parts:** all 16 were caught (`missing_cable` 6, `missing_wire` 5, `misplaced` 5).
- **Not ready for every product.** Defects caught: `capsule` 66.1%, `pill` 69.9%, `screw` 72.1%.

[All categories, defect types and models](results/final_test.md)

### How fast is it?

One image at a time on a laptop (11th Gen Intel Core i5-11400H, NVIDIA GeForce RTX 2050):

| Runs with | Typical time (p50) | Slow cases (p95) | Images per second |
|---|---|---|---|
| PyTorch, GPU | 62.5 ms | 69.3 ms | 15.9 |
| PyTorch, CPU | 316.3 ms | 341.4 ms | 3.2 |
| ONNX Runtime, CPU | 239.5 ms | 261.1 ms | 4.2 |

- **The exported model is the tested model.** On 841 calibration images it made the same decisions
  as PyTorch. Scores and heatmaps differ by at most 0.00004 from PyTorch on the same CPU.
  [Comparison](results/onnx_agreement.json)
- **Most of the time goes into comparing patches**, not into the network: 166 of 240 ms with ONNX
  Runtime. A smaller memory bank would be faster, but is not tested. [All steps](results/speed.md)

### Benchmark: comparable with published results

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
- **In the final test**, over all 15 categories, 579 of 647 defective images got a box on the defect.

### What about a defect nobody has seen before?

A classifier learns from labelled defects. So we left one defect type out of its training at a time,
and tested on held-out images of exactly that type: 15 types in `cable`, `metal_nut` and `transistor`.

| Model | Caught, type known | Caught, type never seen | Image AUROC, type never seen |
|---|---|---|---|
| PatchCore, learns from good parts only | 98.3% | 98.3% | 99.81 |
| Fine-tuned ResNet-18 | 95.3% | 75.7% | 90.95 |
| Logistic regression on frozen features | 74.6% | 58.5% | 83.09 |

- **The classifier is good at what it knows.** In `metal_nut` it beat PatchCore: 48 of 48 defects caught
  against 45, and both rejected no good part. But it needs labelled defects, PatchCore does not.
- **The classifier can name the defect, with mistakes.** In `metal_nut` it named 36 of 48 correctly.

Supervised models learn from part of MVTec's test set, so these numbers are not comparable with
published ones. There are only 5 to 13 images per type. The supervised models also had fewer suitable
good parts for choosing a threshold, so AUROC, which needs none, is the fairer comparison.

## Limitations

- **About one defect in ten is missed**, and far more in `capsule`, `pill` and `screw`.
- **One dataset, taken in a laboratory.** Nothing was tested on a real line, or with other light or
  another camera.
- **Small test sets.** Each category has 6 to 30 good held-out parts, so single results can be luck.
- **Slow for a fast line.** On the laptop's CPU, parts must come at most about 4 per second.
- **It cannot name defects.** The type suggestion exists only for `metal_nut` and is often wrong.
- **No commercial use** of models trained on MVTec AD.

More in the [model card](models/model_card.md).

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
| `make calibrate` | Choose all thresholds and train the final classifiers |
| `make final-test` | Test on the held-out images. Never overwrites the first result |
| `make export` | Export the tested models to ONNX, for use without PyTorch |
| `make check-onnx` | Check that the exported models give the same answers |
| `make benchmark` | Measure the time per image |
| `make conveyor` | Watch the model inspect parts. Add `CATEGORY=transistor RATE=3` to change it |
| `make serve` | Start the API at http://localhost:8000/docs |
| `make dashboard` | Start the dashboard at http://localhost:8501. The API must run already |
| `make demo-model` | Train a small model on drawn washers. Needs no dataset |
| `make smoke-test` | Check the running Docker demo |
| `make eda` | Run the dataset notebook. The copy with pictures stays in `results/local/` |
| `make test` | Run the tests |
| `make lint` | Check code style |
| `make check-private` | Check that no private file, dataset image or weight is in the git history |

## Live demo

`make conveyor` replays held-out images like parts on a conveyor, with the decision, the heatmap and
the boxes. Escape ends it. Parts do not wait for the model: if they come too fast, some pass without
inspection, and the window counts them as missed.

It can also read a video file or a camera, and use only a part of the picture:

```
uv run --extra gpu python -m vision.stream --source video.mp4 --category cable --area 100 50 400 400
```

A model only knows the objects it was trained on. In front of a webcam, an MVTec model therefore says
nothing useful. `scripts/capture.py` takes photos of an object of your own, with advice on light and
position. Training on them is not built yet.

## API and dashboard

Run `make export` once, then `make serve` in one terminal and `make dashboard` in another.

| Request | What it does |
|---|---|
| `POST /inspect` | Inspect a picture: decision, score, limit, boxes, heatmap and time |
| `GET /history` | Past inspections. They are kept in a SQLite file in `data/history/` |
| `GET /model/info` | Products, limits, memory bank sizes and final test results |
| `GET /health` | Whether the service is ready |

![Dashboard: a washer with a scratch is rejected, with a box and a heatmap](docs/images/dashboard.png)

The dashboard inspects single pictures, simulates a conveyor, and shows the history and the measured
results. It has no model of its own and asks the API.

PatchCore finds defects but cannot name them. For `metal_nut`, a second model suggests a type for
rejected parts. It is only a guess: in the final test it was right for 36 of 48 defects.

There is no login, so both only accept connections from the same computer.

## Docker

**Without the dataset.** This trains a small model on washers drawn in code, in about a minute. It shows
the system, not its accuracy on real parts.

```
make setup TORCH=cpu
make demo-model TORCH=cpu
docker compose -f docker-compose.yml -f docker-compose.demo.yml up --build
```

**With the MVTec models.** Build and export them first (`make train`, `make export`), then run
`docker compose up --build`.

The dashboard is at http://localhost:8501 and the API at http://localhost:8000/docs.

- The images hold no models, no dataset images and no PyTorch. Models and data are connected as
  read-only folders
- Both programs run as an ordinary user and cannot change their own files
- Only your own computer can connect
- The history stays when containers are removed. `docker compose down --volumes` deletes it

GitHub Actions builds both images after every push, starts the demo from a fresh clone, inspects all
drawn samples and opens every dashboard page.

## Where things are

| Folder | Content |
|---|---|
| `src/vision/` | Data, models, calibration, evaluation and inspection |
| `api/`, `dashboard/` | The service and the web page |
| `results/` | Every reported number, written by the code |
| [`configs/default.yaml`](configs/default.yaml) | All settings |
| `notebooks/` | Learning notebooks |
| `tests/` | Tests. They need no dataset |
| `docker/`, `.github/` | Images and automatic checks |

## Learning notebooks

The first two use washers drawn in code, so they run without the dataset.

- [`00_opencv_basics`](notebooks/00_opencv_basics.ipynb): find a scratch with classic image
  processing, then see where that approach breaks
- [`01_cv_tasks_overview`](notebooks/01_cv_tasks_overview.ipynb): classification, detection,
  segmentation and anomaly detection on the same part
- [`02_mvtec_eda`](notebooks/02_mvtec_eda.ipynb): a first look at MVTec AD. Committed without
  pictures because of the dataset's licence

Run `make notebooks` to execute the first two again.

## Licence

The code is under the [MIT licence](LICENSE). The
[MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) is under CC BY-NC-SA 4.0
and is not included here. Models trained on it are for non-commercial, research and portfolio use
only.
