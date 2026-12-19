# Model card: PatchCore for visual inspection

Version 1.0, December 2026. The models are not in this repository. `make train` and `make export`
rebuild them from the dataset.

## What it is

| | |
|---|---|
| Method | PatchCore (Roth et al., CVPR 2022), own implementation in [`patchcore.py`](../src/vision/models/patchcore.py) |
| Network | WideResNet-50-2 with ImageNet weights, not trained further. Layers 2 and 3 |
| Memory bank | 10% of the good patches, chosen by greedy coreset. One bank per product |
| Input | One photo, resized to 256 and cropped to 224 x 224 pixels |
| Output | A score, accept or reject, a heatmap and boxes |
| Runs with | ONNX Runtime on the CPU, or PyTorch |

For `metal_nut`, a second model (a fine-tuned ResNet-18) suggests a defect type for rejected parts.

## Intended use

Research, learning and portfolio demonstrations.

**Not allowed or not suitable:**

- **Commercial use.** The models are built from MVTec AD, which is under CC BY-NC-SA 4.0.
- **Deciding about real products without a person.** In the final test, about one defect in ten was accepted.
- **Objects it was not built for.** It calls everything unfamiliar a defect, including another product.
- **Naming defects.** PatchCore only says that something is unusual, and where.

## Data

MVTec AD: 5,354 photos of 15 products. The training photos are all good.

| Part | Images | Used for |
|---|---|---|
| Fit | 3,090 good | Memory banks |
| Validation | 539 good | Checks, and thresholds of the supervised models |
| Calibration | 841 | Thresholds. PatchCore uses only the good ones |
| Held out | 884 | Final test, once |

No image is in two parts, which a test checks by file hash. Photos that seem to show the same part
stay together.

## Results

**Final test.** The thresholds aim to reject at most 5% of good parts.

| | Result | 95% range |
|---|---|---|
| Defects caught | 581 of 648 (89.7%) | 87.1 to 91.8% |
| Good parts rejected | 12 of 236 (5.1%) | 2.9 to 8.7% |

**Standard benchmark,** average of 15 categories: image AUROC 98.80, pixel AUROC 97.88, AUPRO 90.91.
The banks for it use all good training photos, so they are not the same as in the final test.

Sources: [final test](../results/final_test.md), [benchmark](../results/benchmark.md),
[speed](../results/speed.md), [localisation](../results/localisation.md)

## Known weaknesses

- **Some products are much harder.** Defects caught: `capsule` 37 of 56, `pill` 51 of 73, `screw` 44 of
  61. All other products: 449 of 458.
- **Few good parts for calibration.** Between 6 and 30 per product. One unusual good part can set the
  threshold, as probably happened in `capsule`: its AUROC is 99.26, but a third of the defects pass.
- **The 5% target holds on average, not per product.** In `wood`, 2 of 10 good parts were rejected, in
  `leather` and `zipper` 2 of 16.
- **Conditions must stay the same.** New light, a new camera position or a new background can look like a
  defect. This was not measured.
- **Photo sessions differ in the dataset.** In `screw`, background brightness alone separates good from
  defective test photos. Results for it should be read with care.
- **Defects outside the crop are invisible.** This affects one of the 1,258 defective images completely.
- **Boxes show the place, not the outline.** They are often larger than the defect.
- **The suggested type is often wrong:** 36 of 48 were right in the final test.
- **Speed depends on the bank.** On the test laptop's CPU, one part of `cable` takes 239.5 ms (p50). Larger
  banks take longer.

## Before using the method on a real line

1. Take new photos of your own product, with fixed light and camera.
2. Calibrate with far more good parts than here, from different days and batches.
3. Choose the threshold from the cost of a missed defect and of a rejected good part.
4. Test on new parts, and watch the reject rate during operation.
