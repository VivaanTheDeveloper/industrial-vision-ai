# Data

This folder is ignored by git, except for this file.

## Get the dataset

1. Open the [MVTec AD page](https://www.mvtec.com/company/research/datasets/mvtec-ad), fill in the
   form and download the whole dataset (`mvtec_anomaly_detection.tar.xz`, 4.9 GB).
2. Put the file in `data/raw/`, without unpacking it.
3. Run `make data`. It checks the archive, unpacks it to `data/mvtec_ad/`, writes
   `data/manifest.csv`, and checks the dataset.

You need about 10 GB of free disk space. The findings are in
[`results/data_report.json`](../results/data_report.json).

## Licence

MVTec AD is copyright 2019 MVTec Software GmbH, under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): no commercial use. Its images,
and pictures made from them, are never committed here. Models trained on it are for non-commercial,
research and portfolio use only.

> Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger: "A Comprehensive Real-World
> Dataset for Unsupervised Anomaly Detection", CVPR 2019.

## What is in it

5,354 images in 15 categories. The 3,629 training images are all good. The 1,725 test images are good
or defective, and each defective one has a pixel mask.

## Manifest columns

| Column | Meaning |
|---|---|
| `path` | Image file, relative to `data/mvtec_ad/` |
| `category` | Type of part, such as `screw` |
| `split` | MVTec's own `train` or `test`. Our calibration and held-out parts are split later |
| `label` | `good` or `defect` |
| `defect_type` | MVTec's name for the defect, or `good` |
| `mask_path` | Mask of the defect, or empty for good images |
| `sha256` | Hash of the file, used to prove that no image is in two splits |
| `width`, `height` | Size in pixels |
| `channels` | 1 for grayscale, 3 for colour |

## Worth knowing

- `grid`, `screw` and `zipper` are grayscale.
- In `transistor`, only 2 of the 10 `misplaced` images have no transistor. The clear missing-part
  examples are `missing_cable` (12) and `missing_wire` (10) in `cable`.
- Resizing to 256 and cropping to 224 removes more than half of the defect in 7 of the 1,258 defective
  images, and all of it in one (`grid/test/glue/008.png`).
