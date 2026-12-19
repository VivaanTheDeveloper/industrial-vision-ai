# Benchmark on MVTec AD

Official split, one run, all values in percent. Written by `make benchmark-accuracy`.

| Category | Baseline: image AUROC | PatchCore: image AUROC | PatchCore: pixel AUROC | PatchCore: AUPRO | Memory bank |
|---|---|---|---|---|---|
| bottle | 95.48 | 100.00 | 98.35 | 92.95 | 96 MB |
| cable | 85.04 | 99.66 | 98.57 | 92.89 | 103 MB |
| capsule | 90.63 | 98.05 | 98.73 | 91.18 | 101 MB |
| carpet | 93.34 | 98.88 | 98.83 | 93.52 | 129 MB |
| grid | 57.48 | 97.83 | 97.63 | 89.02 | 121 MB |
| hazelnut | 89.79 | 100.00 | 98.42 | 93.20 | 180 MB |
| leather | 96.20 | 100.00 | 99.07 | 95.92 | 113 MB |
| metal_nut | 74.05 | 99.95 | 98.54 | 92.16 | 101 MB |
| pill | 77.39 | 94.82 | 97.65 | 92.29 | 123 MB |
| screw | 65.98 | 96.86 | 98.85 | 93.92 | 147 MB |
| tile | 96.21 | 98.23 | 95.40 | 79.43 | 106 MB |
| toothbrush | 86.11 | 99.44 | 98.66 | 86.35 | 28 MB |
| transistor | 91.33 | 99.96 | 97.53 | 94.81 | 98 MB |
| wood | 95.70 | 98.95 | 93.78 | 83.39 | 113 MB |
| zipper | 97.56 | 99.40 | 98.26 | 92.60 | 110 MB |
| **Textures** | 87.79 | 98.78 | 96.94 | 88.25 | 116 MB |
| **Objects** | 85.33 | 98.81 | 98.36 | 92.24 | 109 MB |
| **All 15** | 86.15 | 98.80 | 97.88 | 90.91 | 111 MB |

For comparison, the PatchCore paper (arXiv 2106.08265, tables S1 to S3, 10% coreset) reports averages of 99.0 image AUROC, 98.1 pixel AUROC and 93.5 PRO.
