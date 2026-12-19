# PatchCore and supervised models

Written by `make compare-supervised`. Not comparable with published results, because the supervised models learn from part of MVTec's test set. Calibration images only, so these are not the final numbers.

## All defect types known

Five folds. Every image is judged by a model that did not learn from it.

| Category | Model | Image AUROC | Defects caught | Good parts rejected |
|---|---|---|---|---|
| cable | Brightness and other trivial numbers | 60.00 | 16 of 45 | 8 of 29 |
| cable | A0: nearest good image | 81.00 | 27 of 45 | 2 of 29 |
| cable | A1: PatchCore | 99.54 | 44 of 45 | 1 of 29 |
| cable | S0: logistic regression | 88.97 | 29 of 45 | 2 of 29 |
| cable | S1: fine-tuned ResNet-18 | 97.70 | 42 of 45 | 1 of 29 |
| metal_nut | Brightness and other trivial numbers | 77.17 | 41 of 45 | 6 of 11 |
| metal_nut | A0: nearest good image | 74.14 | 16 of 45 | 1 of 11 |
| metal_nut | A1: PatchCore | 99.39 | 45 of 45 | 1 of 11 |
| metal_nut | S0: logistic regression | 95.96 | 37 of 45 | 1 of 11 |
| metal_nut | S1: fine-tuned ResNet-18 | 100.00 | 45 of 45 | 0 of 11 |
| transistor | Brightness and other trivial numbers | 65.50 | 5 of 20 | 1 of 30 |
| transistor | A0: nearest good image | 89.67 | 15 of 20 | 4 of 30 |
| transistor | A1: PatchCore | 100.00 | 20 of 20 | 9 of 30 |
| transistor | S0: logistic regression | 89.17 | 18 of 20 | 7 of 30 |
| transistor | S1: fine-tuned ResNet-18 | 98.00 | 20 of 20 | 7 of 30 |

## Defect type never seen in training

Share of the images caught, average of 3 runs. In brackets: the same images when their type is known. PatchCore never learns from defects, so it has one value.

| Category | Left out | Images | PatchCore | S0 | S1 |
|---|---|---|---|---|---|
| cable | bent_wire | 6 | 100% | 83% (83%) | 100% (100%) |
| cable | cable_swap | 6 | 100% | 0% (33%) | 44% (83%) |
| cable | combined \* | 5 | 100% | 80% (100%) | 100% (100%) |
| cable | cut_inner_insulation | 7 | 100% | 38% (71%) | 100% (100%) |
| cable | cut_outer_insulation | 5 | 100% | 27% (60%) | 53% (100%) |
| cable | missing_cable | 6 | 100% | 78% (100%) | 100% (100%) |
| cable | missing_wire | 5 | 100% | 0% (40%) | 93% (100%) |
| cable | poke_insulation | 5 | 80% | 0% (20%) | 27% (60%) |
| metal_nut | bent | 12 | 100% | 61% (83%) | 100% (100%) |
| metal_nut | color | 11 | 100% | 36% (73%) | 88% (100%) |
| metal_nut | flip | 11 | 100% | 100% (100%) | 100% (100%) |
| metal_nut | scratch | 11 | 100% | 58% (73%) | 91% (100%) |
| transistor | bent_lead | 5 | 100% | 67% (80%) | 60% (100%) |
| transistor | cut_lead | 5 | 100% | 87% (100%) | 93% (100%) |
| transistor | damaged_case | 5 | 100% | 60% (80%) | 67% (100%) |
| transistor | misplaced | 5 | 100% | 80% (100%) | 100% (100%) |
| **Average** | without combined | | 99% | 52% (73%) | 81% (96%) |

Without a threshold, unseen types against good parts, average image AUROC: PatchCore 99.55, S0 78.64, S1 91.21.

\* `combined` mixes types that are in training, so it is not really unseen.

## Naming the defect type (S2)

- metal_nut, on frozen features: 33 of 45 right
- metal_nut, fine-tuned: 37 of 45 right
