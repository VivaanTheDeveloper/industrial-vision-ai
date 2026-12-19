# Final test

Held-out images, used once. Thresholds and models were fixed and committed before, in [`thresholds.json`](thresholds.json). Written by `make final-test`.

## PatchCore

| Category | Image AUROC | Defects caught | Defects missed | Good parts rejected | Precision | Defective images with a box on the defect |
|---|---|---|---|---|---|---|
| bottle | 100.00 | 32 of 32 (100.0%) | 0 | 0 of 10 (0.0%) | 100.0% | 32 of 32 |
| cable | 99.93 | 47 of 47 (100.0%) | 0 | 1 of 29 (3.4%) | 97.9% | 47 of 47 |
| capsule | 99.26 | 37 of 56 (66.1%) | 19 | 0 of 12 (0.0%) | 100.0% | 41 of 56 |
| carpet | 98.78 | 45 of 47 (95.7%) | 2 | 1 of 14 (7.1%) | 97.8% | 44 of 47 |
| grid | 96.67 | 27 of 30 (90.0%) | 3 | 0 of 11 (0.0%) | 100.0% | 26 of 29 |
| hazelnut | 100.00 | 36 of 36 (100.0%) | 0 | 1 of 20 (5.0%) | 97.3% | 36 of 36 |
| leather | 100.00 | 48 of 48 (100.0%) | 0 | 2 of 16 (12.5%) | 96.0% | 48 of 48 |
| metal_nut | 99.43 | 45 of 48 (93.8%) | 3 | 0 of 11 (0.0%) | 100.0% | 45 of 48 |
| pill | 95.57 | 51 of 73 (69.9%) | 22 | 0 of 13 (0.0%) | 100.0% | 44 of 73 |
| screw | 95.39 | 44 of 61 (72.1%) | 17 | 0 of 21 (0.0%) | 100.0% | 47 of 61 |
| tile | 100.00 | 43 of 43 (100.0%) | 0 | 0 of 17 (0.0%) | 100.0% | 43 of 43 |
| toothbrush | 98.89 | 14 of 15 (93.3%) | 1 | 0 of 6 (0.0%) | 100.0% | 14 of 15 |
| transistor | 100.00 | 20 of 20 (100.0%) | 0 | 3 of 30 (10.0%) | 87.0% | 20 of 20 |
| wood | 100.00 | 31 of 31 (100.0%) | 0 | 2 of 10 (20.0%) | 93.9% | 31 of 31 |
| zipper | 98.98 | 61 of 61 (100.0%) | 0 | 2 of 16 (12.5%) | 96.8% | 61 of 61 |
| **All 15** | | 581 of 648 (89.7%) | 67 | 12 of 236 (5.1%) | | |

Precision depends on how many parts are defective. Here most are, in a factory very few are. With few images, the true values can differ: `final_test.json` gives 95% ranges.

### Missing or misplaced parts

- cable, `missing_cable`: 6 of 6 caught
- cable, `missing_wire`: 5 of 5 caught
- transistor, `misplaced`: 5 of 5 caught

## All models on the same images

Supervised models had to take their thresholds from less suitable good parts. Image AUROC needs no threshold, so it is the fairer comparison.

| Category | Model | Image AUROC | Defects caught | Good parts rejected |
|---|---|---|---|---|
| cable | Brightness and other trivial numbers | 58.84 | 18 of 47 | 10 of 29 |
| cable | A0: nearest good image | 89.80 | 21 of 47 | 1 of 29 |
| cable | A1: PatchCore | 99.93 | 47 of 47 | 1 of 29 |
| cable | S0: logistic regression | 89.44 | 35 of 47 | 1 of 29 |
| cable | S1: fine-tuned ResNet-18 | 96.33 | 43 of 47 | 3 of 29 |
| metal_nut | Brightness and other trivial numbers | 75.95 | 37 of 48 | 6 of 11 |
| metal_nut | A0: nearest good image | 67.23 | 18 of 48 | 0 of 11 |
| metal_nut | A1: PatchCore | 99.43 | 45 of 48 | 0 of 11 |
| metal_nut | S0: logistic regression | 92.99 | 33 of 48 | 0 of 11 |
| metal_nut | S1: fine-tuned ResNet-18 | 100.00 | 48 of 48 | 0 of 11 |
| transistor | Brightness and other trivial numbers | 62.17 | 10 of 20 | 5 of 30 |
| transistor | A0: nearest good image | 93.33 | 11 of 20 | 2 of 30 |
| transistor | A1: PatchCore | 100.00 | 20 of 20 | 3 of 30 |
| transistor | S0: logistic regression | 91.00 | 18 of 20 | 6 of 30 |
| transistor | S1: fine-tuned ResNet-18 | 99.00 | 20 of 20 | 5 of 30 |

## Defect type never seen in training

Average of 3 runs. In brackets: share caught when the type is known.

| Category | Left out | Images | PatchCore caught | S1 caught | PatchCore AUROC | S1 AUROC |
|---|---|---|---|---|---|---|
| cable | bent_wire | 7 | 100% | 100% (100%) | 100.00 | 100.00 |
| cable | cable_swap | 6 | 100% | 39% (50%) | 99.43 | 64.56 |
| cable | cut_inner_insulation | 7 | 100% | 100% (100%) | 100.00 | 100.00 |
| cable | cut_outer_insulation | 5 | 100% | 47% (80%) | 100.00 | 80.69 |
| cable | missing_cable | 6 | 100% | 94% (100%) | 100.00 | 98.47 |
| cable | missing_wire | 5 | 100% | 73% (100%) | 100.00 | 81.15 |
| cable | poke_insulation | 5 | 100% | 53% (100%) | 100.00 | 80.46 |
| metal_nut | bent | 13 | 92% | 82% (100%) | 99.30 | 95.10 |
| metal_nut | color | 11 | 91% | 73% (100%) | 99.17 | 95.32 |
| metal_nut | flip | 12 | 100% | 100% (100%) | 100.00 | 100.00 |
| metal_nut | scratch | 12 | 92% | 100% (100%) | 99.24 | 100.00 |
| transistor | bent_lead | 5 | 100% | 53% (100%) | 100.00 | 89.33 |
| transistor | cut_lead | 5 | 100% | 60% (100%) | 100.00 | 94.00 |
| transistor | damaged_case | 5 | 100% | 60% (100%) | 100.00 | 85.33 |
| transistor | misplaced | 5 | 100% | 100% (100%) | 100.00 | 99.78 |
| **Average** | | | 98% | 76% (95%) | 99.81 | 90.95 |

## Naming the defect type (S2)

metal_nut: 36 of 48 right.
