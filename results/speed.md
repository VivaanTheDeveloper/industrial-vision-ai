# Speed

Written by `make benchmark`. One image at a time, 100 images of `cable`, all times in milliseconds. Image size 224 x 224, memory bank 14974 patches (88 MB).

CPU: 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz, 12 logical cores. GPU: NVIDIA GeForce RTX 2050.

| Runs with | p50 | p95 | FPS | Preprocessing | Network | Search | Postprocessing |
|---|---|---|---|---|---|---|---|
| PyTorch, GPU | 62.5 | 69.3 | 15.9 | 5.7 | 10.2 | 44.7 | 1.5 |
| PyTorch, CPU | 316.3 | 341.4 | 3.2 | 6.3 | 94.2 | 213.8 | 2.0 |
| ONNX Runtime, CPU | 239.5 | 261.1 | 4.2 | 7.9 | 65.1 | 165.8 | 1.0 |

## Smaller memory banks (ONNX Runtime, CPU)

Speed only. The final test used 10%. Its results do not apply to the other sizes.

| Share of patches kept | p50 | p95 | FPS | Preprocessing | Network | Search | Postprocessing |
|---|---|---|---|---|---|---|---|
| 1.0% | 93.8 | 122.9 | 10.4 | 9.6 | 65.5 | 17.3 | 1.4 |
| 2.5% | 118.5 | 126.6 | 8.7 | 9.0 | 64.1 | 44.0 | 1.3 |
| 5.0% | 154.2 | 173.2 | 6.5 | 7.9 | 63.1 | 84.4 | 1.2 |
| 10.0% | 234.3 | 256.3 | 4.3 | 7.1 | 63.8 | 164.4 | 1.0 |
