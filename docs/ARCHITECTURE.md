# Architecture

The installable `image_restoration` package contains four command entry points. Hydra
configuration is distributed inside the wheel. `data.py` owns decoding, preprocessing and
split construction. `noise.py` produces the paired degradations. `models.py` defines the neural
networks, and `classical.py` adapts OpenCV filters to the same tensor contract. `train.py`
selects checkpoints on validation. `benchmark.py` measures paired held-out quality and cost.
`inference.py` reads a self-describing checkpoint before decoding inputs. `runtime.py` centralizes
device selection, tracking and checkpoint IO.

Input and output are RGB `float32` BCHW tensors in [0, 1], with three channels. Both networks
replicate-pad on the bottom and right to a multiple of four with minimum padded dimensions of eight.
They crop outputs back to the original shape. Training uses configurable base widths `c1` and
`c2`, with batch normalization and ReLU in convolution blocks and sigmoid on the reconstruction.

| Architecture | Trainable parameters | Features at 32×32 | Strength and limitation |
| --- | ---: | --- | --- |
| Autoencoder | 42,115 | `c1×32×32 → c1×16×16 → c2×16×16 → c2×8×8 → c1×16×16 → c1×32×32 → 3×32×32` | Compact bottleneck and inexpensive forward pass. Spatial compression can blur fine details. |
| U-Net | 467,875 | `c1×32×32 → c2×16×16 → 2c2×8×8 → c2×16×16 → c1×32×32 → 3×32×32` | Spatial skips preserve detail. Concatenation and the wider bridge increase compute and activation memory. |

The counts above use the default widths (32 and 64). Batch-one CPU latency is reported with the benchmark. Latency changes
with resolution, thread count and device. The benchmark does not profile peak activation memory.

Best checkpoints hold the model specification, weights and resolved config. Last checkpoints also
hold the optimizer, scheduler, scaler, validation-selection state and history. Each file is
atomically replaced. Use a separate output path for each concurrent training run. Legacy weights
were trained on standardized CIFAR-10 with a linear reconstruction head and require retraining
for this pipeline.
