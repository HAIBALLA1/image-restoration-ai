# Image Restoration AI — Deep Learning and Classical Computer Vision

A reproducible RGB image denoising benchmark that compares a convolutional autoencoder,
a compact U-Net and four OpenCV filters on paired corruptions.

## Visual Results

![CIFAR-10 ground truth, noisy inputs, classical restorations and neural reconstructions](assets/examples/comparison.png)

Both networks were trained at Gaussian σ = 0.15. The first two rows use predetermined
test positions and the last row shows a low-PSNR case. Each caption reports per-image PSNR and SSIM.

## Overview

The project measures how much restoration quality each method recovers on the same held-out
inputs and what it costs at inference time. The reference experiment trains both networks on
6,000 CIFAR-10 images, selects checkpoints on 500 validation images and benchmarks 400 images from
the official test partition. Seven Gaussian, impulse and Poisson conditions test sensitivity to
noise type and intensity.

## Key Features

- Paired RGB loading from CIFAR-10, local image folders or a generated corpus.
- Reproducible corruptions, validation-only model and filter selection, and resumable training.
- Paired quality and latency measurement with CSV, JSON, Markdown and figure exports.
- Checkpoint-driven CPU or CUDA inference for an image or folder.
- Hydra configuration, optional MLflow tracking, a CPU container and CI smoke tests.

## Problem Formulation

Given clean RGB image $x$ and degradation $D_{\eta}$, the observation is
$y = D_{\eta}(x)$. The Gaussian case is $y = \mathrm{clip}(x + \epsilon, 0, 1)$,
where $\epsilon \sim \mathcal{N}(0,\sigma^2 I)$. A model $f_\theta$ estimates $x$ by
minimizing $\frac{1}{N}\sum_i \lVert f_\theta(y_i)-x_i \rVert_2^2$ per pixel.
The pipeline also supports the mean absolute error objective.

## Dataset and Data Pipeline

The official CIFAR-10 training partition supplies train and validation images after exact
deduplication. Official test images remain held out. Folder datasets use a seeded split of
unique decoded images. OpenCV decodes to RGB and optionally resizes. A training-only horizontal
flip precedes degradation, keeping both views spatially aligned. Each sample is an RGB float32
pair with shape `3×H×W` and range `[0,1]`. See [data preparation and licenses](docs/DATASET.md).

## Model Architectures

```mermaid
flowchart TD
    X["RGB input · pad to multiple of 4"]
    X --> A1["DAE: Conv blocks · pool ×2"]
    A1 --> A2["64-channel latent · H/4 × W/4"]
    A2 --> A3["Transposed convolution ×2"]
    X --> U1["U-Net: 32 channels · H × W"]
    U1 --> U2["64 channels · H/2 × W/2"]
    U2 --> U3["128-channel bridge · H/4 × W/4"]
    U3 --> U4["Upsample · concatenate"]
    U2 --> U4
    U4 --> U5["Upsample · concatenate"]
    U1 --> U5
    A3 --> Y["RGB reconstruction · sigmoid and crop"]
    U5 --> Y
```

The autoencoder retains the original convolution, pooling and transposed-convolution stages.
U-Net adds spatial skips at both resolutions. Baselines use Gaussian blur, median filtering,
bilateral filtering and color Non-Local Means. See [architecture details](docs/ARCHITECTURE.md).

## Training Methodology

The reference experiment uses Adam, MSE, initial learning rate 0.001, batches of 32, six epochs
and StepLR with a factor of 0.5 after epoch four. The trainer selects the lowest validation loss,
supports early stopping and writes versioned best and last checkpoints. The latter restores
optimizer, scheduler and scaler state. Training uses AMP on CUDA when enabled. Hydra captures
the run configuration and MLflow can record metrics, figures and checkpoints.

## Evaluation Protocol

MSE averages squared RGB pixel errors. PSNR uses $-10\log_{10}(\mathrm{MSE})$ with unit
peak. SSIM uses data range 1 and averages the RGB channels. Means and population standard
deviations are computed over images. Each method sees the same noisy tensor. Baseline parameters
are selected on validation for each condition. Batch-one latency includes device transfers,
uses three warm-up calls and excludes decoding, noise and metrics. See the [protocol](docs/EXPERIMENTS.md).

## Quantitative Results

Gaussian σ = 0.15 on 400 held-out images. The benchmark ran on a 13th-generation Intel Core i7-1355U with four threads. Values are per-image means.

| Method | MSE ↓ | PSNR (dB) ↑ | SSIM ↑ | ms/image ↓ | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noisy Input | 0.01998 | 17.01 | 0.5367 | 0.003 | 0 |
| Gaussian Filter | 0.00589 | 22.65 | 0.7435 | 0.180 | 0 |
| Median Filter | 0.00691 | 21.71 | 0.6980 | 0.137 | 0 |
| Bilateral Filter | 0.00891 | 20.53 | 0.6690 | 0.263 | 0 |
| Non-Local Means | 0.01146 | 19.68 | 0.6572 | 11.050 | 0 |
| Autoencoder | 0.00538 | 23.07 | 0.7702 | 3.628 | 42,115 |
| U-Net | **0.00285** | **25.64** | **0.8586** | 9.036 | 467,875 |

U-Net achieved the highest mean PSNR at this condition (25.64 dB). The autoencoder improved PSNR by 6.06 dB over the noisy input and U-Net by 8.63 dB.

[Benchmark figure](assets/figures/benchmark.png) · [Full Markdown table](results/cifar10-cpu/benchmark.md) · [CSV](results/cifar10-cpu/benchmark.csv) · [JSON with configuration and spread](results/cifar10-cpu/benchmark.json)

## Qualitative Results

The comparison includes texture and edge detail alongside the low-PSNR case.
The maps show mean absolute RGB error on a fixed scale across methods.
On test image 211, the autoencoder softens the thin edges and reaches 17.81 dB and
0.506 SSIM. The Gaussian filter reaches 21.87 dB and U-Net reaches 0.728 SSIM on
the same input.

![Absolute error for noisy input and the three displayed restoration methods](assets/examples/error_maps.png)

## Robustness Analysis

The reference Gaussian σ = 0.15 matches training. Other intensities, impulse noise and Poisson
noise are unseen corruption conditions for both neural networks. The classical filters are tuned
on validation separately at each condition. The condition labels and spread estimates are recorded
in the machine-readable report.

![PSNR, SSIM and MSE across the three noise families](assets/figures/robustness.png)

- Autoencoder reached 23.72, 23.07 and 21.53 dB at Gaussian σ = 0.05, 0.15 and 0.25, respectively. At impulse probability 0.15 it reached 19.48 dB.
- U-Net reached 26.84, 25.64 and 21.33 dB at Gaussian σ = 0.05, 0.15 and 0.25, respectively. At impulse probability 0.15 it reached 17.15 dB.

The median filter reached 24.70 dB at impulse probability 0.15, ahead of both Gaussian-trained networks.

At σ = 0.15, U-Net reached 26.79 dB on the low-texture tercile and 24.54 dB on the high-texture tercile, ranked by adjacent-pixel differences in the clean images.

## Training Curves

[Autoencoder curves](assets/figures/training-dae.png) ·
[U-Net curves](assets/figures/training-unet.png) ·
[Autoencoder history](results/cifar10-cpu/training-dae.json) ·
[U-Net history](results/cifar10-cpu/training-unet.json)

## Software Architecture

`src/image_restoration/` contains data, noise, models, OpenCV filters, training, metrics,
benchmarking, plotting and inference. Packaged Hydra YAML groups define the data and model
choices. `tests/` covers numerical conventions and the CPU end-to-end workflow.
The [initial audit](docs/AUDIT.md) records the migration from the original project.

## MLOps and Reproducibility

Hydra saves per-job overrides. The benchmark JSON records resolved configurations, device
information, library versions and checkpoint hashes. The pip-installable package exposes
four CLI commands. Pytest checks resume equivalence and generates a small report in CI.
GitHub Actions builds the wheel and runs the smoke test in Docker as a non-root user.

## Installation

Use Python 3.11 in a virtual environment. These commands install the CPU build used for validation.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[cifar,tracking,dev]'
```

For CUDA, install matching PyTorch and torchvision wheels for your environment before
installing the project. See the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Quick Start

Train and evaluate with generated images. Outputs include real predictions from this short run.

```bash
restore-train device=cpu training.epochs=2 output=checkpoints/demo/dae
restore-train device=cpu model=unet training.epochs=2 output=checkpoints/demo/unet

restore-evaluate device=cpu benchmark.dae=checkpoints/demo/dae/best.pt \
  benchmark.output=results/local/evaluation

restore-benchmark device=cpu benchmark.dae=checkpoints/demo/dae/best.pt \
  benchmark.unet=checkpoints/demo/unet/best.pt benchmark.output=results/local/benchmark

restore-infer checkpoints/demo/dae/best.pt \
  results/local/benchmark/assets/examples/noisy_input.png results/local/inference \
  --device cpu --model dae --compare
```

Training plots are saved with the checkpoints. Benchmark and robustness figures go to
`<benchmark.output>/assets/figures/`, and visual comparisons go to
`<benchmark.output>/assets/examples/`. Set `benchmark.assets=assets` to place the figures
in the repository's presentation directories.

Reproduce the CIFAR-10 reference experiment with the official torchvision download.

```bash
python -c 'from torchvision.datasets import CIFAR10; CIFAR10("data", download=True)'

for model in dae unet; do
  restore-train data=cifar10 model="$model" \
    data.train_limit=6000 data.validation_limit=500 data.test_limit=400 \
    device=cpu cpu_threads=4 training.epochs=6 training.step_size=4 \
    training.batch_size=32 experiment=cifar10-cpu tracking.enabled=true
done

restore-benchmark data=cifar10 data.train_limit=6000 data.validation_limit=500 \
  data.test_limit=400 device=cpu cpu_threads=4 experiment=cifar10-cpu \
  tracking.enabled=true benchmark.output=results/cifar10-cpu benchmark.assets=assets

cp checkpoints/dae/training.png assets/figures/training-dae.png
cp checkpoints/unet/training.png assets/figures/training-unet.png
cp checkpoints/dae/history.json results/cifar10-cpu/training-dae.json
cp checkpoints/unet/history.json results/cifar10-cpu/training-unet.json
```

After training, pass `training.resume=<output>/last.pt` with the original settings and
a higher `training.epochs`. The inference command accepts a folder in place of a file.

## Experiment Tracking

Enable tracking with `tracking.enabled=true`. The default backend is a local SQLite database.
Override the backend through `tracking.uri` or `MLFLOW_TRACKING_URI`.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open the [local MLflow UI](http://127.0.0.1:5000).

## Docker

```bash
docker build --build-arg INSTALL_EXTRAS=cifar,tracking,dev -t image-restoration-ai .
docker run --rm image-restoration-ai pytest -p no:cacheprovider -m smoke

mkdir -p checkpoints results/local
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/app/data:ro" -v "$PWD/checkpoints:/app/checkpoints" \
  -v "$PWD/results:/app/results" image-restoration-ai \
  restore-train data=cifar10 device=cpu training.epochs=1 data.train_limit=128 \
  data.validation_limit=32 output=checkpoints/docker-probe hydra.run.dir=results/local/docker-hydra
```

The mounted CIFAR-10 directory must already contain the extracted data. Substitute
`restore-evaluate`, `restore-benchmark` or `restore-infer` and use container paths for input
files and outputs. Docker includes CPU wheels and excludes datasets and checkpoints.

## Testing and Code Quality

```bash
make check
make test
make smoke
make build
```

## Limitations and Future Work

The reported experiment uses synthetic corruptions on 32×32 thumbnails, one training seed,
a limited training budget and 400 test images. Larger images introduce different texture and
context statistics. Near-duplicate scenes can survive exact deduplication. The latency
measurement is specific to this CPU, thread count and image size. A natural-image training
experiment with DIV2K and held-out CBSD68, repeated seeds and real camera noise would test
generalization beyond this protocol.

## References

- Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
- Ronneberger, Fischer and Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*. [Paper](https://arxiv.org/abs/1505.04597)
- Wang et al., *Image Quality Assessment: From Error Visibility to Structural Similarity*. [Paper](https://doi.org/10.1109/TIP.2003.819861)
- OpenCV documentation. [Image denoising](https://docs.opencv.org/4.x/d5/d69/tutorial_py_non_local_means.html)

## Author

El Varougou Haiballa

Computer Science Engineer | Deep Learning | Computer Vision | Machine Learning

[GitHub](https://github.com/HAIBALLA1)
