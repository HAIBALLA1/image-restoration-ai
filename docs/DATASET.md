# Data

## CIFAR-10

The optional `cifar` extra supplies torchvision. Use `data=cifar10 data.download=true`
to cache the original 32×32 images. The loader uses the official test split and draws
validation from the official training partition. Exact duplicate RGB arrays from test are
excluded from the official training pool, which is also deduplicated before splitting.
The test partition is loaded during training solely for exact-duplicate detection.
Different encodings of the same scene and near-duplicates can still cross source splits.

The original release is maintained by Alex Krizhevsky. Consult the [CIFAR data page](https://www.cs.toronto.edu/~kriz/cifar.html)
and the original sources before redistribution. Dataset archives and extracted batches are stored
outside version control.

## Local and synthetic datasets

Use `data=folder data.root=/path/to/images` for RGB PNG, JPEG, BMP, TIFF or WebP files.
The loader decodes with OpenCV, converts BGR to RGB, and removes exact decoded duplicates before
a seeded image-level split. Set `data.size=128` for square resizing or keep native dimensions
with batch size one. Group related scenes upstream if the corpus contains crops, bursts or
near-duplicates. Train-only horizontal flips occur before generating noise.

The default `data=synthetic` generates geometric color fields, edges and periodic textures
in memory. It supports download-free tests and exercises the same API. Images and noise use
independent seeds. The per-sample noise seed combines global seed, split, epoch and source index.
Evaluation keeps epoch fixed.

Decoded images are RGB HWC uint8. Normalization divides by 255 and converts to contiguous
RGB CHW float32, with noisy and clean values in [0,1]. Constant-size batches are BCHW.
Gaussian intensity is sigma in normalized pixel units. Salt-and-pepper intensity is the probability
of replacing a whole pixel by black or white with equal probability. Poisson intensity is
the reciprocal square root of the peak count. Zero intensity copies the clean image.

For an external natural-image experiment, consider training on DIV2K and evaluating on CBSD68.
Obtain the datasets from their publishers, check the applicable terms and keep the external benchmark
isolated from training and validation. The published CIFAR-10 run uses neither collection.
