# Experiment protocol

For the reported CPU experiment, both neural models train on the same seeded CIFAR-10 subset
with 6,000 training images, 500 validation images and 400 official test images. The seed is
42. Each model trains for six epochs at Gaussian sigma 0.15 with Adam, MSE, batches of 32 and
an initial learning rate of 0.001. StepLR applies a factor of 0.5 after epoch four. The epoch
with minimum validation MSE supplies the test checkpoint.

Both models selected epoch six. MLflow recorded 138.0 seconds for autoencoder
training and 581.9 seconds for U-Net training, including per-epoch validation
and checkpoint writes.

For each corruption condition, each OpenCV filter selects its parameters independently by
minimum MSE on the paired validation images. This gives classical filters access to the
corruption condition at selection time. Neural weights remain fixed. Treat off-training
conditions as a comparison against condition-tuned classical filters. Neither checkpoint
selection nor filter selection uses test scores.

The reported metrics are per-image MSE over RGB values, PSNR with peak 1 and channel-averaged
SSIM with data range 1. SSIM uses scikit-image's uniform window, normally 7×7, and an odd
smaller window for images below seven pixels. The report records arithmetic means and
population standard deviations. Perfect predictions have infinite PSNR. JSON represents
that value as the string `"Infinity"` and uses `null` for undefined dispersion.

Each method receives the same noisy tensor for an image and condition. Timing uses
three untimed runs on the first test input per method, then measures batch-one wall-clock
latency. Model measurements include host-to-device and device-to-host copies, with the CPU
return synchronizing CUDA. Decoding, degradation and metric computation are outside the timer.
The identity baseline measures callable overhead. Hardware, software versions, checkpoint
digests and resolved configs are in the JSON report.

The example figure includes two predetermined test indices and the remaining test image with
lowest neural PSNR. The classical method in the figure is selected by validation MSE. Error
maps use mean absolute RGB error on one fixed scale.

Per-epoch sampling and shuffle order are seeded independently of validation. Changing
hardware, thread count, mixed precision, backend or library versions can change results.
No GPU results are included in the reported CPU experiment.

Texture analysis ranks clean test images by mean absolute adjacent RGB differences
(averaging horizontal and vertical directions). The low and high terciles are reported
separately in the JSON. This post-evaluation grouping describes image content and is
independent of model predictions and filter selection.
