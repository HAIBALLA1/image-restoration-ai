"""Per-image full-reference metrics on RGB float images with data range one."""

import math

import numpy as np
from skimage.metrics import structural_similarity
from torch import Tensor


def image_metrics(prediction: Tensor, target: Tensor) -> dict[str, float]:
    """Measure MSE, PSNR and channel-averaged SSIM on CHW tensors."""
    restored_image = prediction.detach().float().cpu().numpy()
    clean_image = target.detach().float().cpu().numpy()
    if (
        restored_image.shape != clean_image.shape
        or restored_image.ndim != 3
        or min(restored_image.shape[-2:]) < 3
    ):
        raise ValueError("Expected matching CHW images with height and width >= 3")
    difference = restored_image - clean_image
    mse = float(np.mean(np.square(difference), dtype=np.float64))
    # SSIM needs an odd window that fits inside the image.
    window_size = min(7, *restored_image.shape[-2:])
    if window_size % 2 == 0:
        window_size -= 1
    return {
        "mse": mse,
        "psnr": -10 * math.log10(mse) if mse else math.inf,
        "ssim": float(
            structural_similarity(
                restored_image, clean_image, channel_axis=0, data_range=1.0, win_size=window_size
            )
        ),
    }


def summarize(samples: list[dict[str, float]]) -> dict[str, float | None]:
    """Report population spread; undefined spread for mixed finite/infinite values is null."""
    stats = {}
    for name in samples[0]:
        values = np.array([sample[name] for sample in samples])
        if np.isposinf(values).any():
            stats[f"{name}_mean"] = math.inf
            stats[f"{name}_std"] = 0.0 if np.isposinf(values).all() else None
        else:
            stats[f"{name}_mean"] = float(values.mean())
            stats[f"{name}_std"] = float(values.std())
    return stats
