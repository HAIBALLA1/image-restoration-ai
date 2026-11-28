"""Per-image full-reference metrics on RGB float images with data range one."""

import math

import numpy as np
from skimage.metrics import structural_similarity
from torch import Tensor


def image_metrics(prediction: Tensor, target: Tensor) -> dict[str, float]:
    """Measure MSE, PSNR and channel-averaged SSIM on CHW tensors."""
    a = prediction.detach().float().cpu().numpy()
    b = target.detach().float().cpu().numpy()
    if a.shape != b.shape or a.ndim != 3 or min(a.shape[-2:]) < 3:
        raise ValueError("Expected matching CHW images with height and width >= 3")
    mse = float(np.mean(np.square(a - b), dtype=np.float64))
    limit = min(7, *a.shape[-2:])
    return {
        "mse": mse,
        "psnr": -10 * math.log10(mse) if mse else math.inf,
        "ssim": float(
            structural_similarity(
                a, b, channel_axis=0, data_range=1.0, win_size=limit if limit % 2 else limit - 1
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
