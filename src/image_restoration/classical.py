"""OpenCV denoising baselines on RGB CHW CPU tensors."""

import cv2
import numpy as np
from torch import Tensor

from image_restoration.data import to_tensor


def restore_classical(image: Tensor, name: str, **parameters: int | float) -> Tensor:
    rgb = np.ascontiguousarray(image.permute(1, 2, 0).numpy())
    if name == "gaussian":
        size = int(parameters.pop("ksize", 3))
        result = cv2.GaussianBlur(rgb, (size, size), **{"sigmaX": 0.8, **parameters})
    elif name == "bilateral":
        result = cv2.bilateralFilter(
            rgb, **{"d": 5, "sigmaColor": 0.15, "sigmaSpace": 3, **parameters}
        )
    elif name in {"median", "nlm"}:
        quantized = np.rint(rgb * 255).astype(np.uint8)
        if name == "median":
            filtered = cv2.medianBlur(quantized, **{"ksize": 3, **parameters})
        else:
            bgr = cv2.cvtColor(quantized, cv2.COLOR_RGB2BGR)
            filtered = cv2.fastNlMeansDenoisingColored(bgr, **{"h": 8, "hColor": 8, **parameters})
            filtered = cv2.cvtColor(filtered, cv2.COLOR_BGR2RGB)
        result = filtered.astype(np.float32) / 255
    else:
        raise ValueError(f"Unknown filter: {name}")
    return to_tensor(np.clip(result, 0, 1))
