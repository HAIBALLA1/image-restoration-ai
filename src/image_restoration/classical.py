"""OpenCV denoising baselines on RGB CHW CPU tensors."""

import cv2
import numpy as np
from torch import Tensor

from image_restoration.data import to_tensor


def restore_classical(image: Tensor, name: str, **parameters: int | float) -> Tensor:
    rgb_image = np.ascontiguousarray(image.permute(1, 2, 0).numpy())
    if name == "gaussian":
        kernel_size = int(parameters.pop("ksize", 3))
        filtered_image = cv2.GaussianBlur(
            rgb_image, (kernel_size, kernel_size), **{"sigmaX": 0.8, **parameters}
        )
    elif name == "bilateral":
        filtered_image = cv2.bilateralFilter(
            rgb_image, **{"d": 5, "sigmaColor": 0.15, "sigmaSpace": 3, **parameters}
        )
    elif name in {"median", "nlm"}:
        # These filter calls use 8-bit pixels. Convert back to floats afterward.
        image_uint8 = np.rint(rgb_image * 255).astype(np.uint8)
        if name == "median":
            filtered_uint8 = cv2.medianBlur(image_uint8, **{"ksize": 3, **parameters})
        else:
            bgr_image = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)
            filtered_uint8 = cv2.fastNlMeansDenoisingColored(
                bgr_image, **{"h": 8, "hColor": 8, **parameters}
            )
            filtered_uint8 = cv2.cvtColor(filtered_uint8, cv2.COLOR_BGR2RGB)
        filtered_image = filtered_uint8.astype(np.float32) / 255
    else:
        raise ValueError(f"Unknown filter: {name}")
    return to_tensor(np.clip(filtered_image, 0, 1))
