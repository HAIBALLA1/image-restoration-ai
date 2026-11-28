"""Synthetic degradations in normalized RGB pixel space."""

import numpy as np
from numpy.typing import NDArray


def degrade(
    clean: NDArray[np.float32], kind: str, intensity: float, rng: np.random.Generator
) -> NDArray[np.float32]:
    """Apply Gaussian sigma, impulse probability, or Poisson inverse-sqrt peak."""
    if kind not in {"gaussian", "salt_pepper", "poisson"}:
        raise ValueError(f"Unknown noise type: {kind}")
    if not 0 <= intensity <= 1:
        raise ValueError("Noise intensity must be in [0, 1]")
    if intensity == 0:
        return clean.copy()
    if kind == "gaussian":
        noisy = clean + rng.normal(0, intensity, clean.shape)
    elif kind == "salt_pepper":
        draws = rng.random((*clean.shape[:2], 1))
        noisy = np.where(draws < intensity / 2, 0, np.where(draws < intensity, 1, clean))
    else:
        peak = max(intensity, 1e-6) ** -2
        noisy = rng.poisson(clean.astype(np.float64) * peak) / peak
    return np.clip(noisy, 0, 1).astype(np.float32)
