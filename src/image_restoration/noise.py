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
        # Use one random number for all color channels of a pixel.
        pixel_draws = rng.random((*clean.shape[:2], 1))
        black_pixels = pixel_draws < intensity / 2
        white_pixels = (pixel_draws >= intensity / 2) & (pixel_draws < intensity)
        noisy = np.where(black_pixels, 0, clean)
        noisy = np.where(white_pixels, 1, noisy)
    else:
        # Sample photon counts, then return them to the [0, 1] scale.
        peak_count = max(intensity, 1e-6) ** -2
        photon_counts = rng.poisson(clean.astype(np.float64) * peak_count)
        noisy = photon_counts / peak_count
    return np.clip(noisy, 0, 1).astype(np.float32)
