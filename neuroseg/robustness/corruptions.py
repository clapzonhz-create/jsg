"""MRI-specific corruptions for robustness / dataset-shift stress testing.

A model that is only validated on clean, in-distribution data tells you nothing
about how it behaves on a different scanner, a noisier acquisition, or a patient
who moved.  These corruptions simulate those shifts so we can measure graceful
degradation (and check whether MC-dropout uncertainty *rises* as inputs get
harder — the hoped-for safety behavior).

Every corruption takes a preprocessed image tensor ``(C, H, W)`` and an integer
``severity`` in 1..5 and returns a corrupted tensor of the same shape.  Masks
are never corrupted — the ground truth is unchanged; only the input degrades.
The corruptions are physically motivated for MRI:

    gaussian_noise   thermal/electronic noise
    rician_noise     the true noise model of magnitude MRI at low SNR
    bias_field       slow intensity inhomogeneity from B1 field non-uniformity
    motion_blur      patient motion during acquisition
    intensity_shift  cross-scanner / cross-protocol intensity drift (domain shift)
    gamma            non-linear contrast change
    dropout_spike    salt-and-pepper k-space-like artifacts
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import torch

try:
    from scipy.ndimage import gaussian_filter
except Exception:  # pragma: no cover
    gaussian_filter = None


def _as_numpy(x: torch.Tensor):
    return x.detach().cpu().numpy().astype(np.float32)


def _to_tensor(arr: np.ndarray, ref: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float32)).to(ref.device)


def gaussian_noise(image: torch.Tensor, severity: int,
                   rng: np.random.Generator) -> torch.Tensor:
    sigma = [0.05, 0.10, 0.18, 0.28, 0.40][severity - 1]
    arr = _as_numpy(image)
    arr = arr + rng.normal(0, sigma, arr.shape).astype(np.float32)
    return _to_tensor(arr, image)


def rician_noise(image: torch.Tensor, severity: int,
                 rng: np.random.Generator) -> torch.Tensor:
    """Rician noise: magnitude of complex Gaussian-perturbed signal.

    This is the physically correct noise distribution for magnitude MRI and
    differs from additive Gaussian especially in dark regions.
    """
    sigma = [0.05, 0.10, 0.16, 0.24, 0.34][severity - 1]
    arr = _as_numpy(image)
    real = arr + rng.normal(0, sigma, arr.shape).astype(np.float32)
    imag = rng.normal(0, sigma, arr.shape).astype(np.float32)
    return _to_tensor(np.sqrt(real ** 2 + imag ** 2), image)


def bias_field(image: torch.Tensor, severity: int,
               rng: np.random.Generator) -> torch.Tensor:
    """Smooth multiplicative low-frequency intensity inhomogeneity."""
    strength = [0.10, 0.20, 0.35, 0.50, 0.70][severity - 1]
    c, h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Random smooth quadratic field, normalized to [1-strength, 1+strength].
    cy, cx = rng.uniform(0, h), rng.uniform(0, w)
    field = ((yy - cy) ** 2 + (xx - cx) ** 2)
    field = field / field.max()
    field = 1.0 + strength * (field - field.mean())
    arr = _as_numpy(image) * field[None]
    return _to_tensor(arr, image)


def motion_blur(image: torch.Tensor, severity: int,
                rng: np.random.Generator) -> torch.Tensor:
    """Directional blur approximating in-plane patient motion."""
    if gaussian_filter is None:
        raise RuntimeError("scipy required for motion_blur")
    sigma = [0.5, 1.0, 1.8, 2.6, 3.5][severity - 1]
    arr = _as_numpy(image)
    axis = int(rng.integers(1, 3))         # blur along H or W
    sig = [0.0, 0.0, 0.0]
    sig[axis] = sigma
    blurred = gaussian_filter(arr, sigma=(0.0, sig[1], sig[2]))
    return _to_tensor(blurred, image)


def intensity_shift(image: torch.Tensor, severity: int,
                    rng: np.random.Generator) -> torch.Tensor:
    """Global scale+offset per channel — simulates cross-scanner domain shift."""
    mag = [0.05, 0.12, 0.20, 0.30, 0.45][severity - 1]
    arr = _as_numpy(image)
    scale = (1.0 + rng.uniform(-mag, mag, (arr.shape[0], 1, 1))).astype(np.float32)
    offset = rng.uniform(-mag, mag, (arr.shape[0], 1, 1)).astype(np.float32)
    return _to_tensor(arr * scale + offset, image)


def gamma(image: torch.Tensor, severity: int,
          rng: np.random.Generator) -> torch.Tensor:
    """Non-linear contrast change (gamma) applied in a normalized range."""
    g = [1.15, 1.35, 1.6, 2.0, 2.5][severity - 1]
    if rng.random() < 0.5:
        g = 1.0 / g
    arr = _as_numpy(image)
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-6:
        return image
    norm = (arr - lo) / (hi - lo)
    return _to_tensor(np.power(norm, g) * (hi - lo) + lo, image)


def dropout_spike(image: torch.Tensor, severity: int,
                  rng: np.random.Generator) -> torch.Tensor:
    """Random bright/dark spikes (impulse artifacts)."""
    frac = [0.005, 0.01, 0.02, 0.04, 0.08][severity - 1]
    arr = _as_numpy(image)
    mask = rng.random(arr.shape) < frac
    arr = arr.copy()
    arr[mask] = arr.max() * rng.choice([0.0, 1.0])
    return _to_tensor(arr, image)


CORRUPTIONS: Dict[str, Callable] = {
    "gaussian_noise": gaussian_noise,
    "rician_noise": rician_noise,
    "bias_field": bias_field,
    "motion_blur": motion_blur,
    "intensity_shift": intensity_shift,
    "gamma": gamma,
    "dropout_spike": dropout_spike,
}


def apply_corruption(image: torch.Tensor, name: str, severity: int,
                     rng: np.random.Generator | None = None) -> torch.Tensor:
    """Dispatch to a named corruption at a given severity (1..5)."""
    if name not in CORRUPTIONS:
        raise KeyError(f"Unknown corruption {name!r}; "
                       f"choices: {sorted(CORRUPTIONS)}")
    if not 1 <= severity <= 5:
        raise ValueError("severity must be in 1..5")
    rng = rng or np.random.default_rng()
    return CORRUPTIONS[name](image, severity, rng)
