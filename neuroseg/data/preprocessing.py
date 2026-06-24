"""MRI preprocessing primitives.

These functions operate on plain NumPy arrays so they can be unit-tested and
reasoned about independently of PyTorch.  They implement the standard,
literature-backed steps used before training a brain-tumor model:

    * intensity clipping to robust percentiles (removes scanner outliers)
    * z-score normalization computed over the brain (non-zero) region only,
      which is the BraTS-recommended normalization
    * resampling slices to a fixed square size
    * a simple intensity-based brain mask (a lightweight stand-in for a full
      skull-stripping tool such as HD-BET / FSL BET, noted in the paper as a
      limitation)

Each MRI sequence (T1, T1ce, T2, FLAIR) is normalized independently because the
sequences have completely different intensity distributions.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    from scipy.ndimage import zoom as _nd_zoom
except Exception:  # pragma: no cover - scipy is a hard dep for resampling
    _nd_zoom = None


def clip_percentiles(volume: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    """Clip *foreground* intensities to the [low, high] percentiles.

    Robust to the bright fat/scalp voxels and scanner spikes that otherwise
    dominate a naive min-max scaling.  Background (zero) voxels are left at zero
    so the downstream brain mask and z-score normalization stay well-defined —
    clipping the whole array would raise the background up to the lower
    percentile and erase the "outside brain" region.
    """
    volume = volume.astype(np.float32)
    fg_mask = volume > 0
    fg = volume[fg_mask]
    if fg.size == 0:
        return volume
    lo, hi = np.percentile(fg, [low, high])
    out = volume.copy()
    out[fg_mask] = np.clip(fg, lo, hi)
    return out


def brain_mask(volume: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """Return a boolean foreground (brain) mask.

    BraTS volumes are already skull-stripped, so background voxels are exactly
    zero and a ``> threshold`` test recovers the brain.  For non-stripped data
    this is only an approximation; the paper lists proper skull-stripping as
    recommended preprocessing.
    """
    return volume > threshold


def zscore_normalize(volume: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Z-score normalize using statistics from the brain region only.

    Computing mean/std over the whole image (including the large zero
    background) would bias the statistics; restricting to the brain mask is the
    convention used by BraTS baselines.
    """
    volume = volume.astype(np.float32)
    if mask is None:
        mask = brain_mask(volume)
    region = volume[mask]
    if region.size == 0:
        return volume
    mean = float(region.mean())
    std = float(region.std())
    if std < 1e-6:
        std = 1.0
    out = (volume - mean) / std
    # Keep background at zero so the network can rely on it as "outside brain".
    out[~mask] = 0.0
    return out


def resample_slice(slice2d: np.ndarray, size: int, order: int = 1) -> np.ndarray:
    """Resample a 2-D slice to ``size`` x ``size``.

    ``order=1`` (bilinear) is used for images; pass ``order=0`` (nearest) for
    label masks so class indices are never interpolated into fractional values.
    """
    if slice2d.shape == (size, size):
        return slice2d.astype(np.float32)
    if _nd_zoom is None:
        raise RuntimeError("scipy is required for resampling")
    factors = (size / slice2d.shape[0], size / slice2d.shape[1])
    return _nd_zoom(slice2d, factors, order=order).astype(np.float32)


def preprocess_modalities(
    modal_stack: np.ndarray,
    size: int,
    clip: bool = True,
) -> np.ndarray:
    """Full image preprocessing for a stack of co-registered modality slices.

    Parameters
    ----------
    modal_stack : array of shape (C, H, W)
        One axial slice for each MRI sequence, already co-registered.
    size : int
        Output spatial size.
    Returns
    -------
    array of shape (C, size, size), float32
    """
    out = np.empty((modal_stack.shape[0], size, size), dtype=np.float32)
    for c in range(modal_stack.shape[0]):
        s = modal_stack[c].astype(np.float32)
        if clip:
            s = clip_percentiles(s)
        s = zscore_normalize(s)
        out[c] = resample_slice(s, size, order=1)
    return out


def preprocess_mask(mask2d: np.ndarray, size: int, binarize: bool = True) -> np.ndarray:
    """Resample a label slice; optionally collapse BraTS labels to whole-tumor.

    BraTS encodes labels {0:background, 1:necrotic core, 2:edema, 4:enhancing}.
    The "whole tumor" target used for binary segmentation is ``label > 0``.
    """
    m = resample_slice(mask2d.astype(np.float32), size, order=0)
    if binarize:
        m = (m > 0).astype(np.float32)
    return m
