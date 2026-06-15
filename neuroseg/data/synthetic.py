"""Synthetic multi-modal MRI generator.

Real glioma MRI data (BraTS, TCGA/TCIA) is governed by data-use agreements and
is ethically sensitive, so it cannot live in a public repository.  To make the
*methodology* fully reproducible we generate physically-plausible fake brain
slices: an elliptical "brain" with internal texture, optional tumor blobs with
a necrotic core / enhancing rim / surrounding edema, and per-modality contrast
so that the four channels are not redundant.

This is intentionally a phantom, not a GAN — it exists to exercise and unit-test
the pipeline (shapes, losses, metrics, uncertainty, Grad-CAM, robustness), not
to train a clinically meaningful model.  The paper is explicit about this.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

# Per-modality relative intensity of each tissue compartment.  Loosely mimics
# real glioma appearance: e.g. enhancing tumor is bright on T1ce, edema is
# bright on T2/FLAIR, necrosis is dark on T1ce.
#                          t1     t1ce   t2     flair
_TISSUE = {
    "brain":      (0.55,  0.55,  0.45,  0.40),
    "edema":      (0.45,  0.50,  0.90,  0.95),
    "enhancing":  (0.60,  0.95,  0.70,  0.65),
    "necrosis":   (0.30,  0.20,  0.55,  0.40),
}
_MODALITIES = ("t1", "t1ce", "t2", "flair")


@dataclass
class SynthParams:
    size: int = 128
    tumor_prob: float = 0.65          # probability a given slice contains tumor
    noise_sigma: float = 0.05
    seed: int = 0


def _ellipse_mask(size: int, cy: float, cx: float, ry: float, rx: float,
                  rng: np.random.Generator, wobble: float = 0.0) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    ny = (yy - cy) / max(ry, 1e-3)
    nx = (xx - cx) / max(rx, 1e-3)
    r = ny * ny + nx * nx
    if wobble > 0:  # irregular tumor boundary
        theta = np.arctan2(yy - cy, xx - cx)
        r = r * (1.0 + wobble * np.sin(theta * rng.integers(3, 7)))
    return r <= 1.0


def make_slice(params: SynthParams, rng: np.random.Generator
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Generate one (image_stack, label_mask) pair.

    Returns
    -------
    image : (4, H, W) float32   — the four MRI modalities
    label : (H, W) int          — BraTS-style labels {0,1,2,4}
    """
    size = params.size
    img = np.zeros((4, size, size), dtype=np.float32)
    label = np.zeros((size, size), dtype=np.int16)

    # --- skull + brain parenchyma -------------------------------------------------
    cy, cx = size / 2, size / 2
    ry, rx = size * 0.40, size * 0.34
    brain = _ellipse_mask(size, cy, cx, ry, rx, rng)
    # Smooth internal texture so the brain is not a flat disk.
    texture = rng.normal(0, 1, (size, size)).astype(np.float32)
    texture = _smooth(texture, k=5)
    for m, name in enumerate(_MODALITIES):
        base = _TISSUE["brain"][m]
        img[m][brain] = base + 0.06 * texture[brain]

    # --- optional tumor -----------------------------------------------------------
    if rng.random() < params.tumor_prob:
        # Place tumor inside the brain, off-center.
        ty = cy + rng.uniform(-ry * 0.4, ry * 0.4)
        tx = cx + rng.uniform(-rx * 0.4, rx * 0.4)
        tr = size * rng.uniform(0.06, 0.16)
        edema = _ellipse_mask(size, ty, tx, tr * 1.8, tr * 1.8, rng, wobble=0.25) & brain
        core = _ellipse_mask(size, ty, tx, tr, tr, rng, wobble=0.20) & brain
        necro = _ellipse_mask(size, ty, tx, tr * 0.45, tr * 0.45, rng) & core

        label[edema] = 2                       # peritumoral edema
        label[core & ~necro] = 4               # enhancing tumor (rim)
        label[necro] = 1                       # necrotic / non-enhancing core

        for m in range(4):
            img[m][edema] = _TISSUE["edema"][m]
            img[m][core & ~necro] = _TISSUE["enhancing"][m]
            img[m][necro] = _TISSUE["necrosis"][m]

    # --- acquisition noise --------------------------------------------------------
    # Noise is confined to the brain so that, like real skull-stripped BraTS
    # volumes, the air/background stays exactly zero.  This keeps the masked
    # z-score normalization well-defined (background -> 0).
    noise = rng.normal(0, params.noise_sigma, img.shape).astype(np.float32)
    noise *= brain[None]
    img = np.clip(img + noise, 0.0, None)
    return img, label


def _smooth(arr: np.ndarray, k: int = 5) -> np.ndarray:
    """Cheap separable box blur (avoids a hard scipy dependency here)."""
    pad = k // 2
    kernel = np.ones(k, dtype=np.float32) / k
    out = np.pad(arr, pad, mode="reflect")
    out = np.apply_along_axis(lambda r: np.convolve(r, kernel, "valid"), 1, out)
    out = np.apply_along_axis(lambda c: np.convolve(c, kernel, "valid"), 0, out)
    return out


def generate_dataset(n: int, params: SynthParams):
    """Yield ``n`` (image, label) pairs from an independent RNG stream."""
    rng = np.random.default_rng(params.seed)
    for _ in range(n):
        yield make_slice(params, rng)
