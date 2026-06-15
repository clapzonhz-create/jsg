"""Light-weight, segmentation-safe data augmentation.

Augmentations are applied jointly to the image stack and the label mask so that
geometric transforms stay aligned.  Spatial transforms use the same parameters
for every modality channel; intensity transforms are applied only to the image.
We keep the set small and physically meaningful for MRI (flips, small rotations,
intensity scaling, mild noise) — aggressive natural-image augmentations such as
heavy color jitter are inappropriate here.
"""

from __future__ import annotations

import numpy as np


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, mask):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask


class RandomFlip:
    """Random horizontal/vertical flip (axis-aligned, label-safe)."""

    def __init__(self, p: float = 0.5, rng: np.random.Generator | None = None):
        self.p = p
        self.rng = rng or np.random.default_rng()

    def __call__(self, image, mask):
        if self.rng.random() < self.p:
            image = image[:, :, ::-1].copy()
            mask = mask[:, ::-1].copy()
        if self.rng.random() < self.p:
            image = image[:, ::-1, :].copy()
            mask = mask[::-1, :].copy()
        return image, mask


class RandomRot90:
    """Random 0/90/180/270-degree rotation (keeps the grid exact)."""

    def __init__(self, p: float = 0.5, rng: np.random.Generator | None = None):
        self.p = p
        self.rng = rng or np.random.default_rng()

    def __call__(self, image, mask):
        if self.rng.random() < self.p:
            k = int(self.rng.integers(1, 4))
            image = np.rot90(image, k=k, axes=(1, 2)).copy()
            mask = np.rot90(mask, k=k, axes=(0, 1)).copy()
        return image, mask


class RandomIntensityScale:
    """Multiplicative + additive intensity jitter on the image only."""

    def __init__(self, scale=(0.9, 1.1), shift=(-0.1, 0.1),
                 p: float = 0.5, rng: np.random.Generator | None = None):
        self.scale = scale
        self.shift = shift
        self.p = p
        self.rng = rng or np.random.default_rng()

    def __call__(self, image, mask):
        if self.rng.random() < self.p:
            s = self.rng.uniform(*self.scale)
            b = self.rng.uniform(*self.shift)
            image = image * s + b
        return image, mask


class RandomGaussianNoise:
    def __init__(self, sigma: float = 0.05, p: float = 0.3,
                 rng: np.random.Generator | None = None):
        self.sigma = sigma
        self.p = p
        self.rng = rng or np.random.default_rng()

    def __call__(self, image, mask):
        if self.rng.random() < self.p:
            image = image + self.rng.normal(0, self.sigma, image.shape).astype(image.dtype)
        return image, mask


def default_train_transform(seed: int = 0) -> Compose:
    rng = np.random.default_rng(seed)
    return Compose([
        RandomFlip(0.5, rng),
        RandomRot90(0.5, rng),
        RandomIntensityScale(p=0.5, rng=rng),
        RandomGaussianNoise(0.03, 0.3, rng),
    ])
