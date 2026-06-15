"""Construct datasets and dataloaders from a :class:`neuroseg.config.Config`.

Centralizes the synthetic-vs-real selection and the train/val/test split so
every script (train, evaluate, robustness) sees identical, reproducible data.
"""

from __future__ import annotations

from typing import Tuple

from torch.utils.data import DataLoader, Dataset, Subset

from neuroseg.data.datasets import (
    BraTSSliceDataset,
    SyntheticMRIDataset,
    split_indices,
)
from neuroseg.data.transforms import default_train_transform


def build_datasets(cfg) -> Tuple[Dataset, Dataset, Dataset]:
    """Return (train, val, test) datasets according to ``cfg.data``.

    For ``synthetic`` we instantiate three disjoint generators (different seeds)
    so the splits never share content.  For real BraTS/TCIA data we build one
    indexed dataset and split it; note that the *slice* index is split here for
    convenience — for a publishable result the split must be done at the patient
    level by ``scripts/prepare_brats.py`` before this point.
    """
    d = cfg.data
    if d.dataset == "synthetic":
        # Sizes scale with val/test fractions around a default training size.
        n_total = 600
        n_test = int(n_total * d.test_fraction)
        n_val = int(n_total * d.val_fraction)
        n_train = n_total - n_val - n_test
        train = SyntheticMRIDataset(
            n_train, size=d.image_size, seed=1,
            transform=default_train_transform(cfg.train.seed))
        val = SyntheticMRIDataset(n_val, size=d.image_size, seed=2)
        test = SyntheticMRIDataset(n_test, size=d.image_size, seed=3)
        return train, val, test

    if d.dataset in ("brats", "tcia"):
        full = BraTSSliceDataset(
            d.root, modalities=d.modalities, size=d.image_size,
            keep_empty_fraction=d.keep_empty_fraction, seed=cfg.train.seed)
        tr_idx, va_idx, te_idx = split_indices(
            len(full), d.val_fraction, d.test_fraction, cfg.train.seed)
        # Apply train augmentation only to the training subset.
        train_full = BraTSSliceDataset(
            d.root, modalities=d.modalities, size=d.image_size,
            keep_empty_fraction=d.keep_empty_fraction, seed=cfg.train.seed,
            transform=default_train_transform(cfg.train.seed))
        return (Subset(train_full, tr_idx.tolist()),
                Subset(full, va_idx.tolist()),
                Subset(full, te_idx.tolist()))

    raise ValueError(f"Unknown dataset {d.dataset!r}")


def build_dataloaders(cfg) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train, val, test = build_datasets(cfg)
    nw = cfg.data.num_workers
    bs = cfg.train.batch_size
    return (
        DataLoader(train, batch_size=bs, shuffle=True, num_workers=nw,
                   drop_last=False),
        DataLoader(val, batch_size=bs, shuffle=False, num_workers=nw),
        DataLoader(test, batch_size=bs, shuffle=False, num_workers=nw),
    )
