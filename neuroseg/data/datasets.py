"""Dataset loaders for synthetic, BraTS, and TCIA-style MRI data.

All loaders yield a common sample contract so the rest of the framework never
needs to know which source the data came from::

    {
        "image":   FloatTensor (C, H, W)   # C modalities, preprocessed
        "mask":    FloatTensor (1, H, W)    # binary whole-tumor (or class map)
        "label":   FloatTensor ()           # slice-level tumor present (0/1)
        "id":      str                       # provenance for error analysis
    }

The ``label`` is derived from the mask (``mask.any()``) so the *detection* task
(does this slice contain tumor?) and the *segmentation* task share one source of
truth and can be evaluated from a single forward pass.
"""

from __future__ import annotations

import glob
import os
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from neuroseg.data import preprocessing as pp
from neuroseg.data.synthetic import SynthParams, make_slice

# NIfTI support is optional: only needed for real BraTS/TCIA volumes.
try:
    import nibabel as nib
except Exception:  # pragma: no cover
    nib = None


def _to_sample(image: np.ndarray, mask: np.ndarray, sid: str) -> dict:
    """Wrap preprocessed numpy arrays into the common tensor contract."""
    img_t = torch.from_numpy(np.ascontiguousarray(image)).float()
    mask_t = torch.from_numpy(np.ascontiguousarray(mask)).float().unsqueeze(0)
    label = torch.tensor(float(mask_t.sum() > 0))
    return {"image": img_t, "mask": mask_t, "label": label, "id": sid}


class SyntheticMRIDataset(Dataset):
    """On-the-fly phantom dataset used for smoke-testing the whole pipeline.

    Slices are generated deterministically from ``seed + index`` so that the
    same index always yields the same sample (important for reproducible
    train/val/test splits) while different splits see disjoint content.
    """

    def __init__(self, n: int, size: int = 128, seed: int = 0,
                 tumor_prob: float = 0.65,
                 transform: Optional[Callable] = None):
        self.n = n
        self.size = size
        self.seed = seed
        self.tumor_prob = tumor_prob
        self.transform = transform

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng(self.seed * 1_000_003 + idx)
        params = SynthParams(size=self.size, tumor_prob=self.tumor_prob, seed=0)
        image, label_map = make_slice(params, rng)
        image = pp.preprocess_modalities(image, self.size, clip=True)
        mask = (label_map > 0).astype(np.float32)
        mask = pp.resample_slice(mask, self.size, order=0)
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        return _to_sample(image, mask, sid=f"synth_{idx}")


class BraTSSliceDataset(Dataset):
    """Loader for BraTS-style NIfTI volumes, sliced along the axial axis.

    Expected on-disk layout (the BraTS convention)::

        root/
          BraTS2021_00000/
            BraTS2021_00000_t1.nii.gz
            BraTS2021_00000_t1ce.nii.gz
            BraTS2021_00000_t2.nii.gz
            BraTS2021_00000_flair.nii.gz
            BraTS2021_00000_seg.nii.gz

    To keep memory bounded we build a flat index of (case, slice) pairs up
    front and load lazily.  Slices whose mask is empty are subsampled
    (``keep_empty_fraction``) to mitigate the extreme foreground/background
    imbalance of whole-volume training.

    The same loader serves TCIA collections (e.g. TCGA-GBM/LGG) once they are
    converted to the BraTS file naming — handled by ``scripts/prepare_tcia.py``.
    """

    def __init__(self, root: str, modalities: List[str],
                 size: int = 128, keep_empty_fraction: float = 0.3,
                 seg_suffix: str = "seg", transform: Optional[Callable] = None,
                 seed: int = 0):
        if nib is None:
            raise RuntimeError(
                "nibabel is required to read BraTS/TCIA NIfTI volumes; "
                "install it with `pip install nibabel`."
            )
        self.root = root
        self.modalities = modalities
        self.size = size
        self.seg_suffix = seg_suffix
        self.transform = transform
        self.cases = self._discover_cases(root)
        if not self.cases:
            raise FileNotFoundError(f"No BraTS-style cases found under {root!r}")
        self.index = self._build_slice_index(keep_empty_fraction, seed)

    # -- indexing -----------------------------------------------------------------
    def _discover_cases(self, root: str) -> List[str]:
        cases = []
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            if not os.path.isdir(d):
                continue
            cid = os.path.basename(d)
            needed = [os.path.join(d, f"{cid}_{m}.nii.gz") for m in self.modalities]
            if all(os.path.exists(p) for p in needed):
                cases.append(d)
        return cases

    def _build_slice_index(self, keep_empty_fraction: float, seed: int
                           ) -> List[Tuple[int, int]]:
        rng = np.random.default_rng(seed)
        index: List[Tuple[int, int]] = []
        for ci, case in enumerate(self.cases):
            cid = os.path.basename(case)
            seg_path = os.path.join(case, f"{cid}_{self.seg_suffix}.nii.gz")
            seg = nib.load(seg_path).get_fdata() if os.path.exists(seg_path) else None
            n_slices = nib.load(
                os.path.join(case, f"{cid}_{self.modalities[0]}.nii.gz")
            ).shape[2]
            for z in range(n_slices):
                has_tumor = seg is not None and bool(np.any(seg[:, :, z] > 0))
                if has_tumor or rng.random() < keep_empty_fraction:
                    index.append((ci, z))
        return index

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict:
        ci, z = self.index[idx]
        case = self.cases[ci]
        cid = os.path.basename(case)
        stack = np.stack([
            nib.load(os.path.join(case, f"{cid}_{m}.nii.gz")).get_fdata()[:, :, z]
            for m in self.modalities
        ]).astype(np.float32)
        image = pp.preprocess_modalities(stack, self.size, clip=True)
        seg_path = os.path.join(case, f"{cid}_{self.seg_suffix}.nii.gz")
        if os.path.exists(seg_path):
            seg = nib.load(seg_path).get_fdata()[:, :, z]
            mask = pp.preprocess_mask(seg, self.size, binarize=True)
        else:
            mask = np.zeros((self.size, self.size), dtype=np.float32)
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        return _to_sample(image, mask, sid=f"{cid}_z{z}")


def split_indices(n: int, val_fraction: float, test_fraction: float, seed: int
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic train/val/test partition of ``range(n)``.

    For synthetic data this is a plain random split.  For real BraTS/TCIA data
    the split MUST be done at the *patient* level upstream (see
    ``scripts/prepare_brats.py``) to avoid the leakage of adjacent slices from
    one patient appearing in both train and test.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(round(n * test_fraction))
    n_val = int(round(n * val_fraction))
    test = perm[:n_test]
    val = perm[n_test:n_test + n_val]
    train = perm[n_test + n_val:]
    return train, val, test
