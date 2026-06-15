"""Dataset loading, patient-level splitting, and transforms.

Two on-disk layouts are supported automatically:

1. Pre-split:   <root>/{train,val,test}/<class>/*.png
2. Flat:        <root>/<class>/*.png   ->  split by PATIENT here.

Patient-level splitting matters: many public brain-tumor sets contain several
slices per patient. Splitting by image leaks the same patient into train and
test and produces optimistic, clinically meaningless metrics.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _is_image(name: str) -> bool:
    return name.lower().endswith(IMG_EXTS)


def build_transforms(image_size: int, grayscale: bool, train: bool):
    """Augmentation for training; deterministic resize/normalize for eval.

    Note the augmentations are intentionally mild and anatomy-preserving. We do
    NOT use vertical flips or heavy color jitter: a left/right brain flip is
    plausible, but flipping superior/inferior or hallucinating colors can destroy
    clinically meaningful structure.
    """
    chans = 1 if grayscale else 3
    # ImageNet stats for 3-channel transfer learning; 0.5 for single channel.
    mean = [0.485, 0.456, 0.406] if chans == 3 else [0.5]
    std = [0.229, 0.224, 0.225] if chans == 3 else [0.5]

    ops: List = [transforms.Grayscale(num_output_channels=chans)] if grayscale else [
        transforms.Grayscale(num_output_channels=3)
    ]
    if train:
        ops += [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        ]
    else:
        ops += [transforms.Resize((image_size, image_size))]
    ops += [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
    return transforms.Compose(ops)


class ImageFolderDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def _patient_id(filename: str, regex: str) -> str:
    m = re.search(regex, os.path.basename(filename))
    return m.group(1) if m else os.path.basename(filename)


def _scan_class_dirs(root: str, classes: List[str]) -> Dict[str, List[str]]:
    """Return {class_name: [file paths]} for one split root."""
    out: Dict[str, List[str]] = {}
    for cls in classes:
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            out[cls] = []
            continue
        out[cls] = [
            os.path.join(cdir, f) for f in sorted(os.listdir(cdir)) if _is_image(f)
        ]
    return out


def _split_by_patient(
    files_by_class: Dict[str, List[str]],
    class_to_idx: Dict[str, int],
    regex: str,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> Dict[str, List[Tuple[str, int]]]:
    """Group every file by patient id, then assign whole patients to splits."""
    rng = np.random.default_rng(seed)
    # patient -> list of (path, label)
    patient_items: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    patient_class: Dict[str, str] = {}
    for cls, files in files_by_class.items():
        for path in files:
            pid = f"{cls}:{_patient_id(path, regex)}"
            patient_items[pid].append((path, class_to_idx[cls]))
            patient_class[pid] = cls

    # Stratify the split per class so each split keeps every class.
    splits = {"train": [], "val": [], "test": []}
    by_class_patients: Dict[str, List[str]] = defaultdict(list)
    for pid, cls in patient_class.items():
        by_class_patients[cls].append(pid)

    for cls, pids in by_class_patients.items():
        pids = sorted(pids)
        rng.shuffle(pids)
        n = len(pids)
        n_test = max(1, int(round(n * test_frac))) if n > 2 else 0
        n_val = max(1, int(round(n * val_frac))) if n > 2 else 0
        test_pids = pids[:n_test]
        val_pids = pids[n_test : n_test + n_val]
        train_pids = pids[n_test + n_val :]
        for split, group in (("train", train_pids), ("val", val_pids), ("test", test_pids)):
            for pid in group:
                splits[split].extend(patient_items[pid])
    for s in splits:
        rng.shuffle(splits[s])
    return splits


def make_dataloaders(cfg: dict, data_root: str) -> Tuple[Dict[str, DataLoader], Dict[str, int]]:
    dcfg = cfg["data"]
    classes: List[str] = list(dcfg["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    image_size = int(dcfg["image_size"])
    grayscale = bool(dcfg["grayscale"])
    regex = dcfg["patient_id_regex"]

    pre_split = all(
        os.path.isdir(os.path.join(data_root, s)) for s in ("train", "val", "test")
    )
    if pre_split:
        split_samples = {}
        for s in ("train", "val", "test"):
            fbc = _scan_class_dirs(os.path.join(data_root, s), classes)
            split_samples[s] = [
                (p, class_to_idx[c]) for c, files in fbc.items() for p in files
            ]
    else:
        fbc = _scan_class_dirs(data_root, classes)
        split_samples = _split_by_patient(
            fbc, class_to_idx, regex,
            float(dcfg["val_fraction"]), float(dcfg["test_fraction"]), int(cfg["seed"]),
        )

    for s, items in split_samples.items():
        if not items:
            raise RuntimeError(
                f"No images found for split '{s}'. Check --data-root and that "
                f"class folders {classes} exist with images."
            )

    loaders = {}
    for s in ("train", "val", "test"):
        ds = ImageFolderDataset(
            split_samples[s], build_transforms(image_size, grayscale, train=(s == "train"))
        )
        loaders[s] = DataLoader(
            ds,
            batch_size=int(cfg["train"]["batch_size"]),
            shuffle=(s == "train"),
            num_workers=int(dcfg["num_workers"]),
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
    return loaders, class_to_idx


def compute_class_weights(loader: DataLoader, num_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights to counter imbalance."""
    counts = np.zeros(num_classes, dtype=np.float64)
    for _path, label in loader.dataset.samples:
        counts[int(label)] += 1
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)
