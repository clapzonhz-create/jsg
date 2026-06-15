"""Generate synthetic 'brain-like' images so the pipeline can be smoke-tested
without downloading real patient data.

These are NOT medical images and carry NO diagnostic meaning whatsoever. They
exist only to exercise data loading, training, evaluation, and inference code.
A faint bright blob is drawn on the 'tumor-present' class so the model has a
learnable (synthetic) signal.

Usage:
    python scripts/make_synthetic_data.py --out data_synth \
        --classes glioma no_tumor --per-class 60
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image


def _brain_base(size: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size / 2, size / 2
    # elliptical skull/brain mask with soft interior texture
    ellipse = (((xx - cx) / (size * 0.42)) ** 2 + ((yy - cy) / (size * 0.48)) ** 2)
    brain = np.clip(1.0 - ellipse, 0, 1)
    texture = rng.normal(0.5, 0.08, size=(size, size))
    img = np.clip(brain * (0.45 + 0.4 * texture), 0, 1)
    return img


def _add_lesion(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    size = img.shape[0]
    yy, xx = np.mgrid[0:size, 0:size]
    # place a bright blob somewhere inside the brain
    lx = rng.uniform(size * 0.3, size * 0.7)
    ly = rng.uniform(size * 0.3, size * 0.7)
    r = rng.uniform(size * 0.04, size * 0.09)
    blob = np.exp(-(((xx - lx) ** 2 + (yy - ly) ** 2) / (2 * r ** 2)))
    return np.clip(img + 0.55 * blob, 0, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data_synth")
    p.add_argument("--classes", nargs="+", default=["glioma", "no_tumor"])
    p.add_argument("--per-class", type=int, default=60)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--patients", type=int, default=12,
                   help="distinct synthetic patient ids per class (for split test)")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    tumor_classes = {c for c in args.classes if c != "no_tumor"}

    for class_idx, cls in enumerate(args.classes):
        cdir = os.path.join(args.out, cls)
        os.makedirs(cdir, exist_ok=True)
        # Offset patient ids per class so each synthetic patient is globally
        # unique (a real patient appears in exactly one class). This keeps the
        # patient-level split honest and the leakage test meaningful.
        patient_offset = class_idx * args.patients
        for i in range(args.per_class):
            patient = patient_offset + (i % args.patients)  # several slices/patient
            img = _brain_base(args.size, rng)
            if cls in tumor_classes:
                img = _add_lesion(img, rng)
            arr = (img * 255).astype(np.uint8)
            # filename "<patient>_<slice>.png" so patient_id_regex groups by patient
            fname = f"p{patient:03d}_{i:04d}.png"
            Image.fromarray(arr).convert("L").save(os.path.join(cdir, fname))
    print(f"Wrote synthetic data to {args.out}/ for classes {args.classes}")
    print("NOTE: synthetic, non-medical images for pipeline testing only.")


if __name__ == "__main__":
    main()
