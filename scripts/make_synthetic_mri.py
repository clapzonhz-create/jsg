#!/usr/bin/env python3
"""Materialize a synthetic multi-modal MRI dataset to disk as .npy slices.

Most workflows use the on-the-fly :class:`SyntheticMRIDataset`, but saving a
fixed set to disk is handy for sharing an exact toy dataset or for inspecting
the phantom images.  Layout written::

    out/
      images/slice_00000.npy   # (4, H, W) float32
      masks/slice_00000.npy    # (H, W)   uint8 (whole-tumor)
      manifest.csv             # id, has_tumor

    python -m scripts.make_synthetic_mri --out data_synth --n 200 --size 128
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from neuroseg.data.synthetic import SynthParams, make_slice


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data_synth")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--tumor-prob", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    img_dir = os.path.join(args.out, "images")
    mask_dir = os.path.join(args.out, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    params = SynthParams(size=args.size, tumor_prob=args.tumor_prob)
    rows = []
    for i in range(args.n):
        image, label_map = make_slice(params, rng)
        mask = (label_map > 0).astype(np.uint8)
        sid = f"slice_{i:05d}"
        np.save(os.path.join(img_dir, f"{sid}.npy"), image.astype(np.float32))
        np.save(os.path.join(mask_dir, f"{sid}.npy"), mask)
        rows.append((sid, int(mask.any())))

    with open(os.path.join(args.out, "manifest.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "has_tumor"])
        writer.writerows(rows)
    n_pos = sum(r[1] for r in rows)
    print(f"Wrote {args.n} slices to {args.out} ({n_pos} with tumor).")


if __name__ == "__main__":
    main()
