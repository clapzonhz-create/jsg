#!/usr/bin/env python3
"""Patient-level train/val/test split manifest for real BraTS / TCIA data.

This script does NOT download or redistribute data (that would violate the data
use agreements).  You obtain BraTS/TCIA yourself; this then writes a JSON
manifest that assigns whole *patients* to splits, which is the single most
important methodological safeguard against data leakage: two axial slices from
one patient are highly correlated, so a slice-level split would let the model
"memorize" a patient seen in training and be re-tested on it, inflating metrics.

    python -m scripts.prepare_brats --root /data/BraTS2021 --out splits.json

The resulting ``splits.json`` lists case directories per split; point training
at one split at a time, or extend ``build_datasets`` to consume it.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True,
                        help="Directory containing one sub-folder per patient case.")
    parser.add_argument("--out", default="splits.json")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    cases = sorted(
        os.path.basename(d) for d in glob.glob(os.path.join(args.root, "*"))
        if os.path.isdir(d)
    )
    if not cases:
        raise SystemExit(f"No case sub-directories found under {args.root!r}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(cases))
    n_test = int(round(len(cases) * args.test_fraction))
    n_val = int(round(len(cases) * args.val_fraction))
    test = [cases[i] for i in perm[:n_test]]
    val = [cases[i] for i in perm[n_test:n_test + n_val]]
    train = [cases[i] for i in perm[n_test + n_val:]]

    manifest = {
        "root": os.path.abspath(args.root),
        "seed": args.seed,
        "level": "patient",          # explicit: this is a patient-level split
        "train": train, "val": val, "test": test,
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
    }
    with open(args.out, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Wrote patient-level split for {len(cases)} cases to {args.out}: "
          f"{len(train)} train / {len(val)} val / {len(test)} test.")


if __name__ == "__main__":
    main()
