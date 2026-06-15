#!/usr/bin/env python3
"""Robustness / dataset-shift stress test.

Evaluates a checkpoint on the clean test set and across a battery of MRI
corruptions at increasing severities, then writes degradation curves and a JSON
summary.  With ``--mc-samples`` it also records how the model's uncertainty
responds to corruption (the safety-relevant result).

    python -m scripts.run_robustness --config configs/improved.yaml \
        --checkpoint runs/improved/best.pt --mc-samples 15
"""

from __future__ import annotations

import argparse
import json
import os

from neuroseg.config import load_config
from neuroseg.data.build import build_datasets
from neuroseg.models import build_model
from neuroseg.robustness import run_robustness
from neuroseg.utils import get_device, load_checkpoint, seed_everything, setup_logger
from neuroseg.utils.visualize import save_robustness_curve
from scripts._cli import add_common_args, apply_overrides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--mc-samples", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config, apply_overrides(args.set))
    seed_everything(cfg.train.seed)
    device = get_device(cfg.device)
    out_dir = args.out_dir or os.path.join(os.path.dirname(args.checkpoint), "robustness")
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logger("neuroseg.robust", os.path.join(out_dir, "robustness.log"))

    model = build_model(cfg.model).to(device)
    ckpt = load_checkpoint(args.checkpoint, map_location=str(device))
    model.load_state_dict(ckpt["model_state"])

    _, _, test = build_datasets(cfg)
    logger.info("Running robustness over %d corruptions x %d severities",
                len(cfg.robustness.corruptions), len(cfg.robustness.severities))

    results = run_robustness(
        model, test, device,
        corruptions=cfg.robustness.corruptions,
        severities=cfg.robustness.severities,
        batch_size=cfg.train.batch_size,
        mc_samples=args.mc_samples,
        num_workers=cfg.data.num_workers)

    with open(os.path.join(out_dir, "robustness.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    # Degradation curves: Dice vs severity for every corruption.
    dice_curves = {c: results[c]["dice"] for c in cfg.robustness.corruptions}
    save_robustness_curve(cfg.robustness.severities, dice_curves,
                          os.path.join(out_dir, "dice_vs_severity.png"),
                          ylabel="Dice", title="Segmentation robustness")
    if args.mc_samples > 0:
        unc_curves = {c: results[c]["mean_uncertainty"]
                      for c in cfg.robustness.corruptions}
        save_robustness_curve(cfg.robustness.severities, unc_curves,
                              os.path.join(out_dir, "uncertainty_vs_severity.png"),
                              ylabel="Mean predictive entropy",
                              title="Uncertainty response to corruption")
    clean = results.get("clean", {}).get("dice")
    logger.info("Clean Dice: %.4f. Wrote curves + JSON to %s", clean or float("nan"), out_dir)


if __name__ == "__main__":
    main()
