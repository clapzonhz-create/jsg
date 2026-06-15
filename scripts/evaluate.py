#!/usr/bin/env python3
"""Evaluate a trained checkpoint and write a metrics report + qualitative figures.

    python -m scripts.evaluate --config configs/improved.yaml \
        --checkpoint runs/improved/best.pt --mc-samples 20

Outputs (under --out-dir, default alongside the checkpoint):
    metrics.json            all segmentation + detection metrics
    overlays/*.png          GT vs prediction overlays for sample slices
    uncertainty/*.png       MC-dropout mean + uncertainty panels (if --mc-samples>0)
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from neuroseg.config import load_config
from neuroseg.data.build import build_datasets
from neuroseg.models import build_model, seg_logits_of
from neuroseg.uncertainty.mc_dropout import mc_predict
from neuroseg.evaluation.evaluate import evaluate_model
from neuroseg.utils import get_device, load_checkpoint, seed_everything, setup_logger
from neuroseg.utils.visualize import save_segmentation_overlay, save_uncertainty_panel
from scripts._cli import add_common_args, apply_overrides

from torch.utils.data import DataLoader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--mc-samples", type=int, default=0,
                        help="MC-dropout passes for uncertainty (0 = deterministic).")
    parser.add_argument("--num-figures", type=int, default=6)
    args = parser.parse_args()

    cfg = load_config(args.config, apply_overrides(args.set))
    seed_everything(cfg.train.seed)
    device = get_device(cfg.device)
    out_dir = args.out_dir or os.path.join(os.path.dirname(args.checkpoint), "eval")
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logger("neuroseg.eval", os.path.join(out_dir, "eval.log"))

    model = build_model(cfg.model).to(device)
    ckpt = load_checkpoint(args.checkpoint, map_location=str(device))
    model.load_state_dict(ckpt["model_state"])
    logger.info("Loaded checkpoint from epoch %s", ckpt.get("epoch"))

    _, _, test = build_datasets(cfg)
    test_loader = DataLoader(test, batch_size=cfg.train.batch_size,
                             num_workers=cfg.data.num_workers)

    metrics = evaluate_model(model, test_loader, device, mc_samples=args.mc_samples)
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Test metrics:\n%s", json.dumps(metrics, indent=2))

    _qualitative_figures(model, test, device, out_dir,
                         args.num_figures, args.mc_samples, logger)


def _qualitative_figures(model, dataset, device, out_dir, k, mc_samples, logger):
    """Save a handful of overlays (and uncertainty panels) for the poster."""
    model.eval()
    n = min(k, len(dataset))
    chosen = 0
    idx = 0
    while chosen < n and idx < len(dataset):
        sample = dataset[idx]
        idx += 1
        # Prefer tumor-bearing slices for the figures.
        if sample["label"].item() < 0.5 and chosen > n // 2:
            continue
        image = sample["image"]
        gt = sample["mask"][0].numpy()
        with torch.no_grad():
            logits = seg_logits_of(model(image.unsqueeze(0).to(device)))
            pred = (torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy()
        save_segmentation_overlay(
            image.numpy(), gt, pred,
            os.path.join(out_dir, "overlays", f"sample_{chosen}.png"),
            title=sample["id"])
        if mc_samples > 0:
            mc = mc_predict(model, image, n_samples=mc_samples, device=device)
            save_uncertainty_panel(
                image.numpy(), mc.mean_prob, mc.entropy, gt,
                os.path.join(out_dir, "uncertainty", f"sample_{chosen}.png"))
        chosen += 1
    logger.info("Saved %d qualitative figures to %s", chosen, out_dir)


if __name__ == "__main__":
    main()
