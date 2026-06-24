#!/usr/bin/env python3
"""Generate Grad-CAM explanations and MC-dropout uncertainty for sample slices.

    python -m scripts.explain --config configs/improved.yaml \
        --checkpoint runs/improved/best.pt --num 6 --mc-samples 20

Produces, per sample:
    gradcam_last/*.png        Seg-Grad-CAM from the final decoder conv (fine)
    gradcam_bottleneck/*.png  Seg-Grad-CAM from the bottleneck (semantic)
    uncertainty/*.png         MC-dropout mean + predictive-uncertainty panel
"""

from __future__ import annotations

import argparse
import os

import torch

from neuroseg.config import load_config
from neuroseg.data.build import build_datasets
from neuroseg.explainability import GradCAM, find_bottleneck_conv, find_last_conv
from neuroseg.models import build_model
from neuroseg.uncertainty.mc_dropout import mc_predict
from neuroseg.utils import get_device, load_checkpoint, seed_everything, setup_logger
from neuroseg.utils.visualize import save_gradcam, save_uncertainty_panel
from scripts._cli import add_common_args, apply_overrides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--num", type=int, default=6)
    parser.add_argument("--mc-samples", type=int, default=20)
    args = parser.parse_args()

    cfg = load_config(args.config, apply_overrides(args.set))
    seed_everything(cfg.train.seed)
    device = get_device(cfg.device)
    out_dir = args.out_dir or os.path.join(os.path.dirname(args.checkpoint), "explain")
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logger("neuroseg.explain", os.path.join(out_dir, "explain.log"))

    model = build_model(cfg.model).to(device)
    ckpt = load_checkpoint(args.checkpoint, map_location=str(device))
    model.load_state_dict(ckpt["model_state"])

    _, _, test = build_datasets(cfg)

    cam_last = GradCAM(model, find_last_conv(model))
    cam_bottleneck = GradCAM(model, find_bottleneck_conv(model))

    saved = 0
    idx = 0
    while saved < args.num and idx < len(test):
        sample = test[idx]
        idx += 1
        if sample["label"].item() < 0.5:          # explain tumor-bearing slices
            continue
        image = sample["image"]
        gt = sample["mask"][0].numpy()

        heat_last = cam_last(image)
        save_gradcam(image.numpy(), heat_last,
                     os.path.join(out_dir, "gradcam_last", f"sample_{saved}.png"),
                     title="Seg-Grad-CAM (decoder)")
        heat_bn = cam_bottleneck(image)
        save_gradcam(image.numpy(), heat_bn,
                     os.path.join(out_dir, "gradcam_bottleneck", f"sample_{saved}.png"),
                     title="Seg-Grad-CAM (bottleneck)")

        if args.mc_samples > 0:
            mc = mc_predict(model, image, n_samples=args.mc_samples, device=device)
            save_uncertainty_panel(
                image.numpy(), mc.mean_prob, mc.entropy, gt,
                os.path.join(out_dir, "uncertainty", f"sample_{saved}.png"))
        saved += 1

    cam_last.remove()
    cam_bottleneck.remove()
    logger.info("Saved explanations for %d samples to %s", saved, out_dir)


if __name__ == "__main__":
    main()
