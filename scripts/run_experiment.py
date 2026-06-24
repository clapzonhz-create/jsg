#!/usr/bin/env python3
"""End-to-end ablation experiment: baseline U-Net vs improved Attention U-Net.

This is the headline experiment for the paper.  It trains both models under
identical data/optimization settings, evaluates each (with MC-dropout
uncertainty for the improved model), runs the robustness battery on both, and
writes a single comparison table — exactly the artifact a science-fair judge
asks for ("show me the baseline and what your additions bought you").

    # fast smoke run on synthetic phantoms
    python -m scripts.run_experiment --out-dir runs/exp --quick

    # full run
    python -m scripts.run_experiment --out-dir runs/exp \
        --set data.dataset=brats data.root=/data/BraTS
"""

from __future__ import annotations

import argparse
import json
import os

from torch.utils.data import DataLoader

from neuroseg.config import load_config
from neuroseg.data.build import build_datasets, build_dataloaders
from neuroseg.evaluation.evaluate import evaluate_model
from neuroseg.models import build_model
from neuroseg.robustness import run_robustness
from neuroseg.training import Trainer
from neuroseg.utils import get_device, seed_everything, setup_logger
from neuroseg.utils.visualize import save_robustness_curve, save_training_curves
from scripts._cli import add_common_args, apply_overrides, count_params


def _train_one(name, cfg, device, out_dir, logger):
    """Train a single model variant and return (model, history)."""
    seed_everything(cfg.train.seed)
    model = build_model(cfg.model)
    logger.info("[%s] %.2fM params", name, count_params(model) / 1e6)
    trainer = Trainer(model, cfg, device, out_dir, logger=logger)
    state = trainer.fit(*_loaders)
    save_training_curves(state.history, os.path.join(out_dir, "training_curves.png"))
    return model, state


def main() -> None:
    global _loaders
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--out-dir", default="runs/experiment")
    parser.add_argument("--mc-samples", type=int, default=15)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    overrides = apply_overrides(args.set) or {}
    cfg = load_config(args.config, overrides)
    if args.quick:
        cfg.train.epochs = 2
        cfg.train.batch_size = min(cfg.train.batch_size, 8)
        cfg.train.early_stopping_patience = 0
        cfg.robustness.severities = [1, 3, 5]
        args.mc_samples = min(args.mc_samples, 5)

    device = get_device(cfg.device)
    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger("neuroseg.exp", os.path.join(args.out_dir, "experiment.log"))
    logger.info("Device %s | dataset %s", device, cfg.data.dataset)

    # Shared data across both variants for a fair comparison.
    seed_everything(cfg.train.seed)
    _loaders = build_dataloaders(cfg)[:2]          # (train_loader, val_loader)
    _, _, test = build_datasets(cfg)
    test_loader = DataLoader(test, batch_size=cfg.train.batch_size,
                             num_workers=cfg.data.num_workers)

    report = {"config": cfg.to_dict(), "models": {}}

    for name in ("baseline", "improved"):
        variant = load_config(args.config, overrides)
        if args.quick:
            variant.train.epochs = 2
            variant.train.batch_size = min(variant.train.batch_size, 8)
            variant.train.early_stopping_patience = 0
            variant.robustness.severities = cfg.robustness.severities
        if name == "baseline":
            variant.model.name = "unet"
            variant.model.use_attention = False
            variant.model.dropout = 0.0       # no MC-dropout for the control
        else:
            variant.model.name = "attention_unet"
            variant.model.use_attention = True
            variant.model.dropout = max(variant.model.dropout, 0.2)
        variant.sync_shapes()

        out_dir = os.path.join(args.out_dir, name)
        model, state = _train_one(name, variant, device, out_dir, logger)

        mc = args.mc_samples if name == "improved" else 0
        metrics = evaluate_model(model, test_loader, device, mc_samples=mc)
        logger.info("[%s] test: %s", name, json.dumps(metrics, indent=2))

        robustness = run_robustness(
            model, test, device,
            corruptions=variant.robustness.corruptions,
            severities=variant.robustness.severities,
            batch_size=variant.train.batch_size, mc_samples=mc,
            num_workers=variant.data.num_workers)

        report["models"][name] = {
            "best_val_dice": state.best_metric,
            "test_metrics": metrics,
            "robustness": robustness,
        }

    _write_comparison(report, args.out_dir, cfg.robustness.severities, logger)


def _write_comparison(report, out_dir, severities, logger):
    """Write the JSON report, a Markdown table, and overlaid robustness curves."""
    with open(os.path.join(out_dir, "experiment_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)

    base = report["models"]["baseline"]["test_metrics"]
    impr = report["models"]["improved"]["test_metrics"]
    keys = ["dice", "mean_dice", "iou", "seg_sensitivity", "seg_specificity",
            "det_accuracy", "det_sensitivity", "det_specificity", "det_roc_auc"]
    lines = ["# Baseline vs Improved — test-set comparison", "",
             "| Metric | Baseline U-Net | Improved Attn-UNet | Δ |",
             "|---|---|---|---|"]
    for k in keys:
        b = base.get(k, float("nan"))
        m = impr.get(k, float("nan"))
        lines.append(f"| {k} | {b:.4f} | {m:.4f} | {m - b:+.4f} |")
    if "mean_uncertainty" in impr:
        lines += ["", f"Improved model mean predictive uncertainty: "
                      f"{impr['mean_uncertainty']:.4f}; "
                      f"uncertainty–error correlation: "
                      f"{impr.get('uncertainty_error_corr', float('nan')):.3f}."]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "comparison.md"), "w") as fh:
        fh.write(md)

    # Overlay the two models' Dice-vs-severity curves per corruption.
    for corruption in report["models"]["baseline"]["robustness"]:
        if corruption == "clean":
            continue
        curves = {
            "baseline": report["models"]["baseline"]["robustness"][corruption]["dice"],
            "improved": report["models"]["improved"]["robustness"][corruption]["dice"],
        }
        save_robustness_curve(
            severities, curves,
            os.path.join(out_dir, "robustness", f"{corruption}.png"),
            ylabel="Dice", title=f"Robustness: {corruption}")
    logger.info("Experiment complete. Report + comparison table in %s", out_dir)
    print(md)


if __name__ == "__main__":
    main()
