"""Evaluate a trained checkpoint on the held-out test split.

Usage:
    python -m src.evaluate --config configs/default.yaml --data-root data \
        --checkpoint runs/best.pt
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .data import make_dataloaders
from .metrics import binary_report, bootstrap_ci
from .model import build_model
from .train import collect_probs
from .utils import get_logger, load_config, save_json

LOG = get_logger()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate brain-tumor classifier (research only).")
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="runs/test_metrics.json")
    return p.parse_args()


def load_checkpoint(path: str, device: str):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], ckpt["num_classes"], pretrained=False,
                        dropout=float(ckpt.get("dropout", 0.0))).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model, ckpt = load_checkpoint(args.checkpoint, device)
    loaders, class_to_idx = make_dataloaders(cfg, args.data_root)
    pos_idx = ckpt["class_to_idx"][ckpt["positive_class"]]

    probs, labels = collect_probs(model, loaders["test"], device, pos_idx)
    threshold = float(ckpt.get("threshold", 0.5))
    rep = binary_report(labels, probs, threshold)

    for metric in ("roc_auc", "sensitivity_recall", "specificity"):
        rep[f"{metric}_ci95"] = bootstrap_ci(labels, probs, metric, threshold)

    LOG.info("=== TEST METRICS (held-out) ===")
    for k in ("roc_auc", "pr_auc", "sensitivity_recall", "specificity",
              "ppv_precision", "npv", "accuracy", "ece"):
        ci = rep.get(f"{k}_ci95")
        ci_str = f"  CI95={ci}" if ci else ""
        LOG.info("  %-18s %.4f%s", k, rep[k], ci_str)
    LOG.info("  confusion: TP=%d TN=%d FP=%d FN=%d",
             rep["tp"], rep["tn"], rep["fp"], rep["fn"])

    save_json(args.out, {"class_to_idx": class_to_idx, "metrics": rep})
    LOG.info("Saved -> %s", args.out)
    LOG.info("Research output only — not a diagnosis. Confirm with a radiologist.")


if __name__ == "__main__":
    main()
