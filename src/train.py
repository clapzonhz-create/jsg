"""Training entrypoint.

Usage:
    python -m src.train --config configs/default.yaml --data-root data
    python -m src.train --config configs/default.yaml --data-root data_synth --quick --epochs 1
"""
from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import compute_class_weights, make_dataloaders
from .metrics import binary_report, youden_threshold
from .model import build_model
from .utils import (
    AverageMeter,
    get_logger,
    load_config,
    save_checkpoint,
    save_json,
    set_seed,
)

LOG = get_logger()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train brain-tumor classifier (research only).")
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--arch", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--quick", action="store_true", help="Tiny run for smoke testing.")
    return p.parse_args()


def fit_temperature(model: nn.Module, loader: DataLoader, device: str) -> float:
    """Temperature scaling: rescale logits so probabilities are calibrated.

    A confident-but-wrong model is dangerous in screening. This optimizes a single
    scalar T on the validation set to minimize NLL, leaving the decision boundary
    (argmax) unchanged while making probabilities trustworthy.
    """
    model.eval()
    logits_all, labels_all = [], []
    with torch.no_grad():
        for x, y in loader:
            logits_all.append(model(x.to(device)).cpu())
            labels_all.append(y)
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    temperature = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=100)
    nll = nn.CrossEntropyLoss()

    def _closure():
        optimizer.zero_grad()
        loss = nll(logits / temperature.clamp(min=1e-2), labels)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(temperature.detach().clamp(min=1e-2).item())


def run_epoch(model, loader, criterion, optimizer, device, train: bool) -> Tuple[float, float]:
    model.train(train)
    loss_meter, correct, total = AverageMeter(), 0, 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if train:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                loss.backward()
                optimizer.step()
            loss_meter.update(loss.item(), x.size(0))
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
    return loss_meter.avg, correct / max(total, 1)


@torch.no_grad()
def collect_probs(model, loader, device, pos_idx: int):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1)[:, pos_idx].cpu().numpy()
        probs.append(p)
        labels.append((y.numpy() == pos_idx).astype(int))
    return np.concatenate(probs), np.concatenate(labels)


def main() -> None:
    args = parse_args()
    overrides = {
        "train.epochs": args.epochs,
        "train.batch_size": args.batch_size,
        "train.lr": args.lr,
        "model.arch": args.arch,
        "train.out_dir": args.out_dir,
    }
    cfg = load_config(args.config, overrides)
    if args.quick:
        cfg["train"]["epochs"] = min(cfg["train"]["epochs"], 1)
        cfg["model"]["pretrained"] = False
        cfg["data"]["num_workers"] = 0
    set_seed(int(cfg["seed"]))

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    LOG.info("Device: %s", device)

    loaders, class_to_idx = make_dataloaders(cfg, args.data_root)
    classes = list(cfg["data"]["classes"])
    num_classes = len(classes)
    pos_idx = class_to_idx[cfg["data"]["positive_class"]]
    LOG.info("Classes: %s | sizes: %s", class_to_idx,
             {s: len(loaders[s].dataset) for s in loaders})

    model = build_model(
        cfg["model"]["arch"], num_classes,
        bool(cfg["model"]["pretrained"]), float(cfg["model"]["dropout"]),
    ).to(device)

    if cfg["train"]["class_weights"] == "auto":
        weights = compute_class_weights(loaders["train"], num_classes).to(device)
        LOG.info("Class weights (auto): %s", weights.tolist())
    else:
        weights = None
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=float(cfg["train"]["label_smoothing"])
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(cfg["train"]["epochs"]), 1)
    )

    out_dir = cfg["train"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    best_auc, best_path, patience = -1.0, os.path.join(out_dir, "best.pt"), 0

    for epoch in range(int(cfg["train"]["epochs"])):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, optimizer, device, True)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, optimizer, device, False)
        scheduler.step()

        probs, labels = collect_probs(model, loaders["val"], device, pos_idx)
        thr = youden_threshold(labels, probs) if len(np.unique(labels)) == 2 else 0.5
        rep = binary_report(labels, probs, thr)
        score = rep["roc_auc"] if not np.isnan(rep["roc_auc"]) else va_acc
        LOG.info(
            "epoch %d | train loss %.3f acc %.3f | val loss %.3f acc %.3f | "
            "val AUC %.3f sens %.3f spec %.3f",
            epoch, tr_loss, tr_acc, va_loss, va_acc,
            rep["roc_auc"], rep["sensitivity_recall"], rep["specificity"],
        )

        if score > best_auc:
            best_auc = score
            patience = 0
            temperature = fit_temperature(model, loaders["val"], device)
            save_checkpoint(best_path, {
                "model_state": model.state_dict(),
                "arch": cfg["model"]["arch"],
                "num_classes": num_classes,
                "class_to_idx": class_to_idx,
                "positive_class": cfg["data"]["positive_class"],
                "image_size": cfg["data"]["image_size"],
                "grayscale": cfg["data"]["grayscale"],
                "dropout": cfg["model"]["dropout"],
                "temperature": temperature,
                "threshold": thr,
                "val_metrics": rep,
            })
            LOG.info("  ✔ saved best (AUC/score=%.3f, T=%.3f)", best_auc, temperature)
        else:
            patience += 1
            if patience >= int(cfg["train"]["early_stop_patience"]):
                LOG.info("Early stopping at epoch %d", epoch)
                break

    save_json(os.path.join(out_dir, "train_summary.json"),
              {"best_score": best_auc, "checkpoint": best_path})
    LOG.info("Done. Best checkpoint: %s (score=%.3f)", best_path, best_auc)
    LOG.info("Reminder: research output only — not a diagnosis. See README disclaimer.")


if __name__ == "__main__":
    main()
