"""The training loop.

Kept deliberately explicit (no high-level framework) so a student can read it
top-to-bottom and understand exactly what happens each step.  It supports both
models through the ``seg_logits_of`` / ``detection_logit_of`` adapters, adds a
small auxiliary detection loss when the model exposes a detection head, applies
mixed precision on GPU, cosine/plateau LR scheduling, gradient clipping and
early stopping on validation Dice.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from neuroseg.evaluation.metrics import MetricAccumulator
from neuroseg.models import detection_logit_of, seg_logits_of
from neuroseg.training.losses import build_loss
from neuroseg.utils.io import save_checkpoint, setup_logger


@dataclass
class TrainState:
    best_metric: float = -1.0
    best_epoch: int = -1
    epochs_without_improvement: int = 0
    history: Dict[str, List[float]] = field(default_factory=lambda: {
        "train_loss": [], "val_loss": [], "val_dice": [], "lr": [],
    })


def _build_optimizer(model, cfg):
    params = model.parameters()
    name = cfg.optimizer.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=0.9,
                               weight_decay=cfg.weight_decay, nesterov=True)
    raise ValueError(f"Unknown optimizer {cfg.optimizer!r}")


def _build_scheduler(optimizer, cfg):
    name = cfg.scheduler.lower()
    if name == "none":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5)
    raise ValueError(f"Unknown scheduler {cfg.scheduler!r}")


class Trainer:
    def __init__(self, model, config, device, out_dir: str,
                 logger=None):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.logger = logger or setup_logger(
            "neuroseg.train", os.path.join(out_dir, "train.log"))
        self.seg_loss = build_loss(config.train).to(device)
        self.optimizer = _build_optimizer(model, config.train)
        self.scheduler = _build_scheduler(self.optimizer, config.train)
        self.use_amp = bool(config.train.amp and device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.state = TrainState()

    # -- per-batch loss -----------------------------------------------------------
    def _compute_loss(self, output, masks, labels):
        seg_logits = seg_logits_of(output)
        loss = self.seg_loss(seg_logits, masks)
        # Auxiliary detection loss only if the model has a real detection head.
        det_logit = detection_logit_of(output)
        if det_logit is not None and hasattr(output, "detection_logit"):
            det_loss = F.binary_cross_entropy_with_logits(
                det_logit.reshape(-1), labels.reshape(-1).float())
            loss = loss + 0.5 * det_loss
        return loss

    # -- epochs -------------------------------------------------------------------
    def _train_epoch(self) -> float:
        self.model.train()
        running, n = 0.0, 0
        for batch in self.train_loader:
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)
            labels = batch["label"].to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                output = self.model(images)
                loss = self._compute_loss(output, masks, labels)
            self.scaler.scale(loss).backward()
            if self.config.train.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.train.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            running += loss.item() * images.size(0)
            n += images.size(0)
        return running / max(n, 1)

    @torch.no_grad()
    def _validate(self) -> Dict[str, float]:
        self.model.eval()
        acc = MetricAccumulator()
        running, n = 0.0, 0
        for batch in self.val_loader:
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)
            labels = batch["label"].to(self.device)
            output = self.model(images)
            loss = self._compute_loss(output, masks, labels)
            running += loss.item() * images.size(0)
            n += images.size(0)
            probs = torch.sigmoid(seg_logits_of(output))
            det_logit = detection_logit_of(output)
            det_scores = torch.sigmoid(det_logit).reshape(-1).cpu().numpy()
            acc.add(probs.cpu().numpy(), masks.cpu().numpy(),
                    det_scores=det_scores, det_labels=labels.cpu().numpy())
        metrics = acc.compute()
        metrics["val_loss"] = running / max(n, 1)
        return metrics

    # -- driver -------------------------------------------------------------------
    def fit(self, train_loader: DataLoader, val_loader: DataLoader,
            max_epochs: Optional[int] = None) -> TrainState:
        self.train_loader = train_loader
        self.val_loader = val_loader
        epochs = max_epochs or self.config.train.epochs
        self.logger.info(
            "Starting training: %d epochs, %d train / %d val batches",
            epochs, len(train_loader), len(val_loader))

        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch()
            val = self._validate()
            lr = self.optimizer.param_groups[0]["lr"]
            self._step_scheduler(val["dice"])

            self.state.history["train_loss"].append(train_loss)
            self.state.history["val_loss"].append(val["val_loss"])
            self.state.history["val_dice"].append(val["dice"])
            self.state.history["lr"].append(lr)
            self.logger.info(
                "epoch %3d | train %.4f | val %.4f | Dice %.4f | "
                "det-AUC %.3f | lr %.2e",
                epoch, train_loss, val["val_loss"], val["dice"],
                val.get("det_roc_auc", float("nan")), lr)

            improved = val["dice"] > self.state.best_metric + 1e-4
            if improved:
                self.state.best_metric = val["dice"]
                self.state.best_epoch = epoch
                self.state.epochs_without_improvement = 0
                save_checkpoint(
                    os.path.join(self.out_dir, "best.pt"), self.model,
                    self.config.to_dict(), epoch, val, self.optimizer)
            else:
                self.state.epochs_without_improvement += 1

            if (self.config.train.early_stopping_patience > 0 and
                    self.state.epochs_without_improvement >=
                    self.config.train.early_stopping_patience):
                self.logger.info(
                    "Early stopping at epoch %d (best Dice %.4f @ epoch %d)",
                    epoch, self.state.best_metric, self.state.best_epoch)
                break

        save_checkpoint(os.path.join(self.out_dir, "last.pt"), self.model,
                        self.config.to_dict(), epoch, val, self.optimizer)
        return self.state

    def _step_scheduler(self, monitor: float) -> None:
        if self.scheduler is None:
            return
        if isinstance(self.scheduler,
                      torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(monitor)
        else:
            self.scheduler.step()
