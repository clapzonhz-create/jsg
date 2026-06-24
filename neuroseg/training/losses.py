"""Segmentation loss functions.

Brain-tumor segmentation is severely class-imbalanced (tumor voxels are a tiny
fraction of the brain), which is why a plain pixel-wise BCE under-segments.  We
provide the standard region-overlap losses used in the BraTS literature and a
combined loss that pairs a region term (Dice/Tversky) with a pixel term (BCE)
for stable optimization.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _flatten_probs(logits: torch.Tensor, targets: torch.Tensor):
    """Sigmoid-activate logits and flatten per-sample for region losses."""
    probs = torch.sigmoid(logits)
    b = probs.shape[0]
    return probs.reshape(b, -1), targets.reshape(b, -1)


class DiceLoss(nn.Module):
    """Soft Dice loss = 1 - Dice coefficient (differentiable).

    The smoothing constant avoids a divide-by-zero when both prediction and
    target are empty (a tumor-free slice), in which case the loss is ~0.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p, t = _flatten_probs(logits, targets)
        inter = (p * t).sum(dim=1)
        union = p.sum(dim=1) + t.sum(dim=1)
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return (1 - dice).mean()


class TverskyLoss(nn.Module):
    """Generalized Dice with asymmetric penalties (Salehi et al., 2017).

    ``beta`` > 0.5 penalizes false negatives more than false positives, which is
    desirable for tumor detection where a missed lesion is the costlier error.
    """

    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p, t = _flatten_probs(logits, targets)
        tp = (p * t).sum(dim=1)
        fp = (p * (1 - t)).sum(dim=1)
        fn = ((1 - p) * t).sum(dim=1)
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        return (1 - tversky).mean()


class FocalTverskyLoss(nn.Module):
    """Focal Tversky loss — focuses learning on hard, small lesions."""

    def __init__(self, alpha: float = 0.3, beta: float = 0.7, gamma: float = 0.75):
        super().__init__()
        self.tversky = TverskyLoss(alpha, beta)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        tv = self.tversky(logits, targets)
        return tv.pow(self.gamma)


class DiceBCELoss(nn.Module):
    """Weighted sum of soft-Dice (region) and BCE (pixel) losses.

    This is the default recipe: BCE provides smooth, well-conditioned gradients
    everywhere while Dice directly optimizes the overlap metric we report.
    """

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0,
                 pos_weight: float | None = None):
        super().__init__()
        self.dice = DiceLoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.register_buffer(
            "pos_weight",
            torch.tensor([pos_weight]) if pos_weight is not None else None,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets,
            pos_weight=self.pos_weight.to(logits.device)
            if self.pos_weight is not None else None,
        )
        return self.dice_weight * self.dice(logits, targets) + self.bce_weight * bce


def build_loss(train_cfg) -> nn.Module:
    """Construct a loss module from a :class:`neuroseg.config.TrainConfig`."""
    name = train_cfg.loss.lower()
    if name == "dice":
        return DiceLoss()
    if name == "bce":
        return _BCEWrap()
    if name == "dice_bce":
        return DiceBCELoss(train_cfg.dice_weight, train_cfg.bce_weight)
    if name in ("focal_tversky", "focal"):
        return FocalTverskyLoss()
    raise ValueError(f"Unknown loss: {train_cfg.loss!r}")


class _BCEWrap(nn.Module):
    def forward(self, logits, targets):
        return F.binary_cross_entropy_with_logits(logits, targets)
