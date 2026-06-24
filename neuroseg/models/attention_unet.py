"""Improved model: an Attention U-Net with Monte-Carlo dropout and an auxiliary
detection head.

This is the experimental model in the study.  Relative to the baseline it adds:

* **Attention gates** on every skip connection so the decoder can suppress
  irrelevant healthy tissue and focus on the lesion (improves boundary Dice).
* **Spatial dropout** kept *active at inference* to perform Monte-Carlo dropout,
  yielding both a mean prediction and a per-voxel predictive-uncertainty map
  (Gal & Ghahramani, 2016).
* **An auxiliary classification head** off the bottleneck that produces a
  slice-level tumor-present probability.  This makes the single network solve
  both the *detection* and the *segmentation* task, and supplies the score used
  for the ROC-AUC / sensitivity / specificity detection metrics.

The class deliberately exposes ``segmentation_logits`` and ``detection_logit``
separately so downstream code (uncertainty, Grad-CAM, evaluation) can target the
appropriate output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn

from neuroseg.models.blocks import AttentionGate, ConvBlock
from neuroseg.models.unet import _match_and_cat


@dataclass
class SegOutput:
    """Container for the model's two task outputs."""

    segmentation_logits: torch.Tensor       # (B, num_classes, H, W)
    detection_logit: torch.Tensor           # (B, 1) slice-level tumor presence


class AttentionUNet(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 1,
                 base_channels: int = 32, depth: int = 4, dropout: float = 0.2,
                 use_attention: bool = True):
        super().__init__()
        self.depth = depth
        self.out_channels = out_channels
        self.dropout_rate = dropout
        self.use_attention = use_attention

        self.enc_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch = in_channels
        widths: List[int] = []
        for d in range(depth):
            out = base_channels * (2 ** d)
            self.enc_blocks.append(ConvBlock(ch, out, dropout=dropout))
            self.pools.append(nn.MaxPool2d(2))
            widths.append(out)
            ch = out

        bott = base_channels * (2 ** depth)
        self.bottleneck = ConvBlock(ch, bott, dropout=dropout)

        # Auxiliary detection head: global pooling of bottleneck features.
        self.detect_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(bott, 1),
        )

        self.upconvs = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        ch = bott
        for d in reversed(range(depth)):
            skip = widths[d]
            self.upconvs.append(nn.ConvTranspose2d(ch, skip, 2, stride=2))
            self.gates.append(
                AttentionGate(f_g=skip, f_x=skip, f_int=max(skip // 2, 1))
                if use_attention else None
            )
            self.dec_blocks.append(ConvBlock(skip * 2, skip, dropout=dropout))
            ch = skip

        self.head = nn.Conv2d(ch, out_channels, 1)

    def forward(self, x: torch.Tensor) -> SegOutput:
        skips = []
        for block, pool in zip(self.enc_blocks, self.pools):
            x = block(x)
            skips.append(x)
            x = pool(x)
        x = self.bottleneck(x)

        detection_logit = self.detect_head(x)

        for up, gate, block, skip in zip(
            self.upconvs, self.gates, self.dec_blocks, reversed(skips)
        ):
            x = up(x)
            if gate is not None:
                skip = gate(x if x.shape[-2:] == skip.shape[-2:] else
                            _resize_to(x, skip), skip)
            x = _match_and_cat(x, skip)
            x = block(x)
        seg_logits = self.head(x)
        return SegOutput(segmentation_logits=seg_logits,
                         detection_logit=detection_logit)


def _resize_to(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Bilinearly resize the gating signal to match the skip's spatial size."""
    return nn.functional.interpolate(
        x, size=ref.shape[-2:], mode="bilinear", align_corners=False
    )
