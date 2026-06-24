"""Reusable network building blocks shared by both models."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """(Conv -> Norm -> activation) x2 with optional spatial dropout.

    GroupNorm is used instead of BatchNorm because medical-imaging batches are
    small (large 3-D-derived slices, limited GPU memory); GroupNorm is batch-size
    independent and is the common choice in BraTS U-Net baselines.

    ``Dropout2d`` (channel dropout) is what makes the improved model amenable to
    Monte-Carlo dropout: leaving it active at inference time turns the network
    into an approximate Bayesian model.
    """

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0,
                 groups: int = 8):
        super().__init__()
        g1 = min(groups, out_ch)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_safe_groups(g1, out_ch), out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_safe_groups(g1, out_ch), out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al., 2018, "Attention U-Net").

    The gate learns to suppress skip-connection features in irrelevant regions,
    letting the decoder focus on the tumor.  ``g`` is the coarser gating signal
    from the decoder; ``x`` is the encoder skip feature being filtered.
    """

    def __init__(self, f_g: int, f_x: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, 1, bias=True),
            nn.GroupNorm(_safe_groups(8, f_int), f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_x, f_int, 1, bias=True),
            nn.GroupNorm(_safe_groups(8, f_int), f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        attn = self.relu(self.w_g(g) + self.w_x(x))
        attn = self.psi(attn)              # (B,1,H,W) gate in [0,1]
        return x * attn


def _safe_groups(requested: int, channels: int) -> int:
    """Largest divisor of ``channels`` that is <= requested (>=1)."""
    g = min(requested, channels)
    while g > 1 and channels % g != 0:
        g -= 1
    return max(g, 1)
