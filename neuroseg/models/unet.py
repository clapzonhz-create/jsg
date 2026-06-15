"""Baseline 2-D U-Net (Ronneberger et al., 2015).

This is the control model in the study: a standard encoder-decoder with skip
connections, no attention and no dropout.  Every architectural addition in the
improved model is measured *relative* to this baseline so the contribution of
each component (attention, MC-dropout) can be attributed.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from neuroseg.models.blocks import ConvBlock


class UNet(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 1,
                 base_channels: int = 32, depth: int = 4, dropout: float = 0.0):
        super().__init__()
        self.depth = depth
        self.out_channels = out_channels

        # Encoder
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

        # Bottleneck
        bott = base_channels * (2 ** depth)
        self.bottleneck = ConvBlock(ch, bott, dropout=dropout)

        # Decoder
        self.upconvs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        ch = bott
        for d in reversed(range(depth)):
            skip = widths[d]
            self.upconvs.append(nn.ConvTranspose2d(ch, skip, 2, stride=2))
            self.dec_blocks.append(ConvBlock(skip * 2, skip, dropout=dropout))
            ch = skip

        self.head = nn.Conv2d(ch, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block, pool in zip(self.enc_blocks, self.pools):
            x = block(x)
            skips.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        for up, block, skip in zip(self.upconvs, self.dec_blocks, reversed(skips)):
            x = up(x)
            x = _match_and_cat(x, skip)
            x = block(x)
        return self.head(x)               # raw logits (B, out_channels, H, W)


def _match_and_cat(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    """Concatenate decoder feature with skip, fixing off-by-one size mismatches.

    Transposed convolutions can produce a feature one pixel off from the skip
    when the input size is not a clean power of two; we center-pad/crop to keep
    the network robust to arbitrary ``image_size``.
    """
    if x.shape[-2:] != skip.shape[-2:]:
        dh = skip.shape[-2] - x.shape[-2]
        dw = skip.shape[-1] - x.shape[-1]
        x = nn.functional.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
    return torch.cat([x, skip], dim=1)
