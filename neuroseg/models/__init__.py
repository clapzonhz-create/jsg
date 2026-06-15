"""Model architectures and a small factory keyed on the config."""

from __future__ import annotations

import torch.nn as nn

from neuroseg.models.attention_unet import AttentionUNet, SegOutput
from neuroseg.models.unet import UNet


def build_model(model_cfg) -> nn.Module:
    """Instantiate a model from a :class:`neuroseg.config.ModelConfig`."""
    name = model_cfg.name.lower()
    if name == "unet":
        return UNet(
            in_channels=model_cfg.in_channels,
            out_channels=model_cfg.out_channels,
            base_channels=model_cfg.base_channels,
            depth=model_cfg.depth,
            dropout=model_cfg.dropout,
        )
    if name in ("attention_unet", "attn_unet", "improved"):
        return AttentionUNet(
            in_channels=model_cfg.in_channels,
            out_channels=model_cfg.out_channels,
            base_channels=model_cfg.base_channels,
            depth=model_cfg.depth,
            dropout=model_cfg.dropout,
            use_attention=model_cfg.use_attention,
        )
    raise ValueError(f"Unknown model name: {model_cfg.name!r}")


def seg_logits_of(output) -> "torch.Tensor":  # noqa: F821
    """Normalize the two possible forward-return types to segmentation logits.

    The baseline ``UNet`` returns a raw tensor; the improved ``AttentionUNet``
    returns a :class:`SegOutput`.  Centralizing this lets training / evaluation
    code stay model-agnostic.
    """
    if isinstance(output, SegOutput):
        return output.segmentation_logits
    return output


def detection_logit_of(output):
    """Return the slice-level detection logit, deriving one if absent.

    For the baseline (segmentation-only) model we derive a detection score from
    the maximum tumor logit over the slice — a reasonable max-pooling readout of
    "is there any tumor evidence anywhere?".
    """
    if isinstance(output, SegOutput):
        return output.detection_logit
    # output: (B, C, H, W) -> global max over space of the (first) tumor channel
    b = output.shape[0]
    return output[:, :1].reshape(b, -1).max(dim=1, keepdim=True).values


__all__ = [
    "UNet",
    "AttentionUNet",
    "SegOutput",
    "build_model",
    "seg_logits_of",
    "detection_logit_of",
]
