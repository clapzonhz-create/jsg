"""Grad-CAM explainability for the segmentation network.

Grad-CAM (Selvaraju et al., 2017) was designed for classification, where the
target is a single class score.  For *segmentation* there is no single score, so
we use the now-standard Seg-Grad-CAM formulation (Vinogradova et al., 2020): the
target is the sum of the tumor-class logits over a region of interest (by
default the predicted tumor mask).  The resulting heatmap answers "which input
regions and which deep features drove the model to call this area tumor?", which
is exactly the explainability evidence a reviewer wants to see — e.g. confirming
the model attends to the lesion and not to a scanner artifact.

Implementation: forward hooks capture the activations of a target convolutional
layer, backward hooks capture the gradients flowing into it, and the CAM is the
ReLU of the gradient-weighted activation sum, upsampled to the input size.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuroseg.models import seg_logits_of


class GradCAM:
    """Grad-CAM/Seg-Grad-CAM for a single target layer.

    Parameters
    ----------
    model : the network (baseline UNet or AttentionUNet).
    target_layer : the conv layer to explain.  Use a deep layer (e.g. the
        bottleneck or the last decoder block) for semantically meaningful maps;
        ``find_last_conv`` picks a reasonable default.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd = target_layer.register_forward_hook(self._save_activation)
        # full backward hook captures grad w.r.t. the layer output
        self._bwd = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self._activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def remove(self) -> None:
        self._fwd.remove()
        self._bwd.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    def __call__(self, image: torch.Tensor,
                 roi: Optional[torch.Tensor] = None) -> np.ndarray:
        """Return a (H, W) CAM in [0, 1] for one input image.

        image : (C, H, W) or (1, C, H, W).
        roi   : optional (H, W) boolean mask restricting the target region;
                defaults to the model's own predicted tumor mask.
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        device = next(self.model.parameters()).device
        image = image.to(device)

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = seg_logits_of(self.model(image))      # (1, C, H, W)
        tumor_logits = logits[:, 0]                    # (1, H, W)

        if roi is None:
            roi = (torch.sigmoid(tumor_logits) > 0.5).float()
        else:
            roi = roi.to(device).float()
        # Seg-Grad-CAM target: total tumor-class evidence inside the ROI.  If the
        # ROI is empty, fall back to the whole slice so we still get a signal.
        if roi.sum() > 0:
            target = (tumor_logits * roi).sum()
        else:
            target = tumor_logits.sum()
        target.backward()

        acts = self._activations          # (1, K, h, w)
        grads = self._gradients           # (1, K, h, w)
        if acts is None or grads is None:
            raise RuntimeError("Hooks did not capture activations/gradients.")
        weights = grads.mean(dim=(2, 3), keepdim=True)        # global-avg-pooled
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))  # (1,1,h,w)
        cam = F.interpolate(cam, size=image.shape[-2:],
                            mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam


def find_last_conv(model: nn.Module) -> nn.Module:
    """Return the last Conv2d in the network (a sensible Grad-CAM target).

    For an encoder-decoder this is in the final decoder block, giving
    full-resolution, lesion-localized maps.
    """
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise ValueError("No Conv2d layer found in model.")
    return last


def find_bottleneck_conv(model: nn.Module) -> nn.Module:
    """Return the last conv of the bottleneck if present, else the last conv.

    Bottleneck CAMs are coarser but more semantic; offered as an alternative
    target so the paper can compare shallow vs deep explanations.
    """
    if hasattr(model, "bottleneck"):
        convs: List[nn.Module] = [m for m in model.bottleneck.modules()
                                  if isinstance(m, nn.Conv2d)]
        if convs:
            return convs[-1]
    return find_last_conv(model)
