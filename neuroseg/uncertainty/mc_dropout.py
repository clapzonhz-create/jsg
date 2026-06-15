"""Monte-Carlo dropout for predictive uncertainty (Gal & Ghahramani, 2016).

Standard dropout is a regularizer that is switched *off* at test time.  MC
dropout instead keeps dropout *on* at test time and runs ``T`` stochastic
forward passes; the mean of the resulting probability maps is the prediction and
their dispersion estimates the model's epistemic uncertainty — an approximation
to Bayesian inference over the network weights.

We report two complementary uncertainty maps per slice:

* **predictive entropy** of the mean probability — total uncertainty.
* **mutual information** (a.k.a. BALD) — the epistemic part, i.e. disagreement
  between the stochastic passes.  High mutual information flags inputs that are
  genuinely out-of-distribution rather than merely near a decision boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from neuroseg.models import detection_logit_of, seg_logits_of


def enable_mc_dropout(model: nn.Module) -> int:
    """Put the model in eval mode but re-activate every dropout layer.

    Returns the number of dropout layers switched on (0 means the architecture
    has no dropout and MC sampling would be degenerate — a useful guard).
    """
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()
            n += 1
    return n


@dataclass
class MCResult:
    mean_prob: np.ndarray          # (H, W) mean tumor probability
    entropy: np.ndarray            # (H, W) predictive entropy (total uncertainty)
    mutual_info: np.ndarray        # (H, W) BALD epistemic uncertainty
    std: np.ndarray                # (H, W) std-dev of the sampled probabilities
    det_mean: float                # mean slice-level detection probability
    det_std: float                 # its std across passes


def _binary_entropy(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


@torch.no_grad()
def mc_predict(model: nn.Module, image: torch.Tensor, n_samples: int = 20,
               device: torch.device | None = None) -> MCResult:
    """Run ``n_samples`` stochastic passes for a single image.

    image : (C, H, W) or (1, C, H, W) tensor.
    """
    if image.dim() == 3:
        image = image.unsqueeze(0)
    device = device or next(model.parameters()).device
    image = image.to(device)

    n_active = enable_mc_dropout(model)
    if n_active == 0:
        # Fall back gracefully: a single deterministic pass with zero uncertainty.
        n_samples = 1

    seg_samples = []
    det_samples = []
    for _ in range(n_samples):
        output = model(image)
        seg_prob = torch.sigmoid(seg_logits_of(output))[0, 0]   # (H,W)
        seg_samples.append(seg_prob.cpu().numpy())
        det = detection_logit_of(output)
        det_samples.append(float(torch.sigmoid(det).reshape(-1)[0].cpu()))

    samples = np.stack(seg_samples, axis=0)        # (T, H, W)
    mean_prob = samples.mean(axis=0)
    std = samples.std(axis=0)

    # Total uncertainty: entropy of the mean prediction.
    entropy = _binary_entropy(mean_prob)
    # Expected entropy of individual passes (aleatoric component).
    expected_entropy = _binary_entropy(samples).mean(axis=0)
    # Mutual information / BALD = epistemic uncertainty.
    mutual_info = np.clip(entropy - expected_entropy, 0.0, None)

    det_arr = np.asarray(det_samples)
    return MCResult(
        mean_prob=mean_prob, entropy=entropy, mutual_info=mutual_info, std=std,
        det_mean=float(det_arr.mean()), det_std=float(det_arr.std()),
    )


@torch.no_grad()
def mc_predict_batch(model: nn.Module, images: torch.Tensor, n_samples: int = 20,
                     device: torch.device | None = None):
    """Vectorized MC dropout over a batch.

    Returns (mean_prob, entropy, mutual_info) each of shape (B, H, W).  Used by
    the evaluation pass so uncertainty can be summarized over a whole test set.
    """
    device = device or next(model.parameters()).device
    images = images.to(device)
    n_active = enable_mc_dropout(model)
    if n_active == 0:
        n_samples = 1

    acc_sum = None
    acc_entropy = None
    for _ in range(n_samples):
        output = model(images)
        prob = torch.sigmoid(seg_logits_of(output))[:, 0]      # (B,H,W)
        p = prob.cpu().numpy()
        acc_sum = p if acc_sum is None else acc_sum + p
        e = _binary_entropy(p)
        acc_entropy = e if acc_entropy is None else acc_entropy + e

    mean_prob = acc_sum / n_samples
    expected_entropy = acc_entropy / n_samples
    entropy = _binary_entropy(mean_prob)
    mutual_info = np.clip(entropy - expected_entropy, 0.0, None)
    return mean_prob, entropy, mutual_info
