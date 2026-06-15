"""End-to-end evaluation of a trained model on a dataset.

Produces the table of metrics reported in the paper (segmentation Dice/IoU,
voxel sensitivity/specificity; detection accuracy/sensitivity/specificity and
ROC-AUC).  Optionally runs the forward pass under Monte-Carlo dropout so that a
mean per-voxel uncertainty can be reported alongside accuracy — letting the
study correlate uncertainty with error.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from neuroseg.evaluation.metrics import MetricAccumulator
from neuroseg.models import detection_logit_of, seg_logits_of
from neuroseg.uncertainty.mc_dropout import enable_mc_dropout


@torch.no_grad()
def evaluate_model(model: torch.nn.Module, loader: DataLoader,
                   device: torch.device, mc_samples: int = 0,
                   seg_threshold: float = 0.5) -> Dict[str, float]:
    """Compute metrics over ``loader``.

    mc_samples : if > 0, predictions are averaged over this many MC-dropout
        passes and the mean predictive entropy is reported as ``mean_uncertainty``.
    """
    acc = MetricAccumulator(seg_threshold=seg_threshold)
    uncertainties = []
    correlation_pairs = []   # (per-slice mean uncertainty, per-slice error)

    if mc_samples > 0:
        enable_mc_dropout(model)
    else:
        model.eval()

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        labels = batch["label"].to(device)

        if mc_samples > 0:
            probs, entropy = _mc_forward(model, images, mc_samples)
            det_scores = _mc_detection(model, images, mc_samples)
        else:
            output = model(images)
            probs = torch.sigmoid(seg_logits_of(output))[:, 0].cpu().numpy()
            entropy = None
            det_scores = torch.sigmoid(
                detection_logit_of(output)).reshape(-1).cpu().numpy()

        masks_np = masks[:, 0].cpu().numpy()
        acc.add(probs, masks_np, det_scores=det_scores,
                det_labels=labels.cpu().numpy())

        if entropy is not None:
            uncertainties.append(float(entropy.mean()))
            # Per-slice error vs uncertainty (for the calibration analysis).
            for i in range(probs.shape[0]):
                err = float(np.mean((probs[i] >= seg_threshold) != (masks_np[i] > 0.5)))
                correlation_pairs.append((float(entropy[i].mean()), err))

    results = acc.compute()
    if uncertainties:
        results["mean_uncertainty"] = float(np.mean(uncertainties))
        results["uncertainty_error_corr"] = _safe_corr(correlation_pairs)
    return results


def _mc_forward(model, images, n):
    acc_sum = None
    acc_ent = None
    for _ in range(n):
        output = model(images)
        p = torch.sigmoid(seg_logits_of(output))[:, 0].cpu().numpy()
        acc_sum = p if acc_sum is None else acc_sum + p
        e = _binary_entropy(p)
        acc_ent = e if acc_ent is None else acc_ent + e
    mean = acc_sum / n
    entropy = _binary_entropy(mean)            # total uncertainty of the mean
    return mean, entropy


def _mc_detection(model, images, n):
    acc = None
    for _ in range(n):
        d = torch.sigmoid(detection_logit_of(model(images))).reshape(-1).cpu().numpy()
        acc = d if acc is None else acc + d
    return acc / n


def _binary_entropy(p, eps=1e-7):
    p = np.clip(p, eps, 1 - eps)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def _safe_corr(pairs):
    """Pearson correlation between per-slice uncertainty and error.

    A positive value is the desirable property: the model is more uncertain
    exactly where it is more likely to be wrong.
    """
    if len(pairs) < 3:
        return float("nan")
    u = np.array([p[0] for p in pairs])
    e = np.array([p[1] for p in pairs])
    if u.std() < 1e-9 or e.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(u, e)[0, 1])
