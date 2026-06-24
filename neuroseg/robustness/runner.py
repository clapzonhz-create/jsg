"""Drive the robustness experiment: evaluate a model across corruptions and
severities, recording both accuracy degradation and uncertainty response.

The central scientific question this answers: *as the input degrades, does the
model's Dice drop gracefully, and does its Monte-Carlo uncertainty rise?*  A
trustworthy system should become measurably less confident on harder inputs.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from neuroseg.evaluation.metrics import MetricAccumulator
from neuroseg.models import detection_logit_of, seg_logits_of
from neuroseg.robustness.corruptions import apply_corruption
from neuroseg.uncertainty.mc_dropout import enable_mc_dropout
from neuroseg.evaluation.evaluate import _binary_entropy


class CorruptedDataset(Dataset):
    """Wrap a dataset and corrupt each image on access (masks left intact)."""

    def __init__(self, base: Dataset, corruption: str, severity: int, seed: int = 0):
        self.base = base
        self.corruption = corruption
        self.severity = severity
        self.seed = seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]
        rng = np.random.default_rng(self.seed * 7919 + idx)
        sample = dict(sample)
        sample["image"] = apply_corruption(
            sample["image"], self.corruption, self.severity, rng)
        return sample


@torch.no_grad()
def _eval_with_uncertainty(model, loader, device, mc_samples: int):
    acc = MetricAccumulator()
    unc = []
    if mc_samples > 0:
        enable_mc_dropout(model)
    else:
        model.eval()
    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"][:, 0].cpu().numpy()
        labels = batch["label"].cpu().numpy()
        if mc_samples > 0:
            acc_sum = None
            for _ in range(mc_samples):
                p = torch.sigmoid(seg_logits_of(model(images)))[:, 0].cpu().numpy()
                acc_sum = p if acc_sum is None else acc_sum + p
            probs = acc_sum / mc_samples
            unc.append(float(_binary_entropy(probs).mean()))
            det = torch.sigmoid(detection_logit_of(model(images))).reshape(-1).cpu().numpy()
        else:
            out = model(images)
            probs = torch.sigmoid(seg_logits_of(out))[:, 0].cpu().numpy()
            det = torch.sigmoid(detection_logit_of(out)).reshape(-1).cpu().numpy()
        acc.add(probs, masks, det_scores=det, det_labels=labels)
    res = acc.compute()
    if unc:
        res["mean_uncertainty"] = float(np.mean(unc))
    return res


def run_robustness(model, base_dataset, device, corruptions: List[str],
                   severities: List[int], batch_size: int = 16,
                   mc_samples: int = 0, num_workers: int = 0,
                   clean_baseline: bool = True) -> Dict:
    """Return nested results: {corruption: {'dice': [...], 'mean_uncertainty': [...]}}.

    Also includes a ``clean`` entry (severity 0) so degradation is measured
    relative to undegraded performance.
    """
    results: Dict[str, Dict[str, List[float]]] = {}

    if clean_baseline:
        clean_loader = DataLoader(base_dataset, batch_size=batch_size,
                                  num_workers=num_workers)
        results["clean"] = _eval_with_uncertainty(model, clean_loader, device, mc_samples)

    for corruption in corruptions:
        dice_curve, unc_curve, auc_curve = [], [], []
        for sev in severities:
            ds = CorruptedDataset(base_dataset, corruption, sev)
            loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
            res = _eval_with_uncertainty(model, loader, device, mc_samples)
            dice_curve.append(res["dice"])
            auc_curve.append(res.get("det_roc_auc", float("nan")))
            unc_curve.append(res.get("mean_uncertainty", float("nan")))
        results[corruption] = {
            "severities": list(severities),
            "dice": dice_curve,
            "det_roc_auc": auc_curve,
            "mean_uncertainty": unc_curve,
        }
    return results
