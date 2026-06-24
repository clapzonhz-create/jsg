"""Segmentation and detection metrics.

Two families of metrics are reported because the framework solves two tasks:

* **Segmentation** (per-voxel): Dice, IoU, voxel accuracy, sensitivity
  (recall), specificity.  Dice is the primary BraTS metric.
* **Detection** (per-slice): accuracy, sensitivity, specificity and ROC-AUC of
  the slice-level "tumor present" decision.

All segmentation functions operate on binarized predictions except the AUC,
which needs continuous scores.  Counts are accumulated as confusion-matrix
entries so that per-slice metrics can be micro-averaged over a whole dataset in
a numerically stable way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

try:
    from sklearn.metrics import roc_auc_score
except Exception:  # pragma: no cover
    roc_auc_score = None


# --- low-level confusion counts ---------------------------------------------------
@dataclass
class Confusion:
    tp: float = 0.0
    fp: float = 0.0
    tn: float = 0.0
    fn: float = 0.0

    def update(self, pred: np.ndarray, target: np.ndarray) -> "Confusion":
        p = pred.astype(bool)
        t = target.astype(bool)
        self.tp += float(np.logical_and(p, t).sum())
        self.fp += float(np.logical_and(p, ~t).sum())
        self.tn += float(np.logical_and(~p, ~t).sum())
        self.fn += float(np.logical_and(~p, t).sum())
        return self

    # Standard epidemiological rates, with safe division.
    @property
    def sensitivity(self) -> float:           # recall / true-positive rate
        return _safe_div(self.tp, self.tp + self.fn)

    @property
    def specificity(self) -> float:           # true-negative rate
        return _safe_div(self.tn, self.tn + self.fp)

    @property
    def precision(self) -> float:
        return _safe_div(self.tp, self.tp + self.fp)

    @property
    def accuracy(self) -> float:
        return _safe_div(self.tp + self.tn, self.tp + self.tn + self.fp + self.fn)

    @property
    def dice(self) -> float:
        return _safe_div(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def iou(self) -> float:
        return _safe_div(self.tp, self.tp + self.fp + self.fn)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


# --- per-sample functional metrics ------------------------------------------------
def dice_coefficient(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Dice for a single (binarized) prediction/target pair.

    Returns 1.0 for the degenerate true-negative case (both empty), matching the
    convention that a correctly-predicted tumor-free slice is a perfect score.
    """
    p = pred.astype(bool)
    t = target.astype(bool)
    if p.sum() == 0 and t.sum() == 0:
        return 1.0
    inter = np.logical_and(p, t).sum()
    return float((2 * inter + smooth) / (p.sum() + t.sum() + smooth))


def iou_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    p = pred.astype(bool)
    t = target.astype(bool)
    if p.sum() == 0 and t.sum() == 0:
        return 1.0
    inter = np.logical_and(p, t).sum()
    union = np.logical_or(p, t).sum()
    return float((inter + smooth) / (union + smooth))


# --- dataset-level aggregator -----------------------------------------------------
class MetricAccumulator:
    """Accumulate segmentation + detection statistics over a dataset.

    Usage::

        acc = MetricAccumulator()
        for batch ...:
            acc.add(prob_maps, masks, det_scores, det_labels)
        results = acc.compute()
    """

    def __init__(self, seg_threshold: float = 0.5, det_threshold: float = 0.5):
        self.seg_threshold = seg_threshold
        self.det_threshold = det_threshold
        self.voxel_conf = Confusion()
        self.per_slice_dice: List[float] = []
        self.det_scores: List[float] = []
        self.det_labels: List[int] = []

    def add(self, prob_maps: np.ndarray, masks: np.ndarray,
            det_scores: np.ndarray | None = None,
            det_labels: np.ndarray | None = None) -> None:
        """Add a batch.

        prob_maps : (B, H, W) or (B,1,H,W) float in [0,1]
        masks     : same shape, binary
        det_scores: (B,) slice-level tumor probability (optional)
        det_labels: (B,) slice-level ground-truth presence (optional)
        """
        prob_maps = _squeeze_channel(prob_maps)
        masks = _squeeze_channel(masks)
        preds = (prob_maps >= self.seg_threshold)
        for i in range(prob_maps.shape[0]):
            self.voxel_conf.update(preds[i], masks[i] > 0.5)
            self.per_slice_dice.append(dice_coefficient(preds[i], masks[i] > 0.5))
        if det_scores is not None and det_labels is not None:
            self.det_scores.extend(np.asarray(det_scores).reshape(-1).tolist())
            self.det_labels.extend(
                np.asarray(det_labels).reshape(-1).astype(int).tolist()
            )

    def compute(self) -> Dict[str, float]:
        out: Dict[str, float] = {
            # Segmentation (voxel-level, micro-averaged)
            "dice": self.voxel_conf.dice,
            "iou": self.voxel_conf.iou,
            "voxel_accuracy": self.voxel_conf.accuracy,
            "seg_sensitivity": self.voxel_conf.sensitivity,
            "seg_specificity": self.voxel_conf.specificity,
            # Segmentation (mean over slices — the BraTS reporting convention)
            "mean_dice": float(np.mean(self.per_slice_dice)) if self.per_slice_dice else 0.0,
        }
        if self.det_labels:
            out.update(self._detection_metrics())
        return out

    def _detection_metrics(self) -> Dict[str, float]:
        scores = np.asarray(self.det_scores)
        labels = np.asarray(self.det_labels)
        preds = (scores >= self.det_threshold).astype(int)
        conf = Confusion().update(preds, labels)
        metrics = {
            "det_accuracy": conf.accuracy,
            "det_sensitivity": conf.sensitivity,
            "det_specificity": conf.specificity,
            "det_precision": conf.precision,
        }
        # ROC-AUC is undefined when only one class is present in the labels.
        if roc_auc_score is not None and len(np.unique(labels)) == 2:
            metrics["det_roc_auc"] = float(roc_auc_score(labels, scores))
        else:
            metrics["det_roc_auc"] = float("nan")
        return metrics


def _squeeze_channel(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return arr
