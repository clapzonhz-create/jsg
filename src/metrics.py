"""Evaluation metrics tuned for a screening context.

Accuracy alone is misleading on imbalanced medical data (a model that always
says "no tumor" can look 95% accurate). We report ROC-AUC, PR-AUC, and
sensitivity/specificity at an explicit operating point, plus a calibration
error so a reported "85% probability" actually means something.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def youden_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Threshold maximizing sensitivity + specificity - 1."""
    fpr, tpr, thr = roc_curve(y_true, y_score)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """ECE: average gap between confidence and accuracy across probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob > lo) & (y_prob <= hi)
        if not mask.any():
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(conf - acc)
    return float(ece)


def binary_report(
    y_true: np.ndarray, y_prob_pos: np.ndarray, threshold: float
) -> Dict[str, float]:
    """Sensitivity, specificity, PPV, NPV at a fixed threshold + AUCs."""
    y_pred = (y_prob_pos >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    out = {
        "threshold": float(threshold),
        "sensitivity_recall": sens,
        "specificity": spec,
        "ppv_precision": ppv,
        "npv": npv,
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "ece": expected_calibration_error(y_true, y_prob_pos),
    }
    # AUCs need both classes present.
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob_pos))
        out["pr_auc"] = float(average_precision_score(y_true, y_prob_pos))
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out


def bootstrap_ci(
    y_true: np.ndarray, y_prob_pos: np.ndarray, metric: str, threshold: float,
    n_boot: int = 1000, seed: int = 0,
) -> List[float]:
    """95% CI for a metric via patient-resampling bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_prob_pos[idx]
        if len(np.unique(yt)) < 2:
            continue
        rep = binary_report(yt, yp, threshold)
        if not np.isnan(rep.get(metric, float("nan"))):
            vals.append(rep[metric])
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
