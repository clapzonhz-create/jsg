"""Metrics and the evaluation driver."""

from neuroseg.evaluation.evaluate import evaluate_model
from neuroseg.evaluation.metrics import (
    Confusion,
    MetricAccumulator,
    dice_coefficient,
    iou_score,
)

__all__ = [
    "evaluate_model",
    "MetricAccumulator",
    "Confusion",
    "dice_coefficient",
    "iou_score",
]
