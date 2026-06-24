"""Figure generation for the paper: segmentation overlays, uncertainty maps,
Grad-CAM saliency, and robustness degradation curves.

All functions use a non-interactive Matplotlib backend so they work headless on
a server or in CI.  Figures are the actual deliverables a student drops into a
science-fair poster, so each is labeled and self-contained.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def save_segmentation_overlay(image: np.ndarray, gt_mask: np.ndarray,
                              pred_mask: np.ndarray, path: str,
                              modality_index: int = 3,
                              title: str = "") -> None:
    """Show a backbone modality with ground-truth (green) and prediction (red).

    image : (C,H,W); modality_index selects the channel to display (FLAIR=3 by
    default, where edema/whole-tumor is most conspicuous).
    """
    _ensure_dir(path)
    bg = image[modality_index]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(bg, cmap="gray"); axes[0].set_title("MRI (FLAIR)")
    axes[1].imshow(bg, cmap="gray"); axes[1].imshow(_mask_rgba(gt_mask, (0, 1, 0)))
    axes[1].set_title("Ground truth")
    axes[2].imshow(bg, cmap="gray"); axes[2].imshow(_mask_rgba(pred_mask, (1, 0, 0)))
    axes[2].set_title("Prediction")
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_uncertainty_panel(image: np.ndarray, mean_prob: np.ndarray,
                           uncertainty: np.ndarray, gt_mask: np.ndarray,
                           path: str, modality_index: int = 3) -> None:
    """Four-up panel: MRI, mean prediction, predictive uncertainty, ground truth.

    The key scientific figure: uncertainty should be highest at tumor boundaries
    and in ambiguous regions, demonstrating the model "knows what it doesn't
    know".
    """
    _ensure_dir(path)
    bg = image[modality_index]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(bg, cmap="gray"); axes[0].set_title("MRI (FLAIR)")
    im1 = axes[1].imshow(mean_prob, cmap="viridis", vmin=0, vmax=1)
    axes[1].set_title("Mean tumor prob.")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    im2 = axes[2].imshow(uncertainty, cmap="magma")
    axes[2].set_title("Predictive uncertainty")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)
    axes[3].imshow(bg, cmap="gray"); axes[3].imshow(_mask_rgba(gt_mask, (0, 1, 0)))
    axes[3].set_title("Ground truth")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_gradcam(image: np.ndarray, cam: np.ndarray, path: str,
                 modality_index: int = 3, title: str = "Grad-CAM") -> None:
    """Overlay a Grad-CAM heatmap (already normalized to [0,1]) on the MRI."""
    _ensure_dir(path)
    bg = image[modality_index]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(bg, cmap="gray")
    ax.imshow(cam, cmap="jet", alpha=0.45)
    ax.set_title(title)
    ax.axis("off")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_robustness_curve(severities: Sequence[int],
                          curves: dict, path: str,
                          ylabel: str = "Dice", title: str = "Robustness") -> None:
    """Plot metric-vs-severity for each corruption (degradation curves)."""
    _ensure_dir(path)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, values in curves.items():
        ax.plot(list(severities), values, marker="o", label=name)
    ax.set_xlabel("Corruption severity")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_training_curves(history: dict, path: str) -> None:
    """Plot train/val loss and validation Dice across epochs."""
    _ensure_dir(path)
    fig, ax1 = plt.subplots(figsize=(7, 5))
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    ax1.plot(epochs, history.get("train_loss", []), "C0-", label="train loss")
    ax1.plot(epochs, history.get("val_loss", []), "C1-", label="val loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax2 = ax1.twinx()
    ax2.plot(epochs, history.get("val_dice", []), "C2--", label="val Dice")
    ax2.set_ylabel("Dice")
    ax1.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _mask_rgba(mask: np.ndarray, color: Sequence[float], alpha: float = 0.45):
    """Build an RGBA overlay that is transparent where the mask is zero."""
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[0]
    rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = color
    rgba[..., 3] = (mask > 0.5).astype(np.float32) * alpha
    return rgba
