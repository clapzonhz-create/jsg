"""Device selection, checkpointing and logging helpers."""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch


def get_device(preference: str = "auto") -> torch.device:
    """Resolve a device string ('auto'/'cpu'/'cuda') to a torch.device."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def setup_logger(name: str = "neuroseg", logfile: Optional[str] = None,
                 level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                            datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if logfile:
        os.makedirs(os.path.dirname(logfile) or ".", exist_ok=True)
        fh = logging.FileHandler(logfile)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def save_checkpoint(path: str, model: torch.nn.Module, config: dict,
                    epoch: int, metrics: dict,
                    optimizer: Optional[torch.optim.Optimizer] = None) -> None:
    """Persist weights + the exact config + metrics for full reproducibility."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "config": config,
        "epoch": epoch,
        "metrics": metrics,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(path: str, map_location: str = "cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)
