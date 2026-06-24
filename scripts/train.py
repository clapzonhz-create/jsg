#!/usr/bin/env python3
"""Train a model (baseline U-Net or improved Attention U-Net).

Examples
--------
Smoke-test the full pipeline on synthetic phantoms (no download, seconds):

    python -m scripts.train --config configs/improved.yaml \
        --set data.dataset=synthetic train.epochs=2 --quick

Train the improved model on real BraTS data you have prepared:

    python -m scripts.train --config configs/improved.yaml \
        --set data.dataset=brats data.root=/path/to/BraTS
"""

from __future__ import annotations

import argparse
import json
import os

from neuroseg.config import load_config
from neuroseg.data.build import build_dataloaders
from neuroseg.models import build_model
from neuroseg.training import Trainer
from neuroseg.utils import get_device, seed_everything, setup_logger
from neuroseg.utils.visualize import save_training_curves
from scripts._cli import add_common_args, apply_overrides, count_params


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--quick", action="store_true",
                        help="Tiny run for CI/smoke-testing (few epochs, small data).")
    args = parser.parse_args()

    cfg = load_config(args.config, apply_overrides(args.set))
    if args.quick:
        cfg.train.epochs = min(cfg.train.epochs, 2)
        cfg.train.batch_size = min(cfg.train.batch_size, 8)
        cfg.train.early_stopping_patience = 0

    seed_everything(cfg.train.seed)
    device = get_device(cfg.device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    logger = setup_logger("neuroseg", os.path.join(cfg.out_dir, "run.log"))
    logger.info("Device: %s | experiment: %s", device, cfg.experiment)

    cfg.save(os.path.join(cfg.out_dir, "config.yaml"))
    train_loader, val_loader, _ = build_dataloaders(cfg)

    model = build_model(cfg.model)
    logger.info("Model '%s' with %.2fM trainable parameters",
                cfg.model.name, count_params(model) / 1e6)

    trainer = Trainer(model, cfg, device, cfg.out_dir, logger=logger)
    state = trainer.fit(train_loader, val_loader)

    save_training_curves(state.history, os.path.join(cfg.out_dir, "training_curves.png"))
    with open(os.path.join(cfg.out_dir, "history.json"), "w") as fh:
        json.dump(state.history, fh, indent=2)
    logger.info("Best val Dice %.4f at epoch %d. Checkpoint: %s",
                state.best_metric, state.best_epoch,
                os.path.join(cfg.out_dir, "best.pt"))


if __name__ == "__main__":
    main()
