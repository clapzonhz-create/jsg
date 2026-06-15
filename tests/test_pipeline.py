"""End-to-end smoke tests on synthetic data. Run with: pytest -q  (or python -m tests.test_pipeline)

These verify the plumbing works — NOT that the model is clinically useful.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_data(root: str) -> None:
    subprocess.run(
        [sys.executable, "scripts/make_synthetic_data.py", "--out", root,
         "--classes", "glioma", "no_tumor", "--per-class", "40", "--size", "64",
         "--patients", "8"],
        cwd=REPO, check=True,
    )


def test_patient_level_split_has_no_leakage():
    from src.data import make_dataloaders
    from src.utils import load_config

    with tempfile.TemporaryDirectory() as tmp:
        data_root = os.path.join(tmp, "synth")
        _make_data(data_root)
        cfg = load_config(os.path.join(REPO, "configs", "default.yaml"))
        cfg["data"]["image_size"] = 64
        cfg["data"]["num_workers"] = 0
        cfg["train"]["batch_size"] = 8
        loaders, class_to_idx = make_dataloaders(cfg, data_root)

        def patients(split):
            ids = set()
            for path, _ in loaders[split].dataset.samples:
                base = os.path.basename(path)
                ids.add(base.split("_")[0])
            return ids

        train_p, val_p, test_p = patients("train"), patients("val"), patients("test")
        assert train_p and val_p and test_p, "every split should be non-empty"
        assert not (train_p & test_p), "patient leaked between train and test"
        assert not (train_p & val_p), "patient leaked between train and val"


def test_model_builds_and_forwards():
    from src.model import build_model

    model = build_model("simplecnn", num_classes=2, pretrained=False, dropout=0.1)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 2)


def test_metrics_are_sane():
    from src.metrics import binary_report

    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])  # perfectly separable
    rep = binary_report(y_true, y_prob, threshold=0.5)
    assert rep["roc_auc"] == 1.0
    assert rep["sensitivity_recall"] == 1.0
    assert rep["specificity"] == 1.0


def test_train_smoke_runs():
    with tempfile.TemporaryDirectory() as tmp:
        data_root = os.path.join(tmp, "synth")
        out_dir = os.path.join(tmp, "runs")
        _make_data(data_root)
        result = subprocess.run(
            [sys.executable, "-m", "src.train", "--config", "configs/default.yaml",
             "--data-root", data_root, "--quick", "--epochs", "1",
             "--arch", "simplecnn", "--out-dir", out_dir],
            cwd=REPO, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stderr
        assert os.path.exists(os.path.join(out_dir, "best.pt"))


if __name__ == "__main__":
    test_patient_level_split_has_no_leakage()
    test_model_builds_and_forwards()
    test_metrics_are_sane()
    test_train_smoke_runs()
    print("All smoke tests passed.")
