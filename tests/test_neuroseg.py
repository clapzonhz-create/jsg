"""End-to-end smoke + unit tests for the neuroseg framework.

These run on tiny synthetic phantoms in a few seconds on CPU, so they double as
a continuous-integration check that the *whole* pipeline (data -> model -> loss
-> train -> evaluate -> uncertainty -> Grad-CAM -> robustness) stays wired up.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neuroseg.config import Config, load_config
from neuroseg.data.datasets import SyntheticMRIDataset, split_indices
from neuroseg.data import preprocessing as pp
from neuroseg.data.synthetic import SynthParams, make_slice
from neuroseg.evaluation.metrics import (
    Confusion,
    MetricAccumulator,
    dice_coefficient,
)
from neuroseg.evaluation.evaluate import evaluate_model
from neuroseg.explainability import GradCAM, find_last_conv
from neuroseg.models import build_model, detection_logit_of, seg_logits_of
from neuroseg.robustness import apply_corruption, run_robustness
from neuroseg.robustness.corruptions import CORRUPTIONS
from neuroseg.training import Trainer
from neuroseg.training.losses import DiceLoss, build_loss
from neuroseg.uncertainty.mc_dropout import enable_mc_dropout, mc_predict
from neuroseg.utils import get_device, seed_everything

from torch.utils.data import DataLoader

SIZE = 32


def tiny_cfg(model_name="attention_unet", dropout=0.2, use_attention=True) -> Config:
    cfg = Config()
    cfg.data.dataset = "synthetic"
    cfg.data.image_size = SIZE
    cfg.model.name = model_name
    cfg.model.base_channels = 8
    cfg.model.depth = 3
    cfg.model.dropout = dropout
    cfg.model.use_attention = use_attention
    cfg.train.epochs = 1
    cfg.train.batch_size = 4
    cfg.train.amp = False
    cfg.train.early_stopping_patience = 0
    return cfg.sync_shapes()


# --- data / preprocessing ---------------------------------------------------------
def test_synthetic_slice_shapes_and_labels():
    rng = np.random.default_rng(0)
    img, label = make_slice(SynthParams(size=SIZE, tumor_prob=1.0), rng)
    assert img.shape == (4, SIZE, SIZE)
    assert label.shape == (SIZE, SIZE)
    assert set(np.unique(label)).issubset({0, 1, 2, 4})
    assert label.max() > 0  # tumor_prob=1 guarantees a tumor


def test_preprocessing_normalizes_to_zero_background():
    rng = np.random.default_rng(1)
    img, _ = make_slice(SynthParams(size=SIZE), rng)
    out = pp.preprocess_modalities(img, SIZE)
    assert out.shape == (4, SIZE, SIZE)
    assert np.isfinite(out).all()
    # Background (outside brain) must be exactly zero after masked z-scoring.
    assert np.isclose(out[0][0, 0], 0.0, atol=1e-5)


def test_dataset_contract_and_determinism():
    ds = SyntheticMRIDataset(8, size=SIZE, seed=5)
    a = ds[0]
    b = ds[0]
    assert a["image"].shape == (4, SIZE, SIZE)
    assert a["mask"].shape == (1, SIZE, SIZE)
    assert a["label"].ndim == 0
    assert torch.equal(a["image"], b["image"])  # same index -> same sample


def test_split_indices_disjoint():
    tr, va, te = split_indices(100, 0.15, 0.15, seed=0)
    allidx = np.concatenate([tr, va, te])
    assert len(np.unique(allidx)) == 100
    assert len(va) == 15 and len(te) == 15


# --- models -----------------------------------------------------------------------
@pytest.mark.parametrize("name", ["unet", "attention_unet"])
def test_model_forward_shapes(name):
    cfg = tiny_cfg(model_name=name)
    model = build_model(cfg.model)
    x = torch.randn(2, 4, SIZE, SIZE)
    out = model(x)
    seg = seg_logits_of(out)
    assert seg.shape == (2, 1, SIZE, SIZE)
    det = detection_logit_of(out)
    assert det.shape[0] == 2


def test_attention_unet_has_detection_head():
    cfg = tiny_cfg("attention_unet")
    out = build_model(cfg.model)(torch.randn(1, 4, SIZE, SIZE))
    assert hasattr(out, "detection_logit")


# --- losses / metrics -------------------------------------------------------------
def test_dice_loss_perfect_and_worst():
    logits_perfect = torch.full((1, 1, 8, 8), 10.0)
    target = torch.ones(1, 1, 8, 8)
    assert DiceLoss()(logits_perfect, target).item() < 0.01
    logits_wrong = torch.full((1, 1, 8, 8), -10.0)
    assert DiceLoss()(logits_wrong, target).item() > 0.9


def test_metric_accumulator_perfect_prediction():
    acc = MetricAccumulator()
    mask = np.zeros((2, 8, 8), dtype=np.float32)
    mask[:, 2:5, 2:5] = 1
    acc.add(mask.copy(), mask.copy(),
            det_scores=np.array([0.9, 0.9]), det_labels=np.array([1, 1]))
    res = acc.compute()
    assert res["dice"] > 0.99
    assert res["seg_sensitivity"] > 0.99


def test_confusion_rates():
    c = Confusion()
    pred = np.array([1, 1, 0, 0])
    target = np.array([1, 0, 0, 1])
    c.update(pred, target)
    assert c.tp == 1 and c.fp == 1 and c.tn == 1 and c.fn == 1
    assert abs(c.accuracy - 0.5) < 1e-9


def test_dice_coefficient_empty_case():
    z = np.zeros((8, 8))
    assert dice_coefficient(z, z) == 1.0


def test_build_loss_variants():
    cfg = tiny_cfg()
    for name in ["dice", "bce", "dice_bce", "focal_tversky"]:
        cfg.train.loss = name
        loss = build_loss(cfg.train)
        val = loss(torch.randn(2, 1, 8, 8), torch.zeros(2, 1, 8, 8))
        assert torch.isfinite(val)


# --- training ---------------------------------------------------------------------
def test_training_runs_and_improves_or_runs():
    seed_everything(0)
    cfg = tiny_cfg()
    device = get_device("cpu")
    model = build_model(cfg.model)
    train = SyntheticMRIDataset(16, size=SIZE, seed=1)
    val = SyntheticMRIDataset(8, size=SIZE, seed=2)
    tl = DataLoader(train, batch_size=4)
    vl = DataLoader(val, batch_size=4)
    trainer = Trainer(model, cfg, device, out_dir="/tmp/neuroseg_test_run")
    state = trainer.fit(tl, vl, max_epochs=1)
    assert len(state.history["train_loss"]) == 1
    assert np.isfinite(state.history["train_loss"][0])


# --- uncertainty ------------------------------------------------------------------
def test_mc_dropout_active_and_varies():
    cfg = tiny_cfg("attention_unet", dropout=0.5)
    model = build_model(cfg.model)
    n_active = enable_mc_dropout(model)
    assert n_active > 0  # improved model must have dropout layers
    image = torch.randn(4, SIZE, SIZE)
    res = mc_predict(model, image, n_samples=8, device=torch.device("cpu"))
    assert res.mean_prob.shape == (SIZE, SIZE)
    assert res.entropy.shape == (SIZE, SIZE)
    assert res.mutual_info.min() >= 0.0
    # With dropout=0.5 and random weights, samples should disagree somewhere.
    assert res.std.max() > 0.0


def test_baseline_has_no_dropout():
    cfg = tiny_cfg("unet", dropout=0.0)
    model = build_model(cfg.model)
    assert enable_mc_dropout(model) == 0


# --- explainability ---------------------------------------------------------------
def test_gradcam_output_range_and_shape():
    cfg = tiny_cfg("attention_unet")
    model = build_model(cfg.model)
    image = torch.randn(4, SIZE, SIZE)
    with GradCAM(model, find_last_conv(model)) as cam:
        heat = cam(image)
    assert heat.shape == (SIZE, SIZE)
    assert 0.0 <= heat.min() and heat.max() <= 1.0 + 1e-6


# --- robustness -------------------------------------------------------------------
@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_each_corruption_preserves_shape(name):
    image = torch.rand(4, SIZE, SIZE)
    out = apply_corruption(image, name, severity=3, rng=np.random.default_rng(0))
    assert out.shape == image.shape
    assert torch.isfinite(out).all()


def test_run_robustness_smoke():
    cfg = tiny_cfg("attention_unet")
    model = build_model(cfg.model)
    test = SyntheticMRIDataset(8, size=SIZE, seed=3)
    results = run_robustness(
        model, test, torch.device("cpu"),
        corruptions=["gaussian_noise", "bias_field"],
        severities=[1, 3], batch_size=4, mc_samples=3)
    assert "clean" in results
    assert len(results["gaussian_noise"]["dice"]) == 2
    assert len(results["gaussian_noise"]["mean_uncertainty"]) == 2


# --- evaluation + config ----------------------------------------------------------
def test_evaluate_model_returns_expected_keys():
    cfg = tiny_cfg("attention_unet")
    model = build_model(cfg.model)
    test = SyntheticMRIDataset(8, size=SIZE, seed=4)
    loader = DataLoader(test, batch_size=4)
    res = evaluate_model(model, loader, torch.device("cpu"), mc_samples=3)
    for key in ["dice", "iou", "seg_sensitivity", "seg_specificity",
                "det_accuracy", "mean_uncertainty"]:
        assert key in res


def test_config_override_and_shape_sync():
    cfg = load_config(None, {"data": {"modalities": ["t1", "t2"]}})
    assert cfg.model.in_channels == 2  # sync_shapes ties channels to modalities


def test_config_rejects_unknown_key():
    with pytest.raises(KeyError):
        load_config(None, {"data": {"not_a_field": 1}})
