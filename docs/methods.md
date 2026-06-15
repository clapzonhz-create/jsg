# Methods

This document is written so it can be adapted almost verbatim into the Methods
section of an ISEF paper. Every claim maps to code in `neuroseg/`.

## 1. Problem formulation

We address two coupled tasks on multi-modal brain MRI:

- **Segmentation** — predict, for every voxel, whether it belongs to tumor
  ("whole tumor" = the union of BraTS labels necrotic core, edema, and enhancing
  tumor). This is a dense binary classification.
- **Detection** — predict, for every 2-D slice, whether *any* tumor is present.
  The detection label is derived from the segmentation mask (`mask.any()`), so
  the two tasks share one ground truth and are evaluated from a single forward
  pass.

We operate on 2-D axial slices stacked across the four standard BraTS sequences
(T1, T1-contrast/T1ce, T2, FLAIR), giving a 4-channel input. Working in 2-D
(rather than full 3-D volumes) keeps GPU/compute requirements within reach of a
high-school project while remaining faithful to the per-voxel BraTS evaluation.
The framework is dimension-light and can be extended to 3-D.

## 2. Data

### 2.1 Real data (BraTS / TCIA)
- **BraTS** provides skull-stripped, co-registered, multi-sequence MRI with
  expert voxel-level tumor labels. **TCGA-GBM / TCGA-LGG** on **TCIA** add grade
  and molecular annotations.
- Data is **not** redistributed here; users download it under its data-use
  agreement. `neuroseg/data/datasets.py:BraTSSliceDataset` reads the standard
  NIfTI layout and builds a lazy (case, slice) index.
- **Patient-level splitting** (`scripts/prepare_brats.py`) assigns whole patients
  to train/val/test. This is the single most important anti-leakage safeguard:
  adjacent slices of one patient are highly correlated, so a slice-level split
  would let the model memorize a patient and be re-tested on it, inflating
  metrics.
- **Class-imbalance handling:** most axial slices contain no tumor. We subsample
  empty slices (`keep_empty_fraction`) so the positive class is not drowned out.

### 2.2 Synthetic phantoms (for reproducibility without patient data)
`neuroseg/data/synthetic.py` generates physically-plausible fake slices: an
elliptical brain with internal texture, optional tumors composed of a necrotic
core, an enhancing rim, and surrounding edema, each with per-modality contrast
that mimics real glioma appearance (e.g. enhancing tumor bright on T1ce, edema
bright on FLAIR). Noise is confined to the brain so the background is exactly
zero, exactly like skull-stripped BraTS. **This is a phantom for testing the
methodology, not a clinically meaningful training set**, and the paper states so.

### 2.3 Preprocessing (`neuroseg/data/preprocessing.py`)
Per modality, independently:
1. **Foreground percentile clipping** (1st–99th) to remove scanner spikes while
   preserving the zero background.
2. **Brain-masked z-score normalization** — mean/std computed over brain voxels
   only (the BraTS convention); background kept at zero.
3. **Resampling** to a fixed square size (bilinear for images, nearest for label
   masks so class indices are never interpolated).

Augmentation (`transforms.py`): label-safe flips, 90° rotations, mild intensity
scaling, and Gaussian noise — geometric transforms applied identically to image
and mask.

## 3. Models

### 3.1 Baseline — 2-D U-Net (`models/unet.py`)
A standard encoder–decoder with skip connections, GroupNorm (batch-size
independent, important for small medical batches), no attention, no dropout.
This is the experimental control.

### 3.2 Improved — Attention U-Net with MC-dropout (`models/attention_unet.py`)
Three additions over the baseline, each independently ablatable:
- **Attention gates** on every skip connection (Oktay et al., 2018) learn to
  suppress irrelevant healthy tissue so the decoder focuses on the lesion.
- **Spatial (channel) dropout** kept *active at inference* for Monte-Carlo
  dropout (Section 5).
- **An auxiliary detection head** off the bottleneck (global-average-pool →
  linear) producing the slice-level tumor-present score used for the detection
  metrics, trained jointly with a small BCE term.

## 4. Training (`neuroseg/training/`)

- **Losses (`losses.py`):** soft **Dice**, **BCE**, a **Dice+BCE** combo
  (default; BCE gives smooth gradients everywhere, Dice directly optimizes the
  reported overlap), and **Tversky / Focal-Tversky** which up-weight false
  negatives — appropriate when a missed tumor is the costlier error.
- **Optimization:** AdamW, cosine LR schedule, gradient clipping, automatic mixed
  precision on GPU, early stopping on validation Dice. All hyper-parameters live
  in the YAML config and are serialized into the run directory.

## 5. Uncertainty — Monte-Carlo dropout (`neuroseg/uncertainty/`)

Standard dropout is disabled at test time. **MC-dropout** (Gal & Ghahramani,
2016) instead keeps it active and runs `T` stochastic forward passes; the mean
of the resulting probability maps is the prediction and their dispersion
approximates Bayesian epistemic uncertainty. We report two per-voxel maps:
- **Predictive entropy** of the mean probability — *total* uncertainty.
- **Mutual information / BALD** = entropy − mean per-pass entropy — the
  *epistemic* part, which flags genuinely out-of-distribution inputs rather than
  merely ambiguous boundaries.

We also report the **correlation between per-slice uncertainty and per-slice
error**: a trustworthy model should be more uncertain exactly where it is wrong.

## 6. Explainability — Seg-Grad-CAM (`neuroseg/explainability/`)

Grad-CAM was designed for classification (a single class score). For
segmentation we use **Seg-Grad-CAM** (Vinogradova et al., 2020): the target is
the sum of tumor-class logits inside a region of interest (by default the
predicted tumor mask). Forward/backward hooks on a chosen convolutional layer
yield the gradient-weighted activation map, upsampled to the input. We produce
both a fine map (last decoder conv) and a semantic map (bottleneck), letting us
check the model attends to the lesion rather than to artifacts.

## 7. Evaluation metrics (`neuroseg/evaluation/metrics.py`)

- **Segmentation (per-voxel, micro-averaged):** Dice, IoU, voxel accuracy,
  sensitivity (recall), specificity. We also report **mean per-slice Dice** (the
  BraTS reporting convention).
- **Detection (per-slice):** accuracy, sensitivity, specificity, precision, and
  **ROC-AUC** (threshold-independent; reported as NaN when only one class is
  present, which is mathematically undefined rather than silently zero).

All counts are accumulated as confusion-matrix entries for numerically stable
aggregation over a full test set.

## 8. Robustness / dataset-shift (`neuroseg/robustness/`)

We stress-test the trained model with seven MRI-motivated corruptions at five
severities: Gaussian noise, **Rician noise** (the true magnitude-MRI noise
model), **bias field** (B1 inhomogeneity), motion blur, intensity shift
(cross-scanner domain shift), gamma, and impulse spikes. For each we record the
Dice degradation curve and — crucially — whether **MC-dropout uncertainty rises**
as inputs degrade, which is the safety behavior we want to demonstrate.

## 9. Reproducibility

Global seeding (`utils/seed.py`) covers Python, NumPy and PyTorch with optional
deterministic cuDNN. Each run serializes its exact config, metrics, and weights.
The synthetic pipeline lets any reviewer reproduce the *methodology* end-to-end
in minutes without access to patient data.

## Limitations

- 2-D slice modeling ignores through-plane context that 3-D models exploit.
- The synthetic phantom is for pipeline validation, not clinical performance.
- The brain mask is intensity-based; real non-stripped data needs a dedicated
  skull-stripping tool (e.g. HD-BET).
- MC-dropout is an *approximate* Bayesian method; deep ensembles would give a
  stronger (but more expensive) uncertainty estimate.

## Key references
- Ronneberger et al., 2015 — U-Net.
- Oktay et al., 2018 — Attention U-Net.
- Gal & Ghahramani, 2016 — Dropout as Bayesian approximation (MC-dropout).
- Kendall & Gal, 2017 — aleatoric vs epistemic uncertainty.
- Selvaraju et al., 2017 — Grad-CAM; Vinogradova et al., 2020 — Seg-Grad-CAM.
- Salehi et al., 2017 — Tversky loss. Menze et al., 2015; Baid et al., 2021 — BraTS.
