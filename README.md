# neuroseg — Explainable & Uncertainty-Aware Brain-Tumor Segmentation in MRI

A research-grade PyTorch framework for an ISEF-level study:

> **An Explainable and Uncertainty-Aware Deep Learning Framework for Brain Tumor
> Detection and Segmentation in MRI Scans.**

This is a **scientific machine-learning system, not an app**. It is built to run
a controlled experiment — a baseline model versus an improved model — and to
produce the tables and figures a science-fair paper needs: Dice / sensitivity /
specificity / ROC-AUC, Monte-Carlo-dropout uncertainty maps, Grad-CAM
explanations, and robustness-under-corruption curves.

> ## ⚠️ Medical & scientific disclaimer
> This is a **research and educational** project. It is **not** a medical device,
> is **not** validated on clinical populations, and **must not** be used for any
> real diagnostic or treatment decision. A model "detecting" tumor on a
> tumor-free scan is producing a **false positive**, not foresight. The point of
> the uncertainty and robustness work here is precisely to *measure and expose*
> when the model should not be trusted.

---

## What's in the box

| Component | Where | Notes |
|---|---|---|
| 1. Data pipeline (BraTS / TCIA) | `neuroseg/data/` | NIfTI slice loader + on-the-fly **synthetic phantoms** so the whole pipeline runs with **no download** |
| 2. MRI preprocessing | `neuroseg/data/preprocessing.py` | percentile clipping, brain-masked z-score, resampling |
| 3. Baseline model | `neuroseg/models/unet.py` | standard 2-D U-Net (the control) |
| 4. Improved model | `neuroseg/models/attention_unet.py` | attention gates + **MC-dropout** + auxiliary **detection head** |
| 5. Training | `neuroseg/training/` | Dice / BCE / Tversky / Focal-Tversky losses, AMP, cosine LR, early stopping |
| 6. Evaluation | `neuroseg/evaluation/` | Dice, IoU, accuracy, sensitivity, specificity, **ROC-AUC** |
| 7. Uncertainty | `neuroseg/uncertainty/` | Monte-Carlo dropout: predictive entropy + mutual information (BALD) |
| 8. Explainability | `neuroseg/explainability/` | **Seg-Grad-CAM** saliency maps |
| 9. Robustness | `neuroseg/robustness/` | 7 MRI corruptions × 5 severities (noise, bias field, motion, domain shift) |

Everything is plain, heavily-commented PyTorch organized as a small library, so
each piece can be read, modified, and cited independently.

## Install

```bash
pip install -r requirements.txt
```

## Quick start (no data download — uses synthetic phantoms)

```bash
# 1) Train the improved model on synthetic MRI in ~minutes on CPU
python -m scripts.train --config configs/improved.yaml --quick

# 2) Evaluate it, with MC-dropout uncertainty + qualitative figures
python -m scripts.evaluate --config configs/improved.yaml \
    --checkpoint runs/improved/best.pt --mc-samples 20

# 3) Generate Grad-CAM explanations + uncertainty panels
python -m scripts.explain --config configs/improved.yaml \
    --checkpoint runs/improved/best.pt --num 6 --mc-samples 20

# 4) Robustness / dataset-shift stress test (degradation + uncertainty curves)
python -m scripts.run_robustness --config configs/improved.yaml \
    --checkpoint runs/improved/best.pt --mc-samples 15
```

### The headline experiment — baseline vs improved, in one command

```bash
python -m scripts.run_experiment --out-dir runs/experiment          # full run
python -m scripts.run_experiment --out-dir runs/experiment --quick  # fast smoke run
```

This trains both models under identical settings and writes
`runs/experiment/comparison.md` (the metrics table), `experiment_report.json`,
and overlaid robustness curves. This is the artifact to put in the paper.

> Note: in a 2-epoch `--quick` run the dropout-regularized improved model can
> *underperform* the baseline — it needs a full training budget to converge.
> Run without `--quick` for the real comparison.

## Using the real datasets (you download them yourself)

This repo never redistributes patient data. Obtain it from the source under its
data-use agreement, convert to the BraTS file layout, then build a
**patient-level** split (critical to avoid leakage from adjacent slices):

```bash
python -m scripts.prepare_brats --root /data/BraTS2021 --out splits.json
python -m scripts.train --config configs/improved.yaml \
    --set data.dataset=brats data.root=/data/BraTS2021
```

| Dataset | Modality | Link |
|---|---|---|
| BraTS (Brain Tumor Segmentation Challenge) | multi-sequence MRI + voxel labels | synapse.org / med.upenn.edu/cbica/brats |
| TCGA-GBM / TCGA-LGG (TCIA) | MRI (+ grade / molecular) | cancerimagingarchive.net |

Expected per-patient layout (BraTS convention):

```
BraTS2021_00000/
  BraTS2021_00000_t1.nii.gz  _t1ce.nii.gz  _t2.nii.gz  _flair.nii.gz  _seg.nii.gz
```

## Configuration

Experiments are driven by typed YAML configs (`configs/baseline.yaml`,
`configs/improved.yaml`). Override any field on the command line:

```bash
python -m scripts.train --config configs/improved.yaml \
    --set train.lr=5e-4 model.depth=5 data.image_size=192
```

The exact resolved config is saved into every run directory for reproducibility.

## Tests

```bash
pytest tests/test_neuroseg.py -q     # full-pipeline smoke + unit tests, ~seconds on CPU
```

## Documentation for the paper

- `docs/methods.md` — methods section (preprocessing, models, losses, uncertainty, metrics)
- `docs/experiment_protocol.md` — exactly how to reproduce the results
- `docs/results.md` — results from a synthetic-phantom run (robustness + uncertainty)
- `docs/paper_outline.md` — an ISEF paper / poster skeleton mapped to this code

## Project layout

```
neuroseg/            # the library
  data/              # datasets, preprocessing, synthetic phantoms, augmentation
  models/            # baseline U-Net, improved Attention U-Net, factory
  training/          # losses + training loop
  evaluation/        # metrics + evaluation driver
  uncertainty/       # Monte-Carlo dropout
  explainability/    # Seg-Grad-CAM
  robustness/        # corruptions + robustness runner
  utils/             # seeding, I/O, visualization
scripts/             # CLI entry points (train, evaluate, explain, robustness, experiment)
configs/             # baseline.yaml, improved.yaml
docs/                # methods, protocol, paper outline
tests/               # pytest suite
```

> **Legacy note:** `src/` contains an earlier 2-D tumor *classification* prototype
> (`NeuroGlioma-CT`), preserved as a pure-detection reference. The segmentation
> framework above (`neuroseg/`) is the current project.

## License

Code: MIT (see `LICENSE`). Data: governed by each dataset's own license — not
included here.
