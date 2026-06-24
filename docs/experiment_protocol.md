# Experiment protocol (reproducibility)

Follow these steps to reproduce every result and figure. Times are rough CPU
estimates on a laptop; a single GPU is ~10–50× faster.

## 0. Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/test_neuroseg.py -q      # sanity: full pipeline should pass in seconds
```

## 1. Choose your data

### Option A — synthetic phantoms (no download; for methodology validation)
Nothing to do; the default configs use `data.dataset: synthetic`.

### Option B — real BraTS / TCIA (for the actual scientific result)
1. Download BraTS (synapse.org / CBICA) or TCGA-GBM/LGG (TCIA) under their
   data-use agreements. Convert TCIA DICOM to the BraTS NIfTI naming if needed.
2. Build the **patient-level** split:
   ```bash
   python -m scripts.prepare_brats --root /data/BraTS2021 --out splits.json
   ```
3. Point configs at it with `--set data.dataset=brats data.root=/data/BraTS2021`.

## 2. Run the headline experiment (baseline vs improved)

```bash
python -m scripts.run_experiment --out-dir runs/experiment
# add: --set data.dataset=brats data.root=/data/BraTS2021    # for real data
```

Outputs in `runs/experiment/`:
- `comparison.md` — the metrics table (paste into the paper).
- `experiment_report.json` — full metrics + robustness for both models.
- `robustness/*.png` — overlaid baseline-vs-improved degradation curves.
- `baseline/`, `improved/` — per-model checkpoints, logs, training curves.

## 3. Per-component runs (for the deeper figures)

```bash
# Train just the improved model (longer budget than the experiment default if you like)
python -m scripts.train --config configs/improved.yaml

# Evaluate with uncertainty + save overlays and uncertainty panels
python -m scripts.evaluate --config configs/improved.yaml \
    --checkpoint runs/improved/best.pt --mc-samples 20 --num-figures 8

# Grad-CAM explanations (fine + semantic) and uncertainty panels
python -m scripts.explain --config configs/improved.yaml \
    --checkpoint runs/improved/best.pt --num 8 --mc-samples 20

# Robustness battery with uncertainty response
python -m scripts.run_robustness --config configs/improved.yaml \
    --checkpoint runs/improved/best.pt --mc-samples 15
```

## 4. Recommended ablations (strengthen the science)

Run each by overriding the config, keeping all else fixed:

| Ablation | Command flag |
|---|---|
| No attention | `--set model.use_attention=false` |
| No dropout (no uncertainty) | `--set model.dropout=0.0` |
| Loss = Dice only | `--set train.loss=dice` |
| Loss = Focal-Tversky (FN-weighted) | `--set train.loss=focal_tversky` |
| Bigger model | `--set model.depth=5 model.base_channels=48` |
| MC sample count sweep | `--mc-samples 5 / 20 / 50` at evaluation |

Report each as a delta against the baseline so each component's contribution is
attributable.

## 5. Statistical rigor checklist

- [ ] Repeat each training run with ≥3 seeds (`--set train.seed=...`) and report
      mean ± std, not a single number.
- [ ] Report **per-slice** Dice distributions (boxplots), not only the global value.
- [ ] Report detection sensitivity/specificity at a *stated* operating threshold,
      plus the threshold-free ROC-AUC.
- [ ] Confirm the train/val/test split is **patient-level** for real data.
- [ ] State that synthetic results validate the pipeline, not clinical accuracy.

## 6. What "good" looks like (qualitative expectations)

- Improved model ≥ baseline on Dice and detection ROC-AUC after a full training
  budget.
- Uncertainty concentrated at tumor boundaries; mutual information highest on
  corrupted / out-of-distribution inputs.
- Positive **uncertainty–error correlation** (the model is unsure where it errs).
- Dice degrades gracefully and uncertainty rises as corruption severity increases.
