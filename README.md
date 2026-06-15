# NeuroGlioma-CT — Brain Tumor Screening Model (Research / Educational)

A reproducible deep-learning pipeline for **classifying brain tumors (including
astrocytomas and other gliomas) from head CT/MRI slices**, trained on public
datasets. It produces a calibrated tumor-probability score per image plus
Grad-CAM heatmaps showing *where* the model is looking.

> ## ⚠️ READ THIS FIRST — Medical & Scientific Disclaimer
>
> **This is a research and educational project. It is NOT a medical device.**
> It is **not** FDA/CE cleared, **not** validated on clinical populations, and
> **must not** be used to make any real diagnostic or treatment decision for any
> human being. Always consult a board-certified radiologist / neuro-oncologist.
>
> ### About "diagnosing the cancer before it is even there"
>
> The original goal was to detect brain cancer *before it exists*. We need to be
> honest about this, because getting it wrong causes real harm:
>
> - **You cannot diagnose a tumor that is not present.** A classifier learns from
>   imaging *findings*. If there is no tumor and no imaging correlate, there is
>   nothing in the pixels to detect. A model that "predicts" cancer on a normal
>   scan is not seeing the future — it is producing a **false positive**, which
>   in the real world leads to anxiety, unnecessary biopsies, radiation, and cost.
> - **What is actually achievable** and is what this project targets:
>   1. **Earlier detection** — flagging small, subtle, or easily-missed lesions
>      that are *already present* but not yet symptomatic.
>   2. **Triage / prioritization** — pushing suspicious scans to the top of a
>      radiologist's worklist.
>   3. **Risk stratification** — when paired with longitudinal data, estimating
>      the probability that a borderline finding progresses. This needs follow-up
>      scans over time, not a single image, and is treated here as a research
>      direction, not a delivered capability.
> - **CT vs MRI:** Low-grade astrocytomas are often **occult or only subtly
>   visible on non-contrast CT**; MRI is the clinical standard for glioma
>   characterization. This pipeline is modality-agnostic, but you will get
>   stronger, more clinically meaningful results on MRI. Treat CT-only results as
>   a screening/triage signal, not characterization.
>
> Bottom line: this tool can help find cancer **earlier**, not before it physically
> exists.

---

## What this repo gives you

- A clean, configurable training pipeline (PyTorch) for tumor classification.
- Transfer learning (ResNet/EfficientNet) **and** a small from-scratch CNN.
- Proper **patient-level** train/val/test splitting to avoid data leakage.
- Honest evaluation: ROC-AUC, PR-AUC, sensitivity/specificity at chosen
  operating points, confusion matrix, and **probability calibration**.
- **Grad-CAM** explainability so you can see whether the model attends to the
  lesion or to spurious artifacts.
- A synthetic-data generator so you can smoke-test the whole pipeline in seconds
  without downloading any real (and ethically sensitive) patient data.

## Public datasets (you download these yourself)

This repo does **not** redistribute patient data. Obtain it from the source and
follow each dataset's license / data-use agreement:

| Dataset | Modality | Labels | Link |
|---|---|---|---|
| Brain Tumor MRI Dataset (Kaggle, Nickparvar) | MRI | glioma / meningioma / pituitary / no-tumor | kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset |
| Figshare Brain Tumor Dataset (Cheng et al.) | MRI | meningioma / glioma / pituitary | figshare.com/articles/dataset/brain_tumor_dataset/1512427 |
| BraTS (Brain Tumor Segmentation Challenge) | MRI (multi-seq) | glioma sub-regions + grade | synapse.org / med.upenn.edu/cbica/brats |
| TCGA-GBM / TCGA-LGG (TCIA) | MRI + CT | glioblastoma / low-grade glioma | cancerimagingarchive.net |
| CQ500 | Head CT | various intracranial findings | headctstudy.qure.ai |

Expected on-disk layout (one folder per class, see `configs/default.yaml`):

```
data/
  train/
    glioma/ img001.png ...
    no_tumor/ ...
  val/
  test/
```

> **Note on astrocytomas specifically:** astrocytoma is a *glioma* (grades 1–4;
> grade 4 = glioblastoma). The Kaggle/Figshare sets label the broad `glioma`
> class. For grade-level astrocytoma work, use BraTS / TCGA-LGG which carry grade
> and molecular annotations.

## Quick start

```bash
pip install -r requirements.txt

# 1) Smoke-test the full pipeline with synthetic data (no download needed)
python scripts/make_synthetic_data.py --out data_synth --classes glioma no_tumor --per-class 60
python -m src.train --config configs/default.yaml --data-root data_synth --epochs 1 --quick

# 2) Train on a real public dataset you downloaded into ./data
python -m src.train --config configs/default.yaml --data-root data

# 3) Evaluate
python -m src.evaluate --config configs/default.yaml --data-root data --checkpoint runs/best.pt

# 4) Predict on a single image (prints calibrated probability + saves Grad-CAM)
python -m src.inference --checkpoint runs/best.pt --image path/to/slice.png --gradcam out.png
```

## Responsible-use checklist

- [ ] I am using public, properly-licensed, de-identified data.
- [ ] I split by **patient**, not by image, to avoid leakage-inflated metrics.
- [ ] I report sensitivity/specificity with confidence intervals, not just accuracy.
- [ ] I will not present model output as a diagnosis to any patient.
- [ ] I understand a "positive on a normal scan" is a false positive, not foresight.

## License

Code: MIT (see `LICENSE`). Data: governed by each dataset's own license — not
included here.
