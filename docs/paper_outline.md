# ISEF paper / poster outline

A skeleton mapping each section to the code that produces its evidence. Fill in
numbers from your own runs.

## Title
An Explainable and Uncertainty-Aware Deep Learning Framework for Brain Tumor
Detection and Segmentation in MRI Scans.

## Abstract (write last, ~200 words)
One sentence each: problem, gap, what you built, headline result (baseline vs
improved Dice and detection ROC-AUC), and the safety contribution (uncertainty
that rises on hard inputs; explanations that localize the lesion).

## 1. Introduction & motivation
- Gliomas; why segmentation matters (volume, treatment planning, monitoring).
- The trust gap: black-box models give no confidence and no explanation, which
  blocks clinical adoption.
- **Research questions:**
  1. Does adding attention improve tumor segmentation over a U-Net baseline?
  2. Can Monte-Carlo dropout provide calibrated, useful uncertainty?
  3. Does the model degrade gracefully under realistic MRI corruptions, and does
     its uncertainty increase accordingly?
- **Hypotheses:** attention raises Dice; uncertainty correlates with error;
  uncertainty rises under corruption.

## 2. Background / related work
U-Net; Attention U-Net; Bayesian deep learning & MC-dropout; Grad-CAM /
Seg-Grad-CAM; BraTS challenge. (See references in `docs/methods.md`.)

## 3. Methods
Condense `docs/methods.md`: data + preprocessing, baseline vs improved
architectures, losses & optimization, MC-dropout uncertainty, Seg-Grad-CAM,
metrics, robustness protocol, reproducibility. Include an architecture diagram.

## 4. Experimental setup
- Dataset, patient-level split, slice counts, class balance.
- Hyper-parameters (cite the saved `config.yaml`).
- Hardware, training time, seeds (≥3 for error bars).

## 5. Results
- **Table 1 — Segmentation & detection** (from `comparison.md`): Dice, IoU,
  sensitivity, specificity, detection accuracy/sensitivity/specificity, ROC-AUC,
  baseline vs improved, with Δ.
- **Fig. 1 — Qualitative segmentation** overlays (`evaluate.py` → `overlays/`).
- **Fig. 2 — Uncertainty maps** (`evaluate.py`/`explain.py` → `uncertainty/`):
  show uncertainty hugging tumor boundaries; report uncertainty–error correlation.
- **Fig. 3 — Grad-CAM** (`explain.py`): model attends to the lesion, not artifacts.
- **Fig. 4 — Robustness curves** (`run_robustness.py`): Dice vs severity and
  uncertainty vs severity, baseline vs improved.
- **Table 2 — Ablations** (Section 4 of the protocol): attention on/off, dropout
  on/off, loss choice.

## 6. Discussion
- Interpret each hypothesis as supported / not supported.
- What the uncertainty buys you operationally (e.g. defer high-uncertainty slices
  to a radiologist).
- Compare to published BraTS numbers in spirit (don't overclaim — different
  splits / 2-D vs 3-D).

## 7. Limitations
2-D modeling; synthetic-vs-real gap if you used phantoms; intensity-based brain
mask; MC-dropout is approximate; single-institution data and domain shift.

## 8. Conclusion & future work
Recap contribution. Future: 3-D models, deep ensembles for stronger uncertainty,
multi-class sub-region segmentation (ET/ED/NCR), test-time domain adaptation,
external validation on a held-out institution.

## 9. Ethics statement
Research/educational only; not a medical device; de-identified public data under
its data-use agreement; false-positive harm; human-in-the-loop intent.

## Reproducibility appendix
Commands from `docs/experiment_protocol.md`; seeds; the serialized config; link
to this repository.

---

### Poster panel mapping (quick reference)
| Poster panel | Artifact |
|---|---|
| Method diagram | hand-drawn from `docs/methods.md` |
| Results table | `runs/experiment/comparison.md` |
| Segmentation examples | `runs/.../eval/overlays/*.png` |
| Uncertainty | `runs/.../eval/uncertainty/*.png` |
| Explainability | `runs/.../explain/gradcam_*/*.png` |
| Robustness | `runs/.../robustness/*.png` |
