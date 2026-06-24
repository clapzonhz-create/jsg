"""neuroseg — An Explainable and Uncertainty-Aware Deep Learning Framework
for Brain Tumor Detection and Segmentation in MRI Scans.

This package is organized as a small research library rather than an
application.  The sub-packages map directly onto the components of the
study described in the project paper:

    neuroseg.data            Dataset loaders (BraTS / TCIA) + synthetic data
    neuroseg.models          Baseline U-Net and the improved attention model
    neuroseg.training        Loss functions and the training loop
    neuroseg.evaluation      Segmentation + detection metrics and evaluation
    neuroseg.uncertainty     Monte-Carlo dropout predictive uncertainty
    neuroseg.explainability  Grad-CAM saliency for the segmentation model
    neuroseg.robustness      Noise / dataset-shift corruptions for stress tests
    neuroseg.utils           Seeding, logging, checkpoint and visualization I/O

Everything is written so that the *entire* pipeline can be exercised on
synthetically generated multi-modal MRI slices, which means a student can
validate the methodology end-to-end before requesting access to the real
(ethically sensitive) patient datasets.
"""

from neuroseg.config import Config, load_config

__all__ = ["Config", "load_config"]
__version__ = "0.1.0"
