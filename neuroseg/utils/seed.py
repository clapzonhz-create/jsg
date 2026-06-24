"""Global seeding for reproducible experiments.

Reproducibility is a scientific requirement, not a nicety: a science-fair result
must be repeatable from the reported seed.  We seed Python, NumPy and PyTorch and
optionally request deterministic cuDNN kernels (at a small speed cost).
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int = 1337, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:  # pragma: no cover - torch may be absent for some tools
        pass
