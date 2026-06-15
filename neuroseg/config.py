"""Typed, YAML-backed configuration for every experiment in the framework.

We deliberately use a dataclass (rather than a free-form dict) so that the
configuration of a run is self-documenting and so that typos in a YAML file
fail loudly instead of silently changing an experiment.  An experiment in a
science-fair context must be *reproducible*: the exact ``Config`` used for a
run is serialized into the run directory alongside the model checkpoint.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, asdict
from typing import List, Optional

try:  # PyYAML is optional at import time so `--help` works without it.
    import yaml
except Exception:  # pragma: no cover - exercised only without pyyaml
    yaml = None


@dataclass
class DataConfig:
    """Where the data lives and how slices are shaped.

    The framework operates on 2-D axial slices stacked across MRI modalities
    (T1, T1-contrast, T2, FLAIR for BraTS).  Working in 2-D keeps the compute
    budget realistic for a high-school project while remaining faithful to the
    standard BraTS evaluation, which is computed per-voxel.
    """

    root: str = "data_synth"            # dataset root directory
    dataset: str = "synthetic"          # one of {synthetic, brats, tcia}
    modalities: List[str] = field(default_factory=lambda: ["t1", "t1ce", "t2", "flair"])
    image_size: int = 128               # slices are resampled to image_size^2
    num_classes: int = 1                # 1 => binary whole-tumor segmentation
    # Fraction of non-tumor (empty-mask) slices to keep.  Real BraTS volumes are
    # mostly tumor-free slices; we subsample them to fight class imbalance.
    keep_empty_fraction: float = 0.30
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    num_workers: int = 2


@dataclass
class ModelConfig:
    """Architecture selection and capacity."""

    name: str = "attention_unet"        # {unet, attention_unet}
    in_channels: int = 4                # == len(DataConfig.modalities)
    out_channels: int = 1               # == DataConfig.num_classes
    base_channels: int = 32             # width of the first encoder block
    depth: int = 4                      # number of down/up-sampling stages
    dropout: float = 0.2                # MC-dropout rate (0 disables uncertainty)
    use_attention: bool = True          # attention gates on skip connections


@dataclass
class TrainConfig:
    """Optimization hyper-parameters and the loss recipe."""

    epochs: int = 60
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-5
    optimizer: str = "adamw"            # {adam, adamw, sgd}
    scheduler: str = "cosine"           # {none, cosine, plateau}
    loss: str = "dice_bce"              # {dice, bce, dice_bce, focal_tversky}
    # Weighting between the region (Dice) term and the pixel (BCE) term.
    dice_weight: float = 1.0
    bce_weight: float = 1.0
    amp: bool = True                    # automatic mixed precision if on GPU
    grad_clip: float = 5.0
    early_stopping_patience: int = 12   # epochs without val-Dice improvement
    seed: int = 1337


@dataclass
class UncertaintyConfig:
    """Monte-Carlo dropout settings used at evaluation time."""

    enabled: bool = True
    mc_samples: int = 20                # forward passes per input (T)


@dataclass
class RobustnessConfig:
    """Corruptions used in the dataset-shift / noise stress test."""

    corruptions: List[str] = field(
        default_factory=lambda: [
            "gaussian_noise",
            "rician_noise",
            "bias_field",
            "motion_blur",
            "intensity_shift",
            "gamma",
        ]
    )
    severities: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])


@dataclass
class Config:
    """Top-level experiment configuration."""

    experiment: str = "improved"
    out_dir: str = "runs/improved"
    device: str = "auto"                # {auto, cpu, cuda}
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)

    # --- (de)serialization helpers -------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        if yaml is None:
            raise RuntimeError("PyYAML is required to save a config")
        with open(path, "w") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    def sync_shapes(self) -> "Config":
        """Keep cross-section invariants consistent.

        ``in_channels`` must equal the number of modalities and ``out_channels``
        must equal ``num_classes``; this avoids a common foot-gun where a YAML
        edit to one field silently disagrees with another.
        """
        self.model.in_channels = len(self.data.modalities)
        self.model.out_channels = self.data.num_classes
        return self


def _merge(dc, updates: dict):
    """Recursively overlay a (possibly partial) dict onto a dataclass instance."""
    if not isinstance(updates, dict):
        return updates
    field_types = {f.name: f.type for f in dataclasses.fields(dc)}
    for key, value in updates.items():
        if key not in field_types:
            raise KeyError(
                f"Unknown config key '{key}' for {type(dc).__name__}; "
                f"valid keys: {sorted(field_types)}"
            )
        current = getattr(dc, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(dc, key, value)
    return dc


def load_config(path: Optional[str] = None, overrides: Optional[dict] = None) -> Config:
    """Build a :class:`Config`, optionally from a YAML file plus CLI overrides.

    Resolution order (lowest to highest priority):
        1. dataclass defaults
        2. the YAML file at ``path`` (if given)
        3. the ``overrides`` mapping (typically parsed CLI flags)
    """
    cfg = Config()
    if path is not None:
        if yaml is None:
            raise RuntimeError("PyYAML is required to load a YAML config")
        with open(path) as fh:
            raw = yaml.safe_load(fh) or {}
        _merge(cfg, raw)
    if overrides:
        _merge(cfg, overrides)
    return cfg.sync_shapes()
