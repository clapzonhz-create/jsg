"""Shared CLI helpers: common arguments and dotted-key override parsing."""

from __future__ import annotations

import argparse
from typing import Dict, List, Optional


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None,
                        help="Path to a YAML config (defaults used if omitted).")
    parser.add_argument("--set", nargs="*", default=[],
                        metavar="KEY=VALUE",
                        help="Override config entries, e.g. "
                             "data.dataset=brats train.lr=5e-4")


def _coerce(value: str):
    """Parse a CLI string into bool/int/float/list/str as appropriate.

    Lists may be written with or without brackets, e.g. ``[1,3,5]`` or ``1,3,5``.
    """
    value = value.strip()
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        return [_coerce(v) for v in inner.split(",")] if inner else []
    if "," in value:
        return [_coerce(v) for v in value.split(",")]
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def apply_overrides(pairs: List[str]) -> Optional[Dict]:
    """Turn ['a.b=1', 'c=x'] into a nested dict {'a': {'b': 1}, 'c': 'x'}."""
    if not pairs:
        return None
    out: Dict = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Override '{pair}' must be KEY=VALUE")
        key, value = pair.split("=", 1)
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(value)
    return out


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
