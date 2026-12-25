"""Minimal stdlib-only plugin specifications (concrete plugins live in miles_plugins/).

Zero heavy runtime imports (no torch, ray, diffusers, sglang, or triton) so
manifest discovery is safe inside spawned rollout scheduler grandchildren.
"""

from __future__ import annotations

import importlib
from typing import Any


def import_attr(dotted_path: str) -> Any:
    """Lazily resolve ``module.attr`` without importing heavy runtime deps at manifest load time."""
    mod_path, attr = dotted_path.rsplit(".", 1)
    return getattr(importlib.import_module(mod_path), attr)


from miles.plugins.algorithm import AlgorithmPlugin
from miles.plugins.model import ModelFamilyPlugin
from miles.plugins.reward import RewardPlugin

__all__ = [
    "AlgorithmPlugin",
    "ModelFamilyPlugin",
    "RewardPlugin",
    "import_attr",
]
