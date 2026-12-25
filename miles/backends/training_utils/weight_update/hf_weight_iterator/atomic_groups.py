"""HF-namespace atomic update groups, delegated to the active ModelFamilyPlugin."""

from __future__ import annotations

from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import AtomicUpdateGroup
from miles.plugins.registry import MODEL_REGISTRY


def get_hf_atomic_update_groups(diffusion_model_family: str | None) -> list[AtomicUpdateGroup]:
    """Return HF atomic update groups declared by ``diffusion_model_family``'s model plugin."""
    plugin = MODEL_REGISTRY.maybe_get(diffusion_model_family)
    if plugin is None:
        return []
    return list(plugin.atomic_update_groups)
