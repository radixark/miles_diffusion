"""Rollout-to-train-pair conversion hooks for diffusion algorithms."""

from collections.abc import Callable
from typing import Any, NamedTuple

_LABELS_SHAPE = "_labels_rollout_shape"


class Conversion(NamedTuple):
    """Resolved train-pair converter: ``kind`` is ``"full"`` (takes ``(args, samples)``) or ``"pairs"``."""

    kind: str
    where: str
    fn: Callable[..., Any]


def resolve_conversion(args: Any) -> Conversion:
    """Resolve the active train-pair converter; explicit overrides take precedence over ALGORITHM_REGISTRY."""
    from miles.utils.misc import load_function
    from miles.plugins.registry import ALGORITHM_REGISTRY

    if args.custom_convert_samples_to_train_data_path:
        path = args.custom_convert_samples_to_train_data_path
        return Conversion("full", path, load_function(path))
    if args.custom_expand_samples_to_train_pairs_path:
        path = args.custom_expand_samples_to_train_pairs_path
        return Conversion("pairs", path, load_function(path))

    loss_type = getattr(args, "loss_type", None)
    plugin = ALGORITHM_REGISTRY.maybe_get(loss_type) if loss_type else None
    if plugin is not None:
        conversion = plugin.get_conversion(args)
        if conversion is not None:
            return conversion

    from miles.ray.data_conversion_hub.flow_grpo import expand_samples_to_train_pairs

    return Conversion("pairs", "the Flow-GRPO conversion", expand_samples_to_train_pairs)


def rollout_resolution(sample: Any) -> tuple[int, int] | None:
    """The (height, width) a shape strategy drew for ``sample``'s group, or None when none drew."""
    if sample.height is None or sample.width is None:
        return None
    return (sample.height, sample.width)


def rollout_shape_labels(sample: Any) -> dict[str, Any]:
    """What a drawn sample's train pairs carry: ``resolution`` and ``num_frames``, each only when one was drawn."""
    labels: dict[str, Any] = {}
    resolution = rollout_resolution(sample)
    if resolution is not None:
        labels["resolution"] = resolution
    if sample.num_frames is not None:
        labels["num_frames"] = sample.num_frames
    return labels


def labels_rollout_shape(convert: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a converter that writes rollout_shape_labels on labeled pairs; Flow-GRPO's also writes
    ``log_prob_rollout``."""
    setattr(convert, _LABELS_SHAPE, True)
    return convert


def conversion_labels_rollout_shape(convert: Callable[..., Any]) -> bool:
    """Whether ``convert`` declared itself with :func:`labels_rollout_shape`."""
    return bool(getattr(convert, _LABELS_SHAPE, False))
