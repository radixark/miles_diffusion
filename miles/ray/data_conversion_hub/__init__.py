"""Rollout-to-train-pair conversion hooks for diffusion algorithms."""

from collections.abc import Callable
from typing import Any, NamedTuple

_LABELS_RESOLUTION = "_labels_rollout_resolution"


class Conversion(NamedTuple):
    """Resolved train-pair converter: ``kind`` is ``"full"`` (takes ``(args, samples)``) or ``"pairs"``."""

    kind: str
    where: str
    fn: Callable[..., Any]


def resolve_conversion(args: Any) -> Conversion:
    """Resolve the active train-pair converter; a full override takes precedence over the expand hook."""
    from miles.ray.data_conversion_hub.flow_grpo import expand_samples_to_train_pairs
    from miles.utils.misc import load_function

    if args.custom_convert_samples_to_train_data_path:
        path = args.custom_convert_samples_to_train_data_path
        return Conversion("full", path, load_function(path))
    if args.custom_expand_samples_to_train_pairs_path:
        path = args.custom_expand_samples_to_train_pairs_path
        return Conversion("pairs", path, load_function(path))
    return Conversion("pairs", "the Flow-GRPO conversion", expand_samples_to_train_pairs)


def rollout_resolution(sample: Any) -> tuple[int, int] | None:
    """The (height, width) a resolution strategy drew for ``sample``'s group, or None when none drew."""
    if sample.height is None or sample.width is None:
        return None
    return (sample.height, sample.width)


def labels_rollout_resolution(convert: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a converter that writes ``resolution`` on labeled pairs; Flow-GRPO's also writes ``log_prob_rollout``."""
    setattr(convert, _LABELS_RESOLUTION, True)
    return convert


def conversion_labels_rollout_resolution(convert: Callable[..., Any]) -> bool:
    """Whether ``convert`` declared itself with :func:`labels_rollout_resolution`."""
    return bool(getattr(convert, _LABELS_RESOLUTION, False))
