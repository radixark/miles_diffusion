"""What the rollout converters share: one sample's rollout data, by latent stream."""

import torch

from miles.utils.types import RolloutStreamData, Sample


def own_row(row):
    # A view would pickle the whole trajectory into every pair of the shard
    return row.detach().cpu().clone() if isinstance(row, torch.Tensor) else row


def _transpose_by_view(
    values: list[float] | dict[str, list[float]],
    num_samples: int,
    default_view: str,
    label: str,
) -> list[dict[str, float]]:
    mapping = {default_view: values} if not isinstance(values, dict) else values
    for view_name, view_values in mapping.items():
        if len(view_values) != num_samples:
            raise ValueError(
                f"{label} length mismatch for view {view_name!r}: samples={num_samples}, got {len(view_values)}"
            )
    return [
        {view_name: float(view_values[index]) for view_name, view_values in mapping.items()}
        for index in range(num_samples)
    ]


def transpose_view_advantages_and_rewards(
    num_samples: int,
    default_view: str,
    advantages: list[float] | dict[str, list[float]],
    rewards: list[float] | dict[str, list[float]],
    *,
    label: str = "convert",
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Validate and transpose per-view `advantages` and pre-group `rewards` into per-sample `{view_name: float}` dicts.

    Args:
        num_samples: Expected number of rollout samples.
        default_view: View key assigned when legacy unit-test callers pass a flat `list[float]`.
        advantages: Post-group advantages as `{view_name: list[float]}` (or legacy `list[float]`).
        rewards: Pre-group rewards matching the shape and view keys of `advantages`.
        label: Converter name included in length-mismatch error messages.

    Returns:
        Tuple `(per_sample_view_advantages, per_sample_view_rewards)` with `dict[str, float]` per sample.
    """
    return (
        _transpose_by_view(advantages, num_samples, default_view, label),
        _transpose_by_view(rewards, num_samples, default_view, label),
    )


def stream_rollouts(args, sample: Sample) -> dict[str, RolloutStreamData]:
    """The rollout data of every stream the forward reads; the primary stream's is the sample's top-level fields."""
    missing = [stream_name for stream_name in args.forward_extra_streams if stream_name not in sample.extra_streams]
    if missing:
        raise ValueError(
            f"the rollout response carries no rollout data for the extra streams {missing} "
            f"(sample_index={sample.index}); the response has no rolled-out stream of that name"
        )
    # The engine rolls out the streams it is asked for, so these come from a replayed dump or a custom generate
    # function: samples of a model with another forward.
    unread = [stream_name for stream_name in sample.extra_streams if stream_name not in args.forward_extra_streams]
    if unread:
        raise ValueError(
            f"the rollout response carries rolled-out streams {unread} that the model's forward does not read "
            f"(sample_index={sample.index})"
        )
    return {
        args.primary_stream: RolloutStreamData(
            rollout_log_probs=sample.rollout_log_probs,
            rollout_debug_tensors=sample.rollout_debug_tensors,
            dit_trajectory=sample.dit_trajectory,
        ),
        **{stream_name: sample.extra_streams[stream_name] for stream_name in args.forward_extra_streams},
    }
