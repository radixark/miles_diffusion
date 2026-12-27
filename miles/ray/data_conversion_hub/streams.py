"""What the rollout converters share: one sample's rollout data, by latent stream."""

from collections.abc import Mapping, Sequence

import torch

from miles.utils.types import RolloutStreamData, Sample


def own_row(row):
    # A view would pickle the whole trajectory into every pair of the shard
    return row.detach().cpu().clone() if isinstance(row, torch.Tensor) else row


def _transpose_by_stream_view(
    values_by_stream_view: Mapping[str, Sequence[float]],
    num_samples: int,
    label: str,
) -> list[dict[str, float]]:
    if not values_by_stream_view:
        raise ValueError(f"{label} received empty stream-view mapping")
    for stream_view_name, stream_view_values in values_by_stream_view.items():
        if len(stream_view_values) != num_samples:
            raise ValueError(
                f"{label} length mismatch for stream view {stream_view_name!r}: "
                f"samples={num_samples}, got {len(stream_view_values)}"
            )
    return [
        {
            stream_view_name: float(stream_view_values[index])
            for stream_view_name, stream_view_values in values_by_stream_view.items()
        }
        for index in range(num_samples)
    ]


def transpose_stream_view_rewards(
    num_samples: int,
    rewards: Mapping[str, Sequence[float]],
    view_rewards: Mapping[str, Sequence[float]],
    *,
    label: str = "convert",
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Transpose per-StreamView `(rewards, view_rewards)` lists into per-sample `{stream_view_name: float}` dicts."""
    return (
        _transpose_by_stream_view(rewards, num_samples, label),
        _transpose_by_stream_view(view_rewards, num_samples, label),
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
