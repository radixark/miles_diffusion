"""What the rollout converters share: one sample's rollout data, by latent stream."""

import torch

from miles.utils.types import RolloutStreamData, Sample


def own_row(row):
    # A view would pickle the whole trajectory into every pair of the shard
    return row.detach().cpu().clone() if isinstance(row, torch.Tensor) else row


def _transpose_by_stream_view(
    values: list[float] | dict[str, list[float]],
    num_samples: int,
    default_stream_view: str,
    label: str,
) -> list[dict[str, float]]:
    mapping = {default_stream_view: values} if not isinstance(values, dict) else values
    for stream_view_name, stream_view_values in mapping.items():
        if len(stream_view_values) != num_samples:
            raise ValueError(
                f"{label} length mismatch for stream view {stream_view_name!r}: "
                f"samples={num_samples}, got {len(stream_view_values)}"
            )
    return [
        {
            stream_view_name: float(stream_view_values[index])
            for stream_view_name, stream_view_values in mapping.items()
        }
        for index in range(num_samples)
    ]


def transpose_stream_view_rewards(
    num_samples: int,
    default_stream_view: str,
    rewards: list[float] | dict[str, list[float]],
    raw_rewards: list[float] | dict[str, list[float]],
    *,
    label: str = "convert",
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Transpose per-StreamView `(rewards, raw_rewards)` lists into per-sample `{stream_view_name: float}` dicts."""
    return (
        _transpose_by_stream_view(rewards, num_samples, default_stream_view, label),
        _transpose_by_stream_view(raw_rewards, num_samples, default_stream_view, label),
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
