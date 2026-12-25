"""What the rollout converters share: one sample's rollout data, by latent stream."""

import torch

from miles.utils.types import RolloutStreamData, Sample


def own_row(row):
    # A view would pickle the whole trajectory into every pair of the shard
    return row.detach().cpu().clone() if isinstance(row, torch.Tensor) else row


def resolve_sample_rewards(
    n_samples: int,
    rewards: list[float] | dict[str, list[float]],
    raw_rewards: list[float] | dict[str, list[float]],
    *,
    label: str = "convert",
) -> tuple[list[float | dict[str, float]], list[float | dict[str, float]]]:
    """Normalize scalar-list (single group) or group-dict (multi-group) rewards into per-sample values.

    Single-group runs keep ``float`` per sample; multi-group runs produce ``dict[str, float]`` per sample.
    """
    if isinstance(rewards, dict):
        group_names = list(rewards.keys())
        for g in group_names:
            if len(rewards[g]) != n_samples or len(raw_rewards[g]) != n_samples:
                raise ValueError(
                    f"{label} length mismatch for group {g!r}: samples={n_samples}, "
                    f"rewards={len(rewards[g])}, raw_rewards={len(raw_rewards[g])}"
                )
        if len(group_names) == 1:
            g0 = group_names[0]
            return [float(r) for r in rewards[g0]], [float(r) for r in raw_rewards[g0]]
        return (
            [{g: float(rewards[g][i]) for g in group_names} for i in range(n_samples)],
            [{g: float(raw_rewards[g][i]) for g in group_names} for i in range(n_samples)],
        )
    if len(rewards) != n_samples or len(raw_rewards) != n_samples:
        raise ValueError(
            f"{label} length mismatch: samples={n_samples}, rewards={len(rewards)}, raw_rewards={len(raw_rewards)}"
        )
    return [float(r) for r in rewards], [float(r) for r in raw_rewards]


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
