"""What the rollout converters share: one sample's rollout data, by latent stream."""

import torch

from miles.utils.types import RolloutStreamData, Sample


def own_row(row):
    # A view would pickle the whole trajectory into every pair of the shard
    return row.detach().cpu().clone() if isinstance(row, torch.Tensor) else row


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
            rollout_sde_rng_states=sample.rollout_sde_rng_states,
        ),
        **{stream_name: sample.extra_streams[stream_name] for stream_name in args.forward_extra_streams},
    }
