import torch

from miles.rollout.filter_hub.base_types import DynamicFilterOutput
from miles.utils.types import Sample

__all__ = ["check_reward_nonzero_std"]


def check_reward_nonzero_std(args, samples: list[Sample], **kwargs):
    if not samples:
        return DynamicFilterOutput(keep=False, reason="empty_group")
    stream_view_names = tuple(args.reward_weights_by_stream_view)
    is_multi_stream_view = len(stream_view_names) > 1
    nonzero_by_stream_view: dict[str, bool] = {}
    zero_reasons: list[str] = []
    for stream_view_name in stream_view_names:
        rewards = [sample.get_reward_value(args, stream_view_name) for sample in samples]
        nonzero = len(rewards) == 1 or bool(torch.tensor(rewards, dtype=torch.float).std() > 0.0)
        nonzero_by_stream_view[stream_view_name] = nonzero
        if not nonzero:
            rounded = round(rewards[0], 1)
            zero_reasons.append(f"{stream_view_name}:{rounded}" if is_multi_stream_view else str(rounded))
    policy = args.stream_filter_policy
    if policy == "all":
        keep = all(nonzero_by_stream_view.values())
    elif policy == "primary":
        keep = nonzero_by_stream_view[args.primary_stream]
    elif policy == "any":
        keep = any(nonzero_by_stream_view.values())
    else:
        raise ValueError(f"Unknown --stream-filter-policy {policy!r}")
    return DynamicFilterOutput(
        keep=keep,
        reason=None if keep else f"zero_std_{','.join(zero_reasons)}",
    )
