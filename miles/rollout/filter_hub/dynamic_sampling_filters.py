import torch

from miles.rollout.filter_hub.base_types import DynamicFilterOutput
from miles.utils.types import Sample

__all__ = ["check_reward_nonzero_std"]


def check_reward_nonzero_std(args, samples: list[Sample], **kwargs):
    groups = tuple(getattr(args, "stream_groups", None) or ())
    if len(groups) > 1 and samples and isinstance(samples[0].reward, dict):
        policy = getattr(args, "stream_filter_policy", "any")
        per_group_nonzero: dict[str, bool] = {}
        zero_reasons: list[str] = []
        for group in groups:
            g_rewards = [sample.get_reward_value(args, group=group) for sample in samples]
            nonzero = bool(torch.tensor(g_rewards, dtype=torch.float).std() > 0.0)
            per_group_nonzero[group.name] = nonzero
            if not nonzero:
                zero_reasons.append(f"{group.name}:{round(g_rewards[0], 1)}")
        if policy == "all":
            keep = all(per_group_nonzero.values())
        elif policy == "primary":
            primary = getattr(args, "primary_stream", groups[0].name)
            keep = per_group_nonzero.get(primary, next(iter(per_group_nonzero.values())))
        else:
            keep = any(per_group_nonzero.values())
        return DynamicFilterOutput(
            keep=keep,
            reason=None if keep else f"zero_std_{','.join(zero_reasons)}",
        )

    sole_group = groups[0] if len(groups) == 1 else None
    rewards = [sample.get_reward_value(args, group=sole_group) for sample in samples]
    keep = bool(torch.tensor(rewards, dtype=torch.float).std() > 0.0)
    return DynamicFilterOutput(
        keep=keep,
        reason=None if keep else f"zero_std_{round(rewards[0], 1)}",
    )
