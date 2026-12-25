"""Reward model dispatch and colocated pool seating, delegated to REWARD_REGISTRY."""

from __future__ import annotations

import asyncio

from miles.utils.misc import load_function
from miles.plugins.registry import REWARD_REGISTRY
from miles.utils.types import Sample


def _resolve_rm_type(args, sample: Sample) -> str:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    return (metadata.get("rm_type") or args.rm_type or "").strip()


async def async_rm(args, sample: Sample, **kwargs):
    rm_type = _resolve_rm_type(args, sample)
    plugin = REWARD_REGISTRY.maybe_get(rm_type)
    if plugin is None:
        raise NotImplementedError(f"Rule-based RM for {rm_type!r} is not implemented.")
    scores = await plugin.score_batch(args, [sample])
    return scores[0]


def create_colocated_reward_pools(args, placement_group, slots) -> list:
    """Seat every colocated reward pool declared by registered RewardPlugins."""
    pools = []
    for plugin in REWARD_REGISTRY.all():
        if plugin.is_colocated(args):
            pool = plugin.create_colocated_pool(args, placement_group, slots)
            if pool is not None:
                pools.append(pool)
    return pools


async def batched_async_rm(
    args,
    samples: list[Sample],
    **kwargs,
) -> list[int | float | dict[str, float]]:
    if args.custom_rm_path is not None:
        rm_function = load_function(args.custom_rm_path)
        return await rm_function(args, samples, **kwargs)

    if samples:
        rm_types = [_resolve_rm_type(args, sample) for sample in samples]
        unique = set(rm_types)
        if len(unique) == 1:
            rm_type = next(iter(unique))
            plugin = REWARD_REGISTRY.maybe_get(rm_type)
            if plugin is not None:
                return list(await plugin.score_batch(args, samples))

    tasks = [async_rm(args, sample, **kwargs) for sample in samples]
    rewards = await asyncio.gather(*tasks)
    return rewards
