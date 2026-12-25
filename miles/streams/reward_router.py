"""Union reward routing and per-group reward normalization.

Evaluates the union of reward models referenced across all active
:class:`StreamGroup` objects once each (concurrently), combines each group's
weighted terms, and returns either ``list[float]`` (single group / flatten) or
``list[dict[str, float]]`` (multi-group / separate) to store directly in
``sample.reward``.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable, Sequence
from typing import Any

import torch

from miles.plugins.registry import ALGORITHM_REGISTRY, REWARD_REGISTRY
from miles.streams.groups import StreamGroup, parse_per_group_reward_key, parse_per_group_rm_type
from miles.utils.types import Sample


def _resolve_eval_stream_groups(args: Any) -> tuple[StreamGroup, ...] | None:
    """Build temporary stream groups when eval ``--rm-type`` uses weighted or per-group syntax."""
    expr = (getattr(args, "rm_type", None) or "").strip()
    if not expr or not any(ch in expr for ch in ("=", "+", "*")):
        return None
    parsed = parse_per_group_rm_type(expr)
    raw_key = getattr(args, "eval_reward_key", None) or getattr(args, "reward_key", None)
    key_map = parse_per_group_reward_key(raw_key)
    if None in parsed:
        return (StreamGroup(name="eval", streams=(), reward_weights=parsed[None], reward_key=key_map.get(None)),)
    return tuple(
        StreamGroup(
            name=group_name,
            streams=(group_name,),
            reward_weights=weights,
            reward_key=key_map.get(group_name, key_map.get(None)),
        )
        for group_name, weights in parsed.items()
        if group_name is not None
    )


def _extract_rm_scalar(score: Any, *, reward_key: str | None) -> float:
    if isinstance(score, dict):
        if reward_key is None:
            raise ValueError(f"Reward model returned dict keys {sorted(score)} without a --reward-key")
        return float(score[reward_key])
    return float(score)


async def route_rewards(
    args: Any,
    samples: Sequence[Sample],
    stream_groups: Sequence[StreamGroup] | None = None,
    *,
    evaluation: bool = False,
    batched_rm_fn: Callable[..., Any] | None = None,
) -> list[float | dict[str, float]]:
    """Score ``samples`` for every active stream group and return values to assign to ``sample.reward``."""
    sample_list = list(samples)
    if not sample_list:
        return []

    if batched_rm_fn is None:
        from miles.rollout.rm_hub import batched_async_rm

        batched_rm_fn = batched_async_rm

    if getattr(args, "custom_rm_path", None):
        return list(await batched_rm_fn(args, sample_list))

    if evaluation:
        has_per_sample_rm = any(isinstance(s.metadata, dict) and s.metadata.get("rm_type") for s in sample_list)
        if has_per_sample_rm:
            return list(await batched_rm_fn(args, sample_list))
        eval_groups = _resolve_eval_stream_groups(args)
        if eval_groups is None:
            return list(await batched_rm_fn(args, sample_list))
        groups = eval_groups
    else:
        loss_type = getattr(args, "loss_type", None)
        algo_plugin = ALGORITHM_REGISTRY.maybe_get(loss_type) if loss_type else None
        if algo_plugin is not None and not algo_plugin.uses_rewards:
            return [0.0] * len(sample_list)
        groups = (
            tuple(stream_groups) if stream_groups is not None else tuple(getattr(args, "stream_groups", None) or ())
        )
        if not groups:
            return list(await batched_rm_fn(args, sample_list))

    # Collect unique non-"none" reward model names in deterministic order across all groups.
    unique_rms: list[str] = list(
        dict.fromkeys(rm_name for g in groups for rm_name, _ in g.reward_weights if rm_name and rm_name != "none")
    )

    async def _score_one(rm_name: str) -> list[Any]:
        # If the caller injected a custom batched_rm_fn (e.g. unit test), route through it with rm_type set;
        # otherwise invoke the registered RewardPlugin directly.
        if batched_rm_fn is not None and getattr(batched_rm_fn, "__module__", "") != "miles.rollout.rm_hub":
            rm_args = copy.copy(args)
            rm_args.rm_type = rm_name
            return list(await batched_rm_fn(rm_args, sample_list))
        plugin = REWARD_REGISTRY.get(rm_name)
        return list(await plugin.score_batch(args, sample_list))

    scored_by_rm: dict[str, list[Any]] = {}
    if unique_rms:
        results = await asyncio.gather(*(_score_one(rm_name) for rm_name in unique_rms))
        scored_by_rm = dict(zip(unique_rms, results, strict=True))

    if len(groups) == 1:
        group = groups[0]
        if not group.reward_weights or all(rm == "none" for rm, _ in group.reward_weights):
            return [0.0] * len(sample_list)
        # Preserve dict reward when a single unweighted RM returns a dict (e.g. weighted_mixture / custom API)
        # so downstream logging of component keys via --reward-key keeps working unchanged.
        if len(group.reward_weights) == 1 and group.reward_weights[0][1] == 1.0:
            rm_name = group.reward_weights[0][0]
            raw_scores = scored_by_rm[rm_name]
            if isinstance(raw_scores[0], dict):
                return list(raw_scores)
        out_single: list[float] = []
        for i in range(len(sample_list)):
            total = 0.0
            for rm_name, weight in group.reward_weights:
                if rm_name == "none":
                    continue
                total += weight * _extract_rm_scalar(scored_by_rm[rm_name][i], reward_key=group.reward_key)
            out_single.append(total)
        return out_single

    # Multi-group (separate): assemble {group.name: float} directly into each sample's reward.
    out_multi: list[dict[str, float]] = []
    for i in range(len(sample_list)):
        per_group: dict[str, float] = {}
        for group in groups:
            if not group.reward_weights or all(rm == "none" for rm, _ in group.reward_weights):
                per_group[group.name] = 0.0
                continue
            total = 0.0
            for rm_name, weight in group.reward_weights:
                if rm_name == "none":
                    continue
                total += weight * _extract_rm_scalar(scored_by_rm[rm_name][i], reward_key=group.reward_key)
            per_group[group.name] = total
        out_multi.append(per_group)
    return out_multi


def normalize_group_rewards(args: Any, raw_rewards: Sequence[float]) -> list[float]:
    """Apply GRPO / globalize mean/std normalization to one group's raw rewards."""
    rewards_flat = torch.tensor(list(raw_rewards), dtype=torch.float)
    rewards = rewards_flat.view(-1, args.n_samples_per_prompt)
    mean = rewards_flat.mean() if getattr(args, "globalize_reward_mean", False) else rewards.mean(dim=-1, keepdim=True)
    rewards = rewards - mean
    if getattr(args, "grpo_std_normalization", True):
        std = rewards_flat.std() if getattr(args, "globalize_reward_std", False) else rewards.std(dim=-1, keepdim=True)
        # matches flow_grpo's `+ 1e-4` in both stat_tracking branches
        rewards = rewards / (std + 1e-4)
    return rewards.flatten().tolist()


def normalize_rewards_by_group(
    args: Any,
    samples: Sequence[Sample],
    stream_groups: Sequence[StreamGroup],
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Extract and independently normalize per-group rewards from ``sample.reward``."""
    raw_by_group: dict[str, list[float]] = {}
    norm_by_group: dict[str, list[float]] = {}
    for group in stream_groups:
        raw = [sample.get_reward_value(args, group=group) for sample in samples]
        raw_by_group[group.name] = raw
        norm_by_group[group.name] = normalize_group_rewards(args, raw)
    return raw_by_group, norm_by_group
