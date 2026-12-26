"""Two-step reward routing (RM union scoring -> per-stream-view linear combination) and GRPO reward normalization."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from miles.rollout.rm_hub import batched_async_rm
from miles.rollout.rm_hub.spec import (
    UNREWARDED_LOSS_TYPES,
    RewardSpec,
    is_extended_rm_expression,
    resolve_reward_specs,
)
from miles.utils.types import Sample


def _check_no_metadata_override(args: Any, samples: Sequence[Sample]) -> None:
    if not is_extended_rm_expression(args.rm_type):
        return
    for sample in samples:
        if isinstance(sample.metadata, dict) and (sample.metadata.get("rm_type") or "").strip():
            raise ValueError(
                f"Per-sample metadata.rm_type={sample.metadata['rm_type']!r} cannot override extended "
                f"--rm-type={args.rm_type!r}; use a plain scalar --rm-type or remove metadata.rm_type"
            )


def _lookup_term(score_table: Any, target: str | None, reward_key: str | None) -> float:
    rm_name, has_subkey, subkey = target.partition(":") if target is not None else (None, "", "")
    value = score_table[rm_name] if isinstance(score_table, dict) else score_table
    if value is None:
        return 0.0
    if has_subkey:
        return float(value[subkey])
    if isinstance(value, dict):
        if reward_key is None:
            raise ValueError(f"Reward {rm_name!r} returned dict keys {sorted(value)} without --reward-key or 'rm:key'")
        return float(value[reward_key])
    return float(value)


def _combine_stream_view(
    score_table: Any, stream_view_name: str, spec: RewardSpec, *, custom_rm: bool
) -> float | None:
    if spec.weights:
        return sum(weight * _lookup_term(score_table, target, spec.reward_key) for target, weight in spec.weights)
    if not custom_rm:
        return 0.0
    if score_table is None:
        return None
    if isinstance(score_table, dict):
        key = spec.reward_key or stream_view_name
        if key in score_table:
            return float(score_table[key])
        return float(score_table[stream_view_name]) if stream_view_name in score_table else None
    return float(score_table)


async def route_rewards(
    args: Any,
    samples: Sequence[Sample],
    reward_specs: Mapping[str, RewardSpec] | None = None,
    *,
    evaluation: bool = False,
    batched_rm_fn: Callable[..., Any] | None = None,
) -> list[Any]:
    """Score the union of required RMs once per sample, then combine each `StreamView` into `sample.stream_view_rewards`.

    Args:
        args: Parsed CLI namespace carrying reward and loss configuration.
        samples: Rollout samples; each sample's `stream_view_rewards` is populated with per-StreamView combinations.
        reward_specs: Optional `{stream_view_name: RewardSpec}` override.
        evaluation: True during evaluation rollouts.
        batched_rm_fn: Async reward callable defaulting to `miles.rollout.rm_hub.batched_async_rm`.

    Returns:
        Per-sample raw RM scores for `sample.reward` (scalar/dict for 1 RM, `{rm_name: score}` for >1 RMs).
    """
    sample_list = list(samples)
    if not sample_list:
        return []
    scorer_fn = batched_rm_fn if batched_rm_fn is not None else batched_async_rm
    base_stream_views = tuple(args.reward_specs) or (args.primary_stream,)
    specs = (
        reward_specs
        if reward_specs is not None
        else (
            resolve_reward_specs(args, base_stream_views, evaluation=True)
            if evaluation
            else (args.reward_specs or resolve_reward_specs(args, base_stream_views))
        )
    )

    if args.custom_rm_path:
        raw_rewards = list(await scorer_fn(args, sample_list))
        for sample, raw_score in zip(sample_list, raw_rewards, strict=True):
            sample.stream_view_rewards = {
                stream_view_name: val
                for stream_view_name, spec in specs.items()
                if (val := _combine_stream_view(raw_score, stream_view_name, spec, custom_rm=True)) is not None
            }
        return raw_rewards

    _check_no_metadata_override(args, sample_list)
    unrewarded = not evaluation and args.loss_type in UNREWARDED_LOSS_TYPES

    per_sample_weights: list[dict[str, tuple[tuple[str | None, float], ...]]] = []
    indices_by_rm: dict[str | None, list[int]] = {}
    per_sample_rms: list[list[str | None]] = []
    for idx, sample in enumerate(sample_list):
        meta_rm = (sample.metadata.get("rm_type") or "").strip() if isinstance(sample.metadata, dict) else ""
        weights_by_stream_view: dict[str, tuple[tuple[str | None, float], ...]] = {}
        sample_rms: list[str | None] = []
        for stream_view_name, spec in specs.items():
            if unrewarded:
                weights: tuple[tuple[str | None, float], ...] = ()
            elif meta_rm:
                weights = ((meta_rm, 1.0),)
            elif spec.weights:
                weights = spec.weights
            else:
                weights = ((None, 1.0),)
            weights_by_stream_view[stream_view_name] = weights
            for target, _ in weights:
                rm_name = target.partition(":")[0] if target is not None else None
                if rm_name != "none" and rm_name not in sample_rms:
                    sample_rms.append(rm_name)
                    indices_by_rm.setdefault(rm_name, []).append(idx)
        per_sample_weights.append(weights_by_stream_view)
        per_sample_rms.append(sample_rms)

    rm_names = list(indices_by_rm)
    rm_batches = await asyncio.gather(
        *(
            (
                scorer_fn(args, [sample_list[i] for i in indices_by_rm[rm]])
                if rm is None
                else scorer_fn(args, [sample_list[i] for i in indices_by_rm[rm]], rm_type=rm)
            )
            for rm in rm_names
        )
    )
    score_tables: list[dict[str | None, Any]] = [{"none": 0.0} for _ in sample_list]
    for rm_name, batch_scores in zip(rm_names, rm_batches, strict=True):
        for sample_idx, score in zip(indices_by_rm[rm_name], batch_scores, strict=True):
            score_tables[sample_idx][rm_name] = score

    raw_rewards: list[Any] = []
    for idx, sample in enumerate(sample_list):
        table = score_tables[idx]
        active_rms = per_sample_rms[idx]
        sample.stream_view_rewards = {
            stream_view_name: sum(
                weight * _lookup_term(table, target, specs[stream_view_name].reward_key)
                for target, weight in per_sample_weights[idx][stream_view_name]
            )
            for stream_view_name in specs
        }
        if not active_rms:
            raw_rewards.append(0.0)
        elif len(active_rms) == 1:
            raw_rewards.append(table[active_rms[0]])
        else:
            raw_rewards.append({rm: table[rm] for rm in active_rms if rm is not None})
    return raw_rewards


def normalize_prompt_rewards(args: Any, raw_rewards: Sequence[float]) -> list[float]:
    """Normalize one `StreamView`'s `raw_rewards` across prompt groups (GRPO / globalize mean and std)."""
    rewards_flat = torch.tensor(list(raw_rewards), dtype=torch.float)
    rewards = rewards_flat.view(-1, args.n_samples_per_prompt)
    mean = rewards_flat.mean() if args.globalize_reward_mean else rewards.mean(dim=-1, keepdim=True)
    rewards = rewards - mean
    if args.grpo_std_normalization:
        std = rewards_flat.std() if args.globalize_reward_std else rewards.std(dim=-1, keepdim=True)
        # matches flow_grpo's `+ 1e-4` in both stat_tracking branches
        rewards = rewards / (std + 1e-4)
    return rewards.flatten().tolist()


def normalize_rewards_by_stream_view(
    args: Any,
    samples: Sequence[Sample],
    stream_view_names: Sequence[str] | None = None,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Return `(raw_rewards_by_stream_view, rewards_by_stream_view)` matching `RolloutManager._post_process_rewards`."""
    names = (
        tuple(stream_view_names)
        if stream_view_names is not None
        else (tuple(args.reward_specs) or (args.primary_stream,))
    )
    raw_rewards_by_stream_view: dict[str, list[float]] = {}
    rewards_by_stream_view: dict[str, list[float]] = {}
    for stream_view_name in names:
        raw_rewards = [sample.get_stream_view_reward(args, stream_view_name) for sample in samples]
        raw_rewards_by_stream_view[stream_view_name] = raw_rewards
        rewards_by_stream_view[stream_view_name] = normalize_prompt_rewards(args, raw_rewards)
    return raw_rewards_by_stream_view, rewards_by_stream_view
