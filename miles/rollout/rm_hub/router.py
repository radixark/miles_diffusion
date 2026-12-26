"""Union reward routing and per-view GRPO advantage computation.

Evaluates the union of unique reward models across active `RewardSpec`s once
each concurrently, populates explicit `sample.view_rewards` (and per-RM
`sample.rm_scores` for component observability), and keeps `sample.reward` as
the raw reward output.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from miles.rollout.rm_hub import batched_async_rm
from miles.rollout.rm_hub.spec import UNREWARDED_LOSS_TYPES, RewardSpec
from miles.utils.types import Sample


def _extract_rm_scalar(score: Any, *, reward_key: str | None) -> float:
    if isinstance(score, dict):
        if reward_key is None:
            raise ValueError(f"Reward model returned dict keys {sorted(score)} without a --reward-key")
        return float(score[reward_key])
    return float(score)


def _check_no_metadata_override(args: Any, samples: Sequence[Sample]) -> None:
    for sample in samples:
        if isinstance(sample.metadata, dict) and (sample.metadata.get("rm_type") or "").strip():
            raise ValueError(
                f"Per-sample metadata.rm_type={sample.metadata['rm_type']!r} cannot override weighted or per-view "
                f"--rm-type={args.rm_type!r}; use a plain scalar --rm-type or remove metadata.rm_type"
            )


def _resolve_active_specs(
    args: Any,
    reward_specs: Mapping[str, RewardSpec] | None,
    *,
    evaluation: bool,
) -> Mapping[str, RewardSpec]:
    if evaluation:
        if args.eval_reward_specs is not None:
            return args.eval_reward_specs
        return {args.primary_stream: RewardSpec(reward_key=args.eval_reward_key, allow_metadata_override=True)}
    return reward_specs if reward_specs is not None else args.reward_specs


def _uses_passthrough_dispatch(args: Any, specs: Mapping[str, RewardSpec]) -> bool:
    if args.custom_rm_path or not specs or all(not spec.weights for spec in specs.values()):
        return True
    if len(specs) == 1:
        (sole_spec,) = specs.values()
        return sole_spec.allow_metadata_override
    return False


def _required_rm_types(specs: Mapping[str, RewardSpec]) -> list[str]:
    return list(
        dict.fromkeys(
            rm_type for spec in specs.values() for rm_type, _ in spec.weights if rm_type and rm_type != "none"
        )
    )


async def _score_rm_union(
    args: Any,
    samples: list[Sample],
    rm_types: Sequence[str],
    batched_rm_fn: Callable[..., Any],
) -> dict[str, list[Any]]:
    scores_by_rm: dict[str, list[Any]] = {"none": [0.0] * len(samples)}
    if rm_types:
        results = await asyncio.gather(*(batched_rm_fn(args, samples, rm_type=rm_type) for rm_type in rm_types))
        scores_by_rm.update((rm_type, list(scores)) for rm_type, scores in zip(rm_types, results, strict=True))
    return scores_by_rm


def _assign_passthrough_views(
    args: Any,
    samples: list[Sample],
    raw_scores: list[Any],
    specs: Mapping[str, RewardSpec],
) -> None:
    for sample, raw_score in zip(samples, raw_scores, strict=True):
        if isinstance(raw_score, dict):
            view_dict: dict[str, float] = {}
            for view_name, spec in specs.items():
                key = spec.reward_key or args.reward_key or view_name
                if key in raw_score:
                    view_dict[view_name] = float(raw_score[key])
                elif view_name in raw_score:
                    view_dict[view_name] = float(raw_score[view_name])
            sample.view_rewards = view_dict
        elif raw_score is not None:
            sample.view_rewards = dict.fromkeys(specs, float(raw_score))


def _combine_union_rewards(
    samples: list[Sample],
    specs: Mapping[str, RewardSpec],
    rm_types: Sequence[str],
    scores_by_rm: Mapping[str, Sequence[Any]],
    *,
    evaluation: bool,
) -> list[Any]:
    per_view_lists = {
        view_name: [
            sum(
                weight * _extract_rm_scalar(scores_by_rm[rm_type][idx], reward_key=spec.reward_key)
                for rm_type, weight in spec.weights
            )
            for idx in range(len(samples))
        ]
        for view_name, spec in specs.items()
    }
    for idx, sample in enumerate(samples):
        if not evaluation:
            sample.view_rewards = {view_name: per_view_lists[view_name][idx] for view_name in specs}
        if len(rm_types) > 1:
            sample.rm_scores = {
                rm_type: float(scores_by_rm[rm_type][idx])
                for rm_type in rm_types
                if not isinstance(scores_by_rm[rm_type][idx], dict)
            }
    if len(specs) == 1:
        ((sole_name, sole_spec),) = specs.items()
        if len(sole_spec.weights) == 1 and sole_spec.weights[0][1] == 1.0:
            sole_rm = sole_spec.weights[0][0]
            if isinstance(scores_by_rm[sole_rm][0], dict):
                return list(scores_by_rm[sole_rm])
        return per_view_lists[sole_name]
    return [{view_name: per_view_lists[view_name][idx] for view_name in specs} for idx in range(len(samples))]


async def route_rewards(
    args: Any,
    samples: Sequence[Sample],
    reward_specs: Mapping[str, RewardSpec] | None = None,
    *,
    evaluation: bool = False,
    batched_rm_fn: Callable[..., Any] | None = None,
) -> list[Any]:
    """Score `samples` once per unique RM, populate `sample.view_rewards`, and return `sample.reward` values.

    Args:
        args: Parsed CLI namespace carrying reward and loss configuration.
        samples: Rollout samples to score; each sample's `view_rewards` and `rm_scores` are populated in place.
        reward_specs: Optional `{view_name: RewardSpec}` override for `args.reward_specs`.
        evaluation: True during evaluation rollouts.
        batched_rm_fn: Async reward callable defaulting to `miles.rollout.rm_hub.batched_async_rm`.

    Returns:
        Per-sample raw reward values to store in `sample.reward`.
    """
    sample_list = list(samples)
    if not sample_list:
        return []
    scorer_fn = batched_rm_fn if batched_rm_fn is not None else batched_async_rm
    specs = _resolve_active_specs(args, reward_specs, evaluation=evaluation)

    if not evaluation and args.loss_type in UNREWARDED_LOSS_TYPES and not args.custom_rm_path:
        for sample in sample_list:
            sample.view_rewards = dict.fromkeys(specs, 0.0)
        return [0.0] * len(sample_list)

    if _uses_passthrough_dispatch(args, specs):
        raw_scores = list(await scorer_fn(args, sample_list))
        if not evaluation:
            _assign_passthrough_views(args, sample_list, raw_scores, specs)
        return raw_scores

    _check_no_metadata_override(args, sample_list)
    rm_types = _required_rm_types(specs)
    scores_by_rm = await _score_rm_union(args, sample_list, rm_types, scorer_fn)
    return _combine_union_rewards(sample_list, specs, rm_types, scores_by_rm, evaluation=evaluation)


def compute_prompt_advantages(args: Any, rewards: Sequence[float]) -> list[float]:
    """Compute per-sample advantages from one view's pre-group `rewards` via GRPO / globalize normalization."""
    rewards_flat = torch.tensor(list(rewards), dtype=torch.float)
    grouped_rewards = rewards_flat.view(-1, args.n_samples_per_prompt)
    mean = rewards_flat.mean() if args.globalize_reward_mean else grouped_rewards.mean(dim=-1, keepdim=True)
    advantages = grouped_rewards - mean
    if args.grpo_std_normalization:
        std = rewards_flat.std() if args.globalize_reward_std else grouped_rewards.std(dim=-1, keepdim=True)
        # matches flow_grpo's `+ 1e-4` in both stat_tracking branches
        advantages = advantages / (std + 1e-4)
    return advantages.flatten().tolist()


def compute_advantages_by_view(
    args: Any,
    samples: Sequence[Sample],
    view_names: Sequence[str] | None = None,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Extract pre-group `rewards_by_view` and compute post-group `advantages_by_view` for every active view.

    Args:
        args: Parsed CLI namespace carrying GRPO normalization and reward-key flags.
        samples: Scored rollout samples in prompt-group order.
        view_names: Ordered active view names; defaults to `tuple(args.reward_specs)` or `(args.primary_stream,)`.

    Returns:
        Tuple `(rewards_by_view, advantages_by_view)` mapping every `view_name` to its pre-group rewards and post-group advantages.
    """
    names = tuple(view_names) if view_names is not None else (tuple(args.reward_specs) or (args.primary_stream,))
    rewards_by_view: dict[str, list[float]] = {}
    advantages_by_view: dict[str, list[float]] = {}
    for view_name in names:
        view_rewards = [sample.get_view_reward(args, view_name) for sample in samples]
        rewards_by_view[view_name] = view_rewards
        advantages_by_view[view_name] = compute_prompt_advantages(args, view_rewards)
    return rewards_by_view, advantages_by_view
