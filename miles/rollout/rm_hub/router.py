"""Two-step reward routing (RM union scoring -> per-stream-view linear combination) and GRPO normalization."""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from miles.rollout.rm_hub import BUILTIN_RM_TYPES, batched_async_rm
from miles.utils.types import Sample

UNREWARDED_LOSS_TYPES = frozenset({"sft_loss"})

_TERM_RE = re.compile(
    r"\s*([+-]?)\s*(?:((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[iI][nN][fF]|[nN][aA][nN])\s*\*\s*)?"
    r"([A-Za-z_][A-Za-z0-9_]*(?::[A-Za-z_][A-Za-z0-9_]*)?)\s*"
)


def is_extended_rm_expression(raw: str | None) -> bool:
    """Return True when `raw` uses linear-combination (`+`, `-`, `*`), subkey (`:`), or per-stream-view (`=`) syntax."""
    text = (raw or "").strip()
    return bool(text) and any(char in text for char in ("=", "+", "-", "*", ":"))


def parse_reward_weights(raw: str) -> dict[str, float]:
    """Parse a reward expression such as `"pickscore"`, `"1.0*pickscore+0.0*hps"`, or `"pickscore-0.2*audiobox:ce"`."""
    text = raw.strip()
    if not text:
        raise ValueError("Reward expression must be non-empty")
    weights: dict[str, float] = {}
    pos = 0
    while pos < len(text):
        match = _TERM_RE.match(text, pos)
        if match is None or (pos > 0 and not match.group(1)):
            raise ValueError(f"Malformed reward expression {raw!r}")
        sign_str, weight_str, target = match.groups()
        sign = -1.0 if sign_str == "-" else 1.0
        weight = sign * (float(weight_str) if weight_str is not None else 1.0)
        if not math.isfinite(weight):
            raise ValueError(f"Reward weight must be finite, got {weight} in {raw!r}")
        if target in weights:
            raise ValueError(f"Duplicate reward {target!r} in {raw!r}")
        weights[target] = weight
        pos = match.end()
    return weights


def parse_rm_type_by_stream_view(raw: str | None) -> dict[str | None, dict[str, float]]:
    """Parse `--rm-type` into `{None: weights}` or `{stream_view_name: weights}`."""
    text = (raw or "").strip()
    if not text:
        return {}
    if "=" not in text:
        return {None: parse_reward_weights(text)}
    parsed: dict[str | None, dict[str, float]] = {}
    for segment in text.split(","):
        entry = segment.strip()
        if not entry:
            continue
        key, sep, value = entry.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key or not value:
            raise ValueError(f"Invalid --rm-type entry {entry!r}; expected stream_view=value")
        if key in parsed:
            raise ValueError(f"Duplicate stream view {key!r} in --rm-type {raw!r}")
        parsed[key] = parse_reward_weights(value)
    return parsed


def resolve_reward_weights_by_stream_view(
    args: Any, stream_view_names: Sequence[str], *, evaluation: bool = False
) -> dict[str, dict[str, float]]:
    """Resolve `--rm-type` into `{stream_view_name: {target: weight}}`."""
    if not evaluation and args.loss_type in UNREWARDED_LOSS_TYPES and not args.custom_rm_path:
        return {name: {} for name in stream_view_names}

    rm_by_stream_view = parse_rm_type_by_stream_view(args.rm_type)
    names = (
        list(rm_by_stream_view)
        if (evaluation and rm_by_stream_view and None not in rm_by_stream_view and len(stream_view_names) <= 1)
        else list(stream_view_names)
    )

    if rm_by_stream_view and None not in rm_by_stream_view:
        unknown = sorted(set(rm_by_stream_view) - set(names))
        if unknown:
            raise ValueError(f"--rm-type references unknown stream view(s) {unknown}; valid: {names}")
        missing = [name for name in names if name not in rm_by_stream_view]
        if missing:
            raise ValueError(f"--rm-type missing reward assignment for stream view(s) {missing}; valid: {names}")

    if not args.custom_rm_path:
        for weights in rm_by_stream_view.values():
            for target in weights:
                rm_name, _, _ = target.partition(":")
                if rm_name not in BUILTIN_RM_TYPES:
                    raise ValueError(f"Unknown reward {rm_name!r} in --rm-type; valid: {sorted(BUILTIN_RM_TYPES)}")

    return {name: dict(rm_by_stream_view.get(name, rm_by_stream_view.get(None, {}))) for name in names}


def requires_decoded_media(args: Any) -> bool:
    """Return True unless every stream view specifies `--rm-type none` without `--custom-rm-path`."""
    if args.custom_rm_path or not args.rm_type:
        return True
    parsed = parse_rm_type_by_stream_view(args.rm_type)
    return any(target.partition(":")[0] != "none" for weights in parsed.values() for target in weights)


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


def _flatten_raw_dict(raw_score: Mapping[str, Any]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, val in raw_score.items():
        if isinstance(val, dict):
            for subkey, subval in val.items():
                flat[f"{key}:{subkey}"] = float(subval)
        else:
            flat[key] = float(val)
    return flat


async def route_rewards(
    args: Any,
    samples: Sequence[Sample],
    reward_weights_by_stream_view: Mapping[str, Mapping[str, float]] | None = None,
    *,
    evaluation: bool = False,
    batched_rm_fn: Callable[..., Any] | None = None,
) -> list[Any]:
    """Score the union of required RMs once per sample and return `sample.reward` scalars or dicts."""
    sample_list = list(samples)
    if not sample_list:
        return []
    scorer_fn = batched_rm_fn if batched_rm_fn is not None else batched_async_rm
    base_stream_views = tuple(args.reward_weights_by_stream_view) or (args.primary_stream,)
    weights_by_stream_view = (
        reward_weights_by_stream_view
        if reward_weights_by_stream_view is not None
        else (
            resolve_reward_weights_by_stream_view(args, base_stream_views, evaluation=True)
            if evaluation
            else (args.reward_weights_by_stream_view or resolve_reward_weights_by_stream_view(args, base_stream_views))
        )
    )
    reward_key = args.eval_reward_key if evaluation and args.eval_reward_key is not None else args.reward_key

    if args.custom_rm_path:
        raw_scores = list(await scorer_fn(args, sample_list))
        if not any(weights_by_stream_view.values()):
            return raw_scores
        combined_rewards: list[Any] = []
        for raw_score in raw_scores:
            combined_by_view = {
                stream_view_name: sum(
                    weight * _lookup_term(raw_score, target, reward_key) for target, weight in weights.items()
                )
                for stream_view_name, weights in weights_by_stream_view.items()
            }
            raw_components = _flatten_raw_dict(raw_score) if isinstance(raw_score, Mapping) else {}
            combined_rewards.append({**raw_components, **combined_by_view})
        return combined_rewards

    _check_no_metadata_override(args, sample_list)
    unrewarded = not evaluation and args.loss_type in UNREWARDED_LOSS_TYPES

    per_sample_weights: list[dict[str, Mapping[str | None, float]]] = []
    indices_by_rm: dict[str | None, list[int]] = {}
    per_sample_rms: list[list[str | None]] = []
    for idx, sample in enumerate(sample_list):
        meta_rm = (sample.metadata.get("rm_type") or "").strip() if isinstance(sample.metadata, dict) else ""
        sample_weights_by_stream_view: dict[str, Mapping[str | None, float]] = {}
        sample_rms: list[str | None] = []
        for stream_view_name, configured_weights in weights_by_stream_view.items():
            if unrewarded:
                weights: Mapping[str | None, float] = {}
            elif meta_rm:
                weights = {meta_rm: 1.0}
            elif configured_weights:
                weights = configured_weights
            else:
                weights = {None: 1.0}
            sample_weights_by_stream_view[stream_view_name] = weights
            for target in weights:
                rm_name = target.partition(":")[0] if target is not None else None
                if rm_name != "none" and rm_name not in sample_rms:
                    sample_rms.append(rm_name)
                    indices_by_rm.setdefault(rm_name, []).append(idx)
        per_sample_weights.append(sample_weights_by_stream_view)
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

    has_explicit_formula = any(
        len(weights) > 1 or any(":" in target or weight != 1.0 for target, weight in weights.items())
        for weights in weights_by_stream_view.values()
    )
    is_dict_output = is_extended_rm_expression(args.rm_type) or len(weights_by_stream_view) > 1 or has_explicit_formula

    rewards: list[Any] = []
    for idx in range(len(sample_list)):
        table = score_tables[idx]
        active_rms = per_sample_rms[idx]
        if not is_dict_output:
            rewards.append(0.0 if not active_rms else table[active_rms[0]])
            continue
        reward_dict: dict[str, float] = {}
        for rm in active_rms:
            if rm is None:
                continue
            raw_val = table[rm]
            if isinstance(raw_val, Mapping):
                reward_dict.update(_flatten_raw_dict({rm: raw_val}))
            else:
                reward_dict[rm] = float(raw_val)
        for stream_view_name in weights_by_stream_view:
            reward_dict[stream_view_name] = sum(
                weight * _lookup_term(table, target, reward_key)
                for target, weight in per_sample_weights[idx][stream_view_name].items()
            )
        rewards.append(reward_dict)
    return rewards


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
        else (tuple(args.reward_weights_by_stream_view) or (args.primary_stream,))
    )
    raw_rewards_by_stream_view: dict[str, list[float]] = {}
    rewards_by_stream_view: dict[str, list[float]] = {}
    for stream_view_name in names:
        raw_rewards = [sample.get_reward_value(args, stream_view_name) for sample in samples]
        raw_rewards_by_stream_view[stream_view_name] = raw_rewards
        rewards_by_stream_view[stream_view_name] = normalize_prompt_rewards(args, raw_rewards)
    return raw_rewards_by_stream_view, rewards_by_stream_view
