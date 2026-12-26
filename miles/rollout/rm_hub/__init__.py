from __future__ import annotations

import asyncio
import importlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from miles.utils.misc import load_function
from miles.utils.types import Sample

BUILTIN_RMS: dict[str, tuple[str, str]] = {
    "ocr": (".ocr", "ocr_rm"),
    "pickscore": (".pickscore", "pickscore_rm"),
    "hps": (".hps", "hps_rm"),
    "hpsv3": (".hpsv3", "hpsv3_rm"),
    "geneval": (".geneval", "geneval_rm"),
    "clap": (".clap", "clap_rm"),
    "custom_api": (".api", "custom_api_rm"),
    "openai_api": (".openai_api", "openai_api_rm"),
    "dover": (".dover", "dover_rm"),
    "audiobox": (".audiobox", "audiobox_rm"),
}

BUILTIN_RM_TYPES: frozenset[str] = frozenset({"none", *BUILTIN_RMS})

_TERM_RE = re.compile(
    r"\s*([+-]?)\s*(?:((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[iI][nN][fF]|[nN][aA][nN])\s*\*\s*)?"
    r"([A-Za-z_][A-Za-z0-9_]*(?::[A-Za-z_][A-Za-z0-9_]*)?)\s*"
)


def load_builtin_rm(rm_type: str) -> Callable[..., Any]:
    """Load the batch scorer function for a registered built-in `rm_type`."""
    spec = BUILTIN_RMS.get(rm_type)
    if spec is None:
        raise NotImplementedError(f"Rule-based RM for {rm_type!r} is not implemented.")
    module_name, attr_name = spec
    module = importlib.import_module(module_name, package=__name__)
    return getattr(module, attr_name)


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
    weights_by_stream_view: dict[str | None, dict[str, float]] = {}
    for segment in text.split(","):
        entry = segment.strip()
        if not entry:
            continue
        key, sep, value = entry.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key or not value:
            raise ValueError(f"Invalid --rm-type entry {entry!r}; expected stream_view=value")
        if key in weights_by_stream_view:
            raise ValueError(f"Duplicate stream view {key!r} in --rm-type {raw!r}")
        weights_by_stream_view[key] = parse_reward_weights(value)
    return weights_by_stream_view


def resolve_reward_weights_by_stream_view(args: Any, stream_view_names: Sequence[str]) -> dict[str, dict[str, float]]:
    """Resolve `--rm-type` into `{stream_view_name: {target: weight}}`."""
    names = list(stream_view_names)
    if args.loss_type == "sft_loss":
        return {name: {} for name in names}

    if len(names) > 1 and args.reward_key is not None:
        raise ValueError(
            f"--reward-key={args.reward_key!r} selects one scalar across all views and cannot be combined with "
            f"multiple stream views {names}; assign per-view expressions via --rm-type='<view>=...'"
        )

    is_extended = is_extended_rm_expression(args.rm_type)
    if is_extended:
        for flag_name, key_name in (("--reward-key", args.reward_key), ("--eval-reward-key", args.eval_reward_key)):
            if key_name is not None:
                raise ValueError(
                    f"{flag_name}={key_name!r} cannot be combined with weighted, subkey, or per-view "
                    f"--rm-type={args.rm_type!r}; select dict keys inline in --rm-type (e.g. 'audiobox:ce')"
                )
        for dataset in args.eval_datasets or ():
            dataset_rm = dataset.rm_type or dataset.metadata_overrides.get("rm_type")
            if dataset_rm and str(dataset_rm).strip():
                raise ValueError(
                    f"Eval dataset {dataset.name!r} sets rm_type={dataset_rm!r}, which cannot override "
                    f"weighted, subkey, or per-view --rm-type={args.rm_type!r}"
                )

    weights_by_stream_view = (
        parse_rm_type_by_stream_view(args.rm_type) if (is_extended or not args.custom_rm_path) else {}
    )
    if weights_by_stream_view and None not in weights_by_stream_view:
        unknown = sorted(set(weights_by_stream_view) - set(names))
        if unknown:
            raise ValueError(f"--rm-type references unknown stream view(s) {unknown}; valid: {names}")
        missing = [name for name in names if name not in weights_by_stream_view]
        if missing:
            raise ValueError(f"--rm-type missing reward assignment for stream view(s) {missing}; valid: {names}")

    for weights in weights_by_stream_view.values():
        for target in weights:
            rm_name, _, _ = target.partition(":")
            if args.custom_rm_path:
                if rm_name == "none":
                    raise ValueError(
                        f"--rm-type={args.rm_type!r} cannot reference 'none' when --custom-rm-path is set"
                    )
            elif rm_name not in BUILTIN_RM_TYPES:
                raise ValueError(f"Unknown reward {rm_name!r} in --rm-type; valid: {sorted(BUILTIN_RM_TYPES)}")

    return {name: dict(weights_by_stream_view.get(name, weights_by_stream_view.get(None, {}))) for name in names}


def requires_decoded_media(args: Any) -> bool:
    """Return True unless every stream view specifies `--rm-type none` without `--custom-rm-path`."""
    if args.custom_rm_path or not args.rm_type:
        return True
    return any(
        target.partition(":")[0] != "none"
        for weights in args.reward_weights_by_stream_view.values()
        for target in weights
    )


def _resolve_rm_type(args, sample: Sample) -> str:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    return (metadata.get("rm_type") or args.rm_type or "").strip()


async def async_rm(args, sample: Sample, **kwargs):
    rm_type = _resolve_rm_type(args, sample)
    if rm_type == "none":
        return 0.0
    return (await load_builtin_rm(rm_type)(args, [sample]))[0]


def create_colocated_reward_pools(args, placement_group, slots) -> list:
    """Seat every colocated pool; the rm functions' singleton lookup then finds them."""
    pools = []
    if args.pickscore_reward_colocate:
        from .pickscore import AsyncPickScorePool

        pools.append(AsyncPickScorePool(args, placement_group=placement_group, slots=slots))
    if args.hps_reward_colocate:
        from .hps import AsyncHPSPool

        pools.append(AsyncHPSPool(args, placement_group=placement_group, slots=slots))
    if args.hpsv3_reward_colocate:
        from .hpsv3 import AsyncHPSv3Pool

        pools.append(AsyncHPSv3Pool(args, placement_group=placement_group, slots=slots))
    if args.geneval_reward_colocate:
        from .geneval import AsyncGenEvalPool

        pools.append(AsyncGenEvalPool(args, placement_group=placement_group, slots=slots))
    if args.clap_reward_colocate:
        from .clap import AsyncClapPool

        pools.append(AsyncClapPool(args, placement_group=placement_group, slots=slots))
    if args.dover_reward_colocate:
        from .dover import AsyncDOVERPool

        pools.append(AsyncDOVERPool(args, placement_group=placement_group, slots=slots))
    if args.audiobox_reward_colocate:
        from .audiobox import AsyncAudioboxPool

        pools.append(AsyncAudioboxPool(args, placement_group=placement_group, slots=slots))
    return pools


def _flatten_scores(raw_score: Mapping[str, Any]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for score_name, score_value in raw_score.items():
        if isinstance(score_value, Mapping):
            for subkey, subscore in score_value.items():
                flat[f"{score_name}:{subkey}"] = float(subscore)
        else:
            flat[score_name] = float(score_value)
    return flat


async def _score_builtin_by_sample_rm_type(args, samples: list[Sample]) -> list[Any]:
    indices_by_rm: dict[str, list[int]] = {}
    for idx, sample in enumerate(samples):
        indices_by_rm.setdefault(_resolve_rm_type(args, sample), []).append(idx)
    if len(indices_by_rm) == 1:
        (sole_rm,) = indices_by_rm
        return [0.0] * len(samples) if sole_rm == "none" else list(await load_builtin_rm(sole_rm)(args, samples))
    rm_names = [rm for rm in indices_by_rm if rm != "none"]
    batches = await asyncio.gather(
        *(load_builtin_rm(rm)(args, [samples[i] for i in indices_by_rm[rm]]) for rm in rm_names)
    )
    out: list[Any] = [0.0] * len(samples)
    for rm, batch in zip(rm_names, batches, strict=True):
        for idx, score in zip(indices_by_rm[rm], batch, strict=True):
            out[idx] = score
    return out


async def batched_async_rm(
    args,
    samples: list[Sample],
    **kwargs,
) -> list[int | float | dict[str, float]]:
    if not samples:
        return []
    if not is_extended_rm_expression(args.rm_type):
        if args.custom_rm_path is not None:
            return await load_function(args.custom_rm_path)(args, samples, **kwargs)
        return await _score_builtin_by_sample_rm_type(args, samples)

    for sample in samples:
        if isinstance(sample.metadata, dict) and (sample.metadata.get("rm_type") or "").strip():
            raise ValueError(
                f"Per-sample metadata.rm_type={sample.metadata['rm_type']!r} cannot override "
                f"weighted, subkey, or per-view --rm-type={args.rm_type!r}"
            )
    weights_by_view = args.reward_weights_by_stream_view
    if args.custom_rm_path is not None:
        raw_scores = await load_function(args.custom_rm_path)(args, samples, **kwargs)
        score_dicts: list[dict[str, float]] = []
        for raw_score in raw_scores:
            if not isinstance(raw_score, Mapping):
                raise TypeError(
                    f"--custom-rm-path {args.custom_rm_path!r} combined with --rm-type={args.rm_type!r} must "
                    f"return a Mapping per sample, got {type(raw_score).__name__}"
                )
            score_dicts.append(_flatten_scores(raw_score))
    else:
        rms = list(
            dict.fromkeys(
                target.partition(":")[0]
                for weights in weights_by_view.values()
                for target in weights
                if target.partition(":")[0] != "none"
            )
        )
        batches = await asyncio.gather(*(load_builtin_rm(rm)(args, samples) for rm in rms))
        score_dicts = [
            _flatten_scores({rm: batch[i] for rm, batch in zip(rms, batches, strict=True)})
            for i in range(len(samples))
        ]
    combined: list[dict[str, float]] = []
    for scores in score_dicts:
        view_scores: dict[str, float] = {}
        for view, weights in weights_by_view.items():
            total = 0.0
            for target, weight in weights.items():
                if target == "none":
                    continue
                if target not in scores:
                    raise KeyError(
                        f"Reward target {target!r} from --rm-type={args.rm_type!r} missing from scored keys "
                        f"{sorted(scores)}"
                    )
                total += weight * scores[target]
            view_scores[view] = total
        combined.append({**scores, **view_scores})
    return combined
