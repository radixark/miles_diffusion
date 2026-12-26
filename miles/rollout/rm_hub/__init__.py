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


def resolve_reward_weights_by_stream_view(args: Any, stream_view_names: Sequence[str]) -> dict[str, dict[str, float]]:
    """Resolve `--rm-type` into `{stream_view_name: {target: weight}}`."""
    if args.loss_type == "sft_loss":
        return {name: {} for name in stream_view_names}

    has_custom_weights = bool(args.custom_rm_path and (args.rm_type or "").strip())
    if is_extended_rm_expression(args.rm_type) or has_custom_weights:
        for flag, val in (("--reward-key", args.reward_key), ("--eval-reward-key", args.eval_reward_key)):
            if val is not None:
                raise ValueError(
                    f"{flag}={val!r} cannot be combined with weighted, subkey, per-view, or custom-RM "
                    f"--rm-type={args.rm_type!r}; select dict keys inline in --rm-type (e.g. 'audiobox:ce')"
                )

    rm_by_stream_view = parse_rm_type_by_stream_view(args.rm_type)
    names = list(stream_view_names)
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
    for key, val in raw_score.items():
        if isinstance(val, Mapping):
            for subkey, subval in val.items():
                flat[f"{key}:{subkey}"] = float(subval)
        else:
            flat[key] = float(val)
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
    has_custom_weights = args.custom_rm_path is not None and bool((args.rm_type or "").strip())
    if not is_extended_rm_expression(args.rm_type) and not has_custom_weights:
        if args.custom_rm_path is not None:
            return await load_function(args.custom_rm_path)(args, samples, **kwargs)
        return await _score_builtin_by_sample_rm_type(args, samples)

    for sample in samples:
        if isinstance(sample.metadata, dict) and (sample.metadata.get("rm_type") or "").strip():
            raise ValueError(
                f"Per-sample metadata.rm_type={sample.metadata['rm_type']!r} cannot override "
                f"--rm-type={args.rm_type!r} when using weighted/subkey/per-view expressions or --custom-rm-path"
            )
    weights_by_view = args.reward_weights_by_stream_view
    if args.custom_rm_path is not None:
        raw_scores = await load_function(args.custom_rm_path)(args, samples, **kwargs)
        score_dicts = [_flatten_scores(s) if isinstance(s, Mapping) else {} for s in raw_scores]
    else:
        rms = list(
            dict.fromkeys(
                t.partition(":")[0] for w in weights_by_view.values() for t in w if t.partition(":")[0] != "none"
            )
        )
        batches = await asyncio.gather(*(load_builtin_rm(rm)(args, samples) for rm in rms))
        score_dicts = [
            _flatten_scores({rm: batch[i] for rm, batch in zip(rms, batches, strict=True)})
            for i in range(len(samples))
        ]
    return [
        {
            **scores,
            **{
                view: sum(w * (0.0 if t == "none" else scores[t]) for t, w in weights.items())
                for view, weights in weights_by_view.items()
            },
        }
        for scores in score_dicts
    ]
