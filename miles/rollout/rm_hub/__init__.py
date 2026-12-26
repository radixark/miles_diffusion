from __future__ import annotations

import asyncio
import importlib
import math
import re
from collections.abc import Callable, Sequence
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
    r"([A-Za-z_][A-Za-z0-9_]*)\s*"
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
    """Return True when `raw` uses linear-combination (`+`, `-`, `*`) or per-stream-view (`=`) syntax."""
    text = (raw or "").strip()
    return bool(text) and any(char in text for char in ("=", "+", "-", "*"))


def parse_reward_weights(raw: str) -> dict[str, float]:
    """Parse a reward expression such as `"pickscore"`, `"1.0*pickscore+0.0*hps"`, or `"pickscore-0.2*ocr"`."""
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
    """Parse `--rm-type` into `{None: weights}` (shared) or `{stream_view_name: weights}` (per-view).

    Examples:
        - `None` / `""` -> `{}`
        - `"pickscore"` -> `{None: {"pickscore": 1.0}}`
        - `"0.6*pickscore-0.2*ocr+0.0*hps"` -> `{None: {"pickscore": 0.6, "ocr": -0.2, "hps": 0.0}}`
        - `"visual=pickscore,audio=0.7*clap+0.3*audiobox"` ->
          `{"visual": {"pickscore": 1.0}, "audio": {"clap": 0.7, "audiobox": 0.3}}`
    """
    text = (raw or "").strip()
    if not text:
        return {}
    if "=" not in text:
        return {None: parse_reward_weights(text)}
    weights_by_stream_view: dict[str | None, dict[str, float]] = {}
    for segment in text.split(","):
        entry = segment.strip()
        if not entry:
            raise ValueError(f"Empty entry in --rm-type {raw!r}")
        key, sep, value = entry.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key or not value:
            raise ValueError(f"Invalid --rm-type entry {entry!r}; expected stream_view=value")
        if key in weights_by_stream_view:
            raise ValueError(f"Duplicate stream view {key!r} in --rm-type {raw!r}")
        weights_by_stream_view[key] = parse_reward_weights(value)
    return weights_by_stream_view


def _reject_eval_dataset_rm_overrides(args: Any, reason: str) -> None:
    for dataset in args.eval_datasets or ():
        dataset_rm = dataset.rm_type or dataset.metadata_overrides.get("rm_type")
        if dataset_rm and str(dataset_rm).strip():
            raise ValueError(f"Eval dataset {dataset.name!r} sets rm_type={dataset_rm!r}, which {reason}")


def resolve_reward_weights_by_stream_view(args: Any, stream_view_names: Sequence[str]) -> dict[str, dict[str, float]]:
    """Resolve `--rm-type` into `{stream_view_name: {rm_name: weight}}`."""
    names = list(stream_view_names)
    if args.loss_type == "sft_loss":
        return {name: {} for name in names}

    if args.custom_rm_path is not None:
        if len(names) > 1 and args.reward_key is not None:
            raise ValueError(
                f"--reward-key={args.reward_key!r} selects one scalar across all views and cannot be combined with "
                f"multiple stream views {names}; return per-view keys directly from --custom-rm-path"
            )
        _reject_eval_dataset_rm_overrides(args, "is ignored when --custom-rm-path replaces built-in dispatch")
        return {name: {} for name in names}

    if args.reward_key is not None:
        raise ValueError(
            f"--reward-key={args.reward_key!r} is only valid with a dict-returning --custom-rm-path; "
            f"built-in --rm-type={args.rm_type!r} computes stream-view rewards directly"
        )

    is_extended = is_extended_rm_expression(args.rm_type)
    if not is_extended and args.eval_reward_key is not None:
        raise ValueError(
            f"--eval-reward-key={args.eval_reward_key!r} requires a dict-valued reward "
            f"(--custom-rm-path or weighted/per-view --rm-type), got scalar --rm-type={args.rm_type!r}"
        )
    if is_extended:
        _reject_eval_dataset_rm_overrides(args, f"cannot override weighted or per-view --rm-type={args.rm_type!r}")

    weights_by_stream_view = parse_rm_type_by_stream_view(args.rm_type)
    if len(names) > 1 and (not weights_by_stream_view or None in weights_by_stream_view):
        raise ValueError(
            f"Multiple stream views {names} require explicit per-view --rm-type='<view>=...' assignments "
            f"(or --stream-mode flatten for a shared reward), got --rm-type={args.rm_type!r}"
        )
    if weights_by_stream_view and None not in weights_by_stream_view:
        unknown = sorted(set(weights_by_stream_view) - set(names))
        if unknown:
            raise ValueError(f"--rm-type references unknown stream view(s) {unknown}; valid: {names}")
        missing = [name for name in names if name not in weights_by_stream_view]
        if missing:
            raise ValueError(f"--rm-type missing reward assignment for stream view(s) {missing}; valid: {names}")

    for weights in weights_by_stream_view.values():
        for rm_name in weights:
            if rm_name not in BUILTIN_RM_TYPES:
                raise ValueError(f"Unknown reward {rm_name!r} in --rm-type; valid: {sorted(BUILTIN_RM_TYPES)}")

    resolved = {name: dict(weights_by_stream_view.get(name, weights_by_stream_view.get(None, {}))) for name in names}
    if is_extended:
        scored_rms = {rm for weights in resolved.values() for rm in weights if rm != "none"}
        for view, weights in resolved.items():
            if view in scored_rms and weights != {view: 1.0}:
                raise ValueError(
                    f"Stream view {view!r} collides with built-in reward {view!r} in --rm-type={args.rm_type!r}"
                )
        if args.eval_reward_key is not None:
            valid_eval_keys = sorted(set(names) | scored_rms)
            if args.eval_reward_key not in valid_eval_keys:
                raise ValueError(
                    f"--eval-reward-key={args.eval_reward_key!r} not in active stream views or scored rewards "
                    f"{valid_eval_keys}"
                )
    return resolved


def requires_decoded_media(args: Any) -> bool:
    """Return True unless every stream view specifies `--rm-type none` without `--custom-rm-path`."""
    if args.custom_rm_path or not args.rm_type:
        return True
    return any(rm_name != "none" for weights in args.reward_weights_by_stream_view.values() for rm_name in weights)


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
    if args.custom_rm_path is not None:
        return await load_function(args.custom_rm_path)(args, samples, **kwargs)
    if not is_extended_rm_expression(args.rm_type):
        return await _score_builtin_by_sample_rm_type(args, samples)

    for sample in samples:
        if isinstance(sample.metadata, dict) and (sample.metadata.get("rm_type") or "").strip():
            raise ValueError(
                f"Per-sample metadata.rm_type={sample.metadata['rm_type']!r} cannot override "
                f"weighted or per-view --rm-type={args.rm_type!r}"
            )
    weights_by_view = args.reward_weights_by_stream_view
    rms = list(
        dict.fromkeys(rm_name for weights in weights_by_view.values() for rm_name in weights if rm_name != "none")
    )
    batches = await asyncio.gather(*(load_builtin_rm(rm)(args, samples) for rm in rms))
    batches_by_rm = dict(zip(rms, batches, strict=True))
    return [
        {
            **{rm: float(batches_by_rm[rm][i]) for rm in rms},
            **{
                view: sum(
                    weight * (0.0 if rm_name == "none" else float(batches_by_rm[rm_name][i]))
                    for rm_name, weight in weights.items()
                )
                for view, weights in weights_by_view.items()
            },
        }
        for i in range(len(samples))
    ]
