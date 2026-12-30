from __future__ import annotations

import asyncio
import importlib
import math
import re
from collections.abc import Callable, Sequence
from typing import Any

import torch

from miles.utils.misc import load_function
from miles.utils.types import Sample

BUILTIN_RMS: dict[str, tuple[str, str, str | None]] = {
    "ocr": (".ocr", "ocr_rm", None),
    "pickscore": (".pickscore", "pickscore_rm", "AsyncPickScorePool"),
    "hps": (".hps", "hps_rm", "AsyncHPSPool"),
    "hpsv3": (".hpsv3", "hpsv3_rm", "AsyncHPSv3Pool"),
    "geneval": (".geneval", "geneval_rm", "AsyncGenEvalPool"),
    "clap": (".clap", "clap_rm", "AsyncClapPool"),
    "custom_api": (".api", "custom_api_rm", None),
    "openai_api": (".openai_api", "openai_api_rm", None),
    "dover": (".dover", "dover_rm", "AsyncDOVERPool"),
    "audiobox": (".audiobox", "audiobox_rm", "AsyncAudioboxPool"),
    "videoalign": (".videoalign", "videoalign_rm", "AsyncVideoAlignPool"),
    "desync": (".desync", "desync_rm", "AsyncDesyncPool"),
    "imagebind": (".imagebind", "imagebind_rm", "AsyncImageBindPool"),
}

BUILTIN_RM_TYPES: frozenset[str] = frozenset({"none", *BUILTIN_RMS})
COLOCATED_RM_NAMES: tuple[str, ...] = tuple(name for name, (_, _, pool) in BUILTIN_RMS.items() if pool is not None)
# Declared media inputs per built-in RM (None = dynamic user actor class, e.g. custom_api).
BUILTIN_RM_REQUIRED_MEDIA: dict[str, frozenset[str] | None] = {
    "ocr": frozenset({"visual"}),
    "pickscore": frozenset({"visual"}),
    "hps": frozenset({"visual"}),
    "hpsv3": frozenset({"visual"}),
    "geneval": frozenset({"visual"}),
    "clap": frozenset({"audio"}),
    "custom_api": None,
    "openai_api": frozenset({"visual"}),
    "dover": frozenset({"visual"}),
    "audiobox": frozenset({"audio"}),
    "videoalign": frozenset({"visual"}),
    "desync": frozenset({"visual", "audio"}),
    "imagebind": frozenset({"visual", "audio"}),
}
assert set(BUILTIN_RM_REQUIRED_MEDIA) == set(BUILTIN_RMS)


def rm_may_require_audio(rm_name: str) -> bool:
    """Return True if built-in ``rm_name`` consumes (or may dynamically consume) decoded audio."""
    if rm_name == "none":
        return False
    if rm_name not in BUILTIN_RM_REQUIRED_MEDIA:
        raise ValueError(f"Unknown built-in reward {rm_name!r}; valid: {sorted(BUILTIN_RM_TYPES)}")
    required = BUILTIN_RM_REQUIRED_MEDIA[rm_name]
    return required is None or "audio" in required


_TERM_RE = re.compile(
    r"\s*([+-]?)\s*(?:((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[iI][nN][fF]|[nN][aA][nN])\s*\*\s*)?"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*"
)


def load_builtin_rm(rm_type: str) -> Callable[..., Any]:
    """Load the batch scorer function for a registered built-in `rm_type`."""
    spec = BUILTIN_RMS.get(rm_type)
    if spec is None:
        raise NotImplementedError(f"Rule-based RM for {rm_type!r} is not implemented.")
    module_name, attr_name, _ = spec
    module = importlib.import_module(module_name, package=__name__)
    return getattr(module, attr_name)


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


def parse_rm_type_by_stream_view(
    raw: str | None,
    stream_view_names: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Parse `--rm-type` for `stream_view_names` into `{stream_view_name: {rm_name: weight}}`.

    Examples:
        - `None`, `("visual",)` -> `{"visual": {}}`
        - `"pickscore"`, `("visual",)` -> `{"visual": {"pickscore": 1.0}}`
        - `"0.6*pickscore-0.2*ocr+0.0*hps"`, `("joint",)` ->
          `{"joint": {"pickscore": 0.6, "ocr": -0.2, "hps": 0.0}}`
        - `"visual=pickscore,audio=0.7*clap+0.3*audiobox"`, `("visual", "audio")` ->
          `{"visual": {"pickscore": 1.0}, "audio": {"clap": 0.7, "audiobox": 0.3}}`
    """
    names = list(stream_view_names)
    text = (raw or "").strip()
    if "=" not in text:
        if len(names) > 1:
            raise ValueError(
                f"Multiple stream views {names} require explicit per-view --rm-type='<view>=...' assignments "
                f"(or --stream-mode flatten for a shared reward), got --rm-type={raw!r}"
            )
        weights_by_stream_view = {names[0]: parse_reward_weights(text) if text else {}}
    else:
        parsed: dict[str, dict[str, float]] = {}
        for segment in text.split(","):
            entry = segment.strip()
            if not entry:
                raise ValueError(f"Empty entry in --rm-type {raw!r}")
            key, sep, value = entry.partition("=")
            key, value = key.strip(), value.strip()
            if not sep or not key or not value:
                raise ValueError(f"Invalid --rm-type entry {entry!r}; expected stream_view=value")
            if key in parsed:
                raise ValueError(f"Duplicate stream view {key!r} in --rm-type {raw!r}")
            parsed[key] = parse_reward_weights(value)
        unknown = sorted(set(parsed) - set(names))
        if unknown:
            raise ValueError(f"--rm-type references unknown stream view(s) {unknown}; valid: {names}")
        missing = [name for name in names if name not in parsed]
        if missing:
            raise ValueError(f"--rm-type missing reward assignment for stream view(s) {missing}; valid: {names}")
        weights_by_stream_view = {name: parsed[name] for name in names}

    for weights in weights_by_stream_view.values():
        for rm_name in weights:
            if rm_name not in BUILTIN_RM_TYPES:
                raise ValueError(f"Unknown reward {rm_name!r} in --rm-type; valid: {sorted(BUILTIN_RM_TYPES)}")
    scored_rms = {rm for weights in weights_by_stream_view.values() for rm in weights if rm != "none"}
    for view, weights in weights_by_stream_view.items():
        if view in scored_rms and weights != {view: 1.0}:
            raise ValueError(f"Stream view {view!r} collides with built-in reward {view!r} in --rm-type={raw!r}")
    return weights_by_stream_view


def resolve_reward_weights_by_stream_view(args: Any, stream_view_names: Sequence[str]) -> dict[str, dict[str, float]]:
    """Resolve `--rm-type` into `{stream_view_name: {rm_name: weight}}`."""
    names = list(stream_view_names)
    if len(names) > 1 and args.reward_key is not None:
        raise ValueError(
            f"--reward-key={args.reward_key!r} selects one scalar across all views and cannot be combined with "
            f"multiple stream views {names}"
        )
    if args.loss_type == "sft_loss" or args.custom_rm_path is not None:
        return {name: {} for name in names}

    resolved = parse_rm_type_by_stream_view(args.rm_type, names)
    if args.reward_key is not None and any(resolved.values()):
        valid_keys = {rm for weights in resolved.values() for rm in weights if rm != "none"} | set(names)
        if args.reward_key not in valid_keys:
            raise ValueError(
                f"--reward-key={args.reward_key!r} must be one of {sorted(valid_keys)} for --rm-type={args.rm_type!r}"
            )
    return resolved


def group_zscore_view_rewards(args: Any, samples: Sequence[Sample], stream_view_name: str) -> list[float]:
    """One view's reward per sample: the weighted sum of its items, each z-scored within its prompt group.

    Args:
        args: Run args; ``n_samples_per_prompt`` consecutive samples are one prompt group.
        samples: Samples whose ``reward`` dict holds every item's raw score.
        stream_view_name: The view whose ``{rm_name: weight}`` (``--rm-type`` or the group's ``metadata.rm_type``)
            weighs the items; ``none`` adds nothing.

    Returns:
        The view reward of every sample, in order.
    """
    group_size = args.n_samples_per_prompt
    view_rewards = []
    for start in range(0, len(samples), group_size):
        group = samples[start : start + group_size]
        weights = _sample_weights_by_view(args, group[0])[stream_view_name]
        if any(_sample_weights_by_view(args, sample)[stream_view_name] != weights for sample in group[1:]):
            raise ValueError(
                f"--rm-item-normalization group_zscore z-scores each item within a prompt group, but the samples of "
                f"group {start // group_size} weigh view {stream_view_name!r} differently (metadata.rm_type)"
            )
        total = torch.zeros(len(group))
        for rm_name, weight in weights.items():
            if rm_name == "none":
                continue
            scores = torch.tensor([sample.reward[rm_name] for sample in group], dtype=torch.float)
            # the GRPO normalization's own form, so a z-scored item matches an item GRPO would normalize alone
            total += weight * (scores - scores.mean()) / (scores.std() + 1e-4)
        view_rewards.extend(total.tolist())
    return view_rewards


def requires_decoded_media(args: Any) -> bool:
    """Return True unless every stream view specifies `--rm-type none` without `--custom-rm-path`."""
    if args.custom_rm_path or not args.rm_type:
        return True
    return any(rm_name != "none" for weights in args.reward_weights_by_stream_view.values() for rm_name in weights)


def _sample_metadata_rm_type(sample: Sample) -> str:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    return (metadata.get("rm_type") or "").strip()


def _sample_weights_by_view(args: Any, sample: Sample) -> dict[str, dict[str, float]]:
    override = _sample_metadata_rm_type(sample)
    weights_by_view = (
        parse_rm_type_by_stream_view(override, tuple(args.reward_weights_by_stream_view))
        if override
        else args.reward_weights_by_stream_view
    )
    if any(not weights for weights in weights_by_view.values()):
        raise ValueError(
            "Sample has no reward configured; pass --rm-type, --custom-rm-path, or per-sample metadata.rm_type"
        )
    return weights_by_view


async def async_rm(args, sample: Sample, **kwargs):
    rm_type = _sample_metadata_rm_type(sample) or (args.rm_type or "").strip()
    if rm_type == "none":
        return 0.0
    return (await load_builtin_rm(rm_type)(args, [sample]))[0]


def create_colocated_reward_pools(args, placement_group, slots) -> list:
    """Seat every colocated pool; the rm functions' singleton lookup then finds them."""
    return [
        getattr(importlib.import_module(module_name, package=__name__), pool_attr)(
            args, placement_group=placement_group, slots=slots
        )
        for name, (module_name, _, pool_attr) in BUILTIN_RMS.items()
        if pool_attr is not None and getattr(args, f"{name}_reward_colocate")
    ]


async def batched_async_rm(
    args,
    samples: list[Sample],
    **kwargs,
) -> list[float | dict[str, float]]:
    if not samples:
        return []
    if args.custom_rm_path is not None:
        return await load_function(args.custom_rm_path)(args, samples, **kwargs)

    weights_per_sample = [_sample_weights_by_view(args, sample) for sample in samples]
    indices_by_rm: dict[str, list[int]] = {}
    for idx, weights_by_view in enumerate(weights_per_sample):
        for rm in dict.fromkeys(rm for weights in weights_by_view.values() for rm in weights if rm != "none"):
            indices_by_rm.setdefault(rm, []).append(idx)

    batches = await asyncio.gather(
        *(load_builtin_rm(rm)(args, [samples[i] for i in idxs]) for rm, idxs in indices_by_rm.items())
    )
    raw_per_sample: list[dict[str, float]] = [{} for _ in samples]
    for (rm, idxs), batch in zip(indices_by_rm.items(), batches, strict=True):
        for idx, score in zip(idxs, batch, strict=True):
            raw_per_sample[idx][rm] = float(score)

    return [
        raw
        | {
            view: sum(w * (0.0 if rm == "none" else raw[rm]) for rm, w in weights.items())
            for view, weights in weights_by_view.items()
        }
        for raw, weights_by_view in zip(raw_per_sample, weights_per_sample, strict=True)
    ]
