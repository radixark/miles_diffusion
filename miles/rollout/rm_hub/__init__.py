import asyncio
import importlib
from collections.abc import Callable
from typing import Any

from miles.utils.misc import load_function
from miles.utils.types import Sample

BUILTIN_RM_SPECS: dict[str, tuple[str, str]] = {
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

BUILTIN_RM_TYPES: frozenset[str] = frozenset({"none", *BUILTIN_RM_SPECS})


def load_builtin_rm(rm_type: str) -> Callable[..., Any]:
    """Load the batch scorer function for a registered built-in `rm_type`."""
    spec = BUILTIN_RM_SPECS.get(rm_type)
    if spec is None:
        raise NotImplementedError(f"Rule-based RM for {rm_type!r} is not implemented.")
    module_name, attr_name = spec
    module = importlib.import_module(module_name, package=__name__)
    return getattr(module, attr_name)


def _resolve_rm_type(args, sample: Sample, *, rm_type: str | None = None) -> str:
    if rm_type is not None:
        return rm_type.strip()
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    return (metadata.get("rm_type") or args.rm_type or "").strip()


async def async_rm(args, sample: Sample, *, rm_type: str | None = None, **kwargs):
    resolved = _resolve_rm_type(args, sample, rm_type=rm_type)
    if resolved == "none":
        return 0.0
    scorer = load_builtin_rm(resolved)
    return (await scorer(args, [sample]))[0]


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


async def batched_async_rm(
    args,
    samples: list[Sample],
    *,
    rm_type: str | None = None,
    **kwargs,
) -> list[int | float | dict[str, Any]]:
    if args.custom_rm_path is not None:
        rm_function = load_function(args.custom_rm_path)
        return await rm_function(args, samples, **kwargs)

    if samples:
        rm_types = [_resolve_rm_type(args, sample, rm_type=rm_type) for sample in samples]
        unique_types = set(rm_types)
        if unique_types == {"none"}:
            return [0.0] * len(samples)
        if len(unique_types) == 1:
            (sole_type,) = unique_types
            if sole_type in BUILTIN_RM_SPECS:
                return await load_builtin_rm(sole_type)(args, samples)

    tasks = [async_rm(args, sample, rm_type=rm_type, **kwargs) for sample in samples]
    return list(await asyncio.gather(*tasks))
