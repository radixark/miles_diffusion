import asyncio

from miles.utils.misc import load_function
from miles.utils.types import Sample


def _resolve_rm_type(args, sample: Sample) -> str:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    return (metadata.get("rm_type") or args.rm_type or "").strip()


async def async_rm(args, sample: Sample, **kwargs):
    rm_type = _resolve_rm_type(args, sample)

    if rm_type == "none":
        return 0.0
    elif rm_type == "ocr":
        from .ocr import ocr_rm

        return (await ocr_rm(args, [sample]))[0]
    elif rm_type == "pickscore":
        from .pickscore import pickscore_rm

        return (await pickscore_rm(args, [sample]))[0]
    elif rm_type == "hps":
        from .hps import hps_rm

        return (await hps_rm(args, [sample]))[0]
    elif rm_type == "hpsv3":
        from .hpsv3 import hpsv3_rm

        return (await hpsv3_rm(args, [sample]))[0]
    elif rm_type == "geneval":
        from .geneval import geneval_rm

        return (await geneval_rm(args, [sample]))[0]
    elif rm_type == "clap":
        from .clap import clap_rm

        return (await clap_rm(args, [sample]))[0]
    elif rm_type == "custom_api":
        from .api import custom_api_rm

        return (await custom_api_rm(args, [sample]))[0]
    elif rm_type == "openai_api":
        from .openai_api import openai_api_rm

        return (await openai_api_rm(args, [sample]))[0]
    elif rm_type == "dover":
        from .dover import dover_rm

        return (await dover_rm(args, [sample]))[0]
    elif rm_type == "audiobox":
        from .audiobox import audiobox_rm

        return (await audiobox_rm(args, [sample]))[0]
    else:
        raise NotImplementedError(f"Rule-based RM for {rm_type!r} is not implemented.")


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
    **kwargs,
) -> list[int | float]:
    if args.custom_rm_path is not None:
        rm_function = load_function(args.custom_rm_path)
        return await rm_function(args, samples, **kwargs)

    if samples:
        rm_types = [_resolve_rm_type(args, sample) for sample in samples]
        if all(rm_type == "none" for rm_type in rm_types):
            return [0.0] * len(samples)
        if all(rm_type == "pickscore" for rm_type in rm_types):
            from .pickscore import pickscore_rm

            return await pickscore_rm(args, samples)
        if all(rm_type == "hps" for rm_type in rm_types):
            from .hps import hps_rm

            return await hps_rm(args, samples)
        if all(rm_type == "hpsv3" for rm_type in rm_types):
            from .hpsv3 import hpsv3_rm

            return await hpsv3_rm(args, samples)
        if all(rm_type == "geneval" for rm_type in rm_types):
            from .geneval import geneval_rm

            return await geneval_rm(args, samples)
        if all(rm_type == "clap" for rm_type in rm_types):
            from .clap import clap_rm

            return await clap_rm(args, samples)
        if all(rm_type == "dover" for rm_type in rm_types):
            from .dover import dover_rm

            return await dover_rm(args, samples)
        if all(rm_type == "audiobox" for rm_type in rm_types):
            from .audiobox import audiobox_rm

            return await audiobox_rm(args, samples)
        if all(rm_type == "ocr" for rm_type in rm_types):
            from .ocr import ocr_rm

            return await ocr_rm(args, samples)
        if all(rm_type == "custom_api" for rm_type in rm_types):
            from .api import custom_api_rm

            return await custom_api_rm(args, samples)
        if all(rm_type == "openai_api" for rm_type in rm_types):
            from .openai_api import openai_api_rm

            return await openai_api_rm(args, samples)

    tasks = [async_rm(args, sample, **kwargs) for sample in samples]
    rewards = await asyncio.gather(*tasks)
    return rewards
