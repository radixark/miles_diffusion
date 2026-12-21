"""``--custom-rm-path`` example: a weighted sum of local and API rewards, weighted by ``--custom-rm-args``.

    --custom-rm-path miles.rollout.rm_hub.weighted_mixture_rm.weighted_mixture_rm \\
    --custom-rm-args "hps=0.7,pickscore=0.3" --reward-key weighted

For an OpenAI-compatible component, add ``--openai-api-rm-config rewards.yaml`` and use
weights such as ``openai_api=0.7,hps=0.3``. A configurable actor uses ``--custom-api-rm-config``
and weights such as ``custom_api=0.7,hps=0.3``. Both flags also accept inline ``base64:<payload>``
YAML documents and can be used together to configure the two API components independently.

Each sample's reward is a dict holding every component plus ``"weighted"``, so each reward
gets its own ``rollout/reward/<name>_mean`` panel while ``--reward-key`` picks what GRPO trains
on. Each named reward scores the whole batch once. Local rewards keep their own placement flags
(``--<rm>-reward-colocate``, ``--<rm>-num-gpus-per-worker``). Weights apply to raw scores,
whose scales differ: HPSv2.1 ~0.3, HPSv3 mu unbounded (roughly -10..16), PickScore/26 ~0.85, OCR in [0, 1],
GenEval at most 1 and below 0 for many extra objects, CLAP cosine in [-1, 1], AudioBox Aesthetics on the human
1-10 scale, default OpenAI API rubric in [0, 4].
API rewards use their YAML settings and do not consume local GPU reward slots.
"""

import asyncio
from collections.abc import Sequence

from miles.utils.types import Sample

from .api import custom_api_rm
from .audiobox import audiobox_rm
from .clap import clap_rm
from .dover import dover_rm
from .geneval import geneval_rm
from .hps import hps_rm
from .hpsv3 import hpsv3_rm
from .ocr import ocr_rm
from .openai_api import openai_api_rm
from .pickscore import pickscore_rm

_REWARDS = {
    "hps": hps_rm,
    "hpsv3": hpsv3_rm,
    "geneval": geneval_rm,
    "pickscore": pickscore_rm,
    "ocr": ocr_rm,
    "clap": clap_rm,
    "dover": dover_rm,
    "audiobox": audiobox_rm,
    "custom_api": custom_api_rm,
    "openai_api": openai_api_rm,
}


def parse_weights(custom_rm_args: str) -> list[tuple[str, float]]:
    weights = []
    # launch scripts hand the arg string to `sh`, where ";" would end the command; "," is inert
    for term in custom_rm_args.split(","):
        name, _, weight = term.strip().partition("=")
        if name not in _REWARDS:
            raise ValueError(
                f"--custom-rm-args: unknown reward {name!r} in {custom_rm_args!r}; choose from {tuple(_REWARDS)}"
            )
        weights.append((name, float(weight)))
    return weights


async def weighted_mixture_rm(args, samples: Sequence[Sample], **kwargs) -> list[dict[str, float]]:
    weights = parse_weights(args.custom_rm_args)
    if args.reward_key not in {name for name, _ in weights} | {"weighted"}:
        raise ValueError(
            f"weighted_mixture_rm returns a dict per sample; pass --reward-key weighted (or one of "
            f"{[name for name, _ in weights]}), got {args.reward_key!r}"
        )
    per_reward = await asyncio.gather(*(_REWARDS[name](args, samples) for name, _ in weights))
    rewards = []
    for i in range(len(samples)):
        components = {name: scores[i] for (name, _), scores in zip(weights, per_reward, strict=True)}
        components["weighted"] = sum(weight * components[name] for name, weight in weights)
        rewards.append(components)
    return rewards
