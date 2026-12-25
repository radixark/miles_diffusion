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

from miles.plugins.registry import REWARD_REGISTRY
from miles.utils.types import Sample


def _make_plugin_scorer(plugin):
    async def _score(args, samples):
        return await plugin.score_batch(args, samples)

    return _score


# Populated from REWARD_REGISTRY; kept as a module-level dict so tests monkeypatching
# ``weighted_mixture_rm._REWARDS`` continue to work while new plugins auto-register.
_INITIAL_REWARDS: dict = {
    p.rm_type: _make_plugin_scorer(p) for p in REWARD_REGISTRY.all() if p.rm_type != "none"
}
_REWARDS: dict = dict(_INITIAL_REWARDS)
_DEFAULT_REWARDS_DICT = _REWARDS


def _effective_rewards() -> dict:
    # Honor full dict replacement (e.g. monkeypatch.setattr) exclusively; otherwise
    # layer only explicit in-place edits on top of a fresh REWARD_REGISTRY snapshot.
    if _REWARDS is not _DEFAULT_REWARDS_DICT:
        return dict(_REWARDS)
    merged = {p.rm_type: _make_plugin_scorer(p) for p in REWARD_REGISTRY.all() if p.rm_type != "none"}
    for name in _INITIAL_REWARDS:
        if name not in _REWARDS:
            merged.pop(name, None)
    for name, fn in _REWARDS.items():
        if name not in _INITIAL_REWARDS or _INITIAL_REWARDS[name] is not fn:
            merged[name] = fn
    return merged


def parse_weights(custom_rm_args: str) -> list[tuple[str, float]]:
    rewards = _effective_rewards()
    weights = []
    # launch scripts hand the arg string to `sh`, where ";" would end the command; "," is inert
    for term in custom_rm_args.split(","):
        name, _, weight = term.strip().partition("=")
        if name not in rewards:
            raise ValueError(
                f"--custom-rm-args: unknown reward {name!r} in {custom_rm_args!r}; choose from {tuple(sorted(rewards))}"
            )
        weights.append((name, float(weight)))
    return weights


async def weighted_mixture_rm(args, samples: Sequence[Sample], **kwargs) -> list[dict[str, float]]:
    rewards_map = _effective_rewards()
    weights = parse_weights(args.custom_rm_args)
    if args.reward_key not in {name for name, _ in weights} | {"weighted"}:
        raise ValueError(
            f"weighted_mixture_rm returns a dict per sample; pass --reward-key weighted (or one of "
            f"{[name for name, _ in weights]}), got {args.reward_key!r}"
        )
    per_reward = await asyncio.gather(*(rewards_map[name](args, samples) for name, _ in weights))
    rewards = []
    for i in range(len(samples)):
        components = {name: scores[i] for (name, _), scores in zip(weights, per_reward, strict=True)}
        components["weighted"] = sum(weight * components[name] for name, weight in weights)
        rewards.append(components)
    return rewards
