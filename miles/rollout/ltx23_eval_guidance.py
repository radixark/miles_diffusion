"""Restore LTX-2.3's official guidance scale for eval renders only.

`ltx_av` trains unguided (``--diffusion-guidance-scale 1.0``), but sgl-diffusion's LTX-2.3
sampling params take the stage-1 guider path whenever ``rollout=False`` (an eval request), which
needs the negative prompt embeddings that only a guiding scale produces. Without this hook an eval
request hits ``batch.negative_prompt_embeds[0]`` with an empty list and the engine returns 500.

Wire it with ``--custom-generate-function-path
miles.rollout.ltx23_eval_guidance.generate_microgroup_with_eval_guidance``. Training rollouts keep
``rollout=True`` and their unguided scale.

This is a workaround, not the fix: sglang should not take the guided stage-1 path for eval requests
at guidance 1.0. Remove this hook and the recipe's ``--custom-generate-function-path`` once sglang
no longer needs negative prompt embeds for ``rollout=False``.
"""

from __future__ import annotations

from miles.rollout.sglang_diffusion_rollout import generate_microgroup

# LTX23SamplingParams.guidance_scale, the official one-stage default.
_EVAL_GUIDANCE_SCALE = 3.0


async def generate_microgroup_with_eval_guidance(args, microgroup, sampling_params, evaluation=False):
    if evaluation:
        sampling_params = {**sampling_params, "guidance_scale": _EVAL_GUIDANCE_SCALE}
    return await generate_microgroup(args, microgroup, sampling_params, evaluation=evaluation)
