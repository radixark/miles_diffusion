"""The LTX-2.3 eval guidance hook only overrides the guidance scale for eval requests."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import inspect
from argparse import Namespace
from unittest.mock import AsyncMock

import miles.rollout.ltx23_eval_guidance as guidance_module


def _mock_generate(monkeypatch):
    generate = AsyncMock(return_value=["sample"])
    monkeypatch.setattr(guidance_module, "generate_microgroup", generate)
    return generate


async def test_eval_requests_get_the_official_guidance_scale(monkeypatch):
    generate = _mock_generate(monkeypatch)
    args, microgroup, params = Namespace(), ["sample"], {"seed": 1, "guidance_scale": 1.0}

    result = await guidance_module.generate_microgroup_with_eval_guidance(args, microgroup, params, evaluation=True)

    assert result == ["sample"]
    got_args, got_microgroup, got_params = generate.await_args.args
    assert got_args is args and got_microgroup is microgroup
    assert got_params == {"seed": 1, "guidance_scale": guidance_module._EVAL_GUIDANCE_SCALE}
    assert params == {"seed": 1, "guidance_scale": 1.0}  # the caller's dict is not mutated
    assert generate.await_args.kwargs == {"evaluation": True}


async def test_training_rollouts_keep_their_unguided_params(monkeypatch):
    generate = _mock_generate(monkeypatch)
    params = {"seed": 1, "guidance_scale": 1.0}

    await guidance_module.generate_microgroup_with_eval_guidance(Namespace(), ["sample"], params)

    got_args, got_microgroup, got_params = generate.await_args.args
    assert got_params is params
    assert generate.await_args.kwargs == {"evaluation": False}


def test_hook_accepts_the_evaluation_kwarg_the_rollout_passes():
    # sglang_diffusion_rollout.generate_rollout inspects the hook's signature before passing evaluation
    assert "evaluation" in inspect.signature(guidance_module.generate_microgroup_with_eval_guidance).parameters
