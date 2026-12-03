"""A family's per-sample request fields reach each rollout request.

    TrainPipelineConfig.rollout_sample_params(args, sample) -> {field: value}      (default: none)
    generate_microgroup: extra_sampling_params = {**the static fields, **the sample's}, in a new dict

The static request fields are built once and shared by every concurrent request, so a merge in place would hand
one sample's fields to the next request.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from types import SimpleNamespace

import pytest

from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.utils.types import Sample


class _PromptLength:
    @classmethod
    def rollout_sample_params(cls, args, sample):
        return {"prompt_length": len(sample.prompt)}


async def _payloads(monkeypatch, config_cls, prompts, *, evaluation):
    from miles.rollout import sglang_diffusion_rollout as rollout_module

    sent = []

    async def post(url, payload, raw):
        sent.append(payload)
        return b""

    parser = SimpleNamespace(apply_raw=SimpleNamespace(remote=lambda pending, raw: pending))
    state = SimpleNamespace(
        step_strategy_fn=None,
        train_pipeline_config_cls=config_cls,
        next_parser_idx=lambda: 0,
        parser_inflight=[0],
        response_parsers=[parser],
    )
    monkeypatch.setattr(rollout_module, "GenerateState", lambda args: state)
    monkeypatch.setattr(rollout_module, "post", post)
    monkeypatch.setattr(rollout_module.ray, "get", lambda value: value)
    args = SimpleNamespace(
        sglang_router_ip="router",
        sglang_router_port=0,
        rollout_fetch_in_parser=False,
        rollout_extra_stream_sde_args={},
    )
    static = {"seed": 0, "num_inference_steps": 4, "extra_sampling_params": {"quality": "exact"}}
    for prompt in prompts:
        await rollout_module.generate_microgroup(
            args, [Sample(index=0, prompt=prompt)], static.copy(), evaluation=evaluation
        )
    return sent, static


@pytest.mark.asyncio
@pytest.mark.parametrize("evaluation", [False, True], ids=["training", "eval"])
async def test_each_request_carries_its_own_samples_fields(monkeypatch, evaluation):
    sent, static = await _payloads(monkeypatch, _PromptLength, ["a", "abc"], evaluation=evaluation)
    assert [payload["extra_sampling_params"] for payload in sent] == [
        {"quality": "exact", "prompt_length": 1},
        {"quality": "exact", "prompt_length": 3},
    ]
    assert static["extra_sampling_params"] == {"quality": "exact"}


@pytest.mark.asyncio
async def test_a_family_without_per_sample_fields_sends_the_static_ones(monkeypatch):
    sent, static = await _payloads(monkeypatch, TrainPipelineConfig, ["a"], evaluation=False)
    assert sent[0]["extra_sampling_params"] is static["extra_sampling_params"]
