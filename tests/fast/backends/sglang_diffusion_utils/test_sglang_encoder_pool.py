"""The SFT encoder pools' deployment file must be one sglang accepts, with each pool loading only its components."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import json

import pytest

pytest.importorskip("sglang.multimodal_gen.runtime.disaggregation.deployment")
pytest.importorskip(
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.sft_encoding"
)

from miles.backends.sglang_diffusion_utils.sglang_encoder_pool import stage_deployment
from miles.rollout.encoder_hub.h3 import t2va


def test_h3_pools_compile_to_one_role_per_pool_with_its_own_components(tmp_path):
    """sglang's own plan compiler reads the file: a pool that named a stage, an output or a role the engine
    rejects would only fail when the workers start."""
    from sglang.multimodal_gen.runtime.disaggregation.deployment.plan import Deployment, ExecutionPlan

    endpoints_by_role = {"text": ["tcp://10.0.0.1:15000"], "target": ["tcp://10.0.0.1:15010", "tcp://10.0.0.2:15000"]}
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(stage_deployment(t2va.sglang_encoder_pools(), endpoints_by_role)))
    plan = ExecutionPlan.compile(Deployment.load(str(path)))

    assert {role: plan.roles[role].endpoints for role in plan.roles} == {
        role: tuple(endpoints) for role, endpoints in endpoints_by_role.items()
    }
    assert plan.roles["text"].components == {"text_encoder", "tokenizer", "processor"}
    assert plan.roles["target"].components == {"video_vae", "audio_vae"}
    # neither pool waits on the other, so a client can ask one without running both
    assert all(not plan.roles[role].dependencies for role in plan.roles)
    assert set(plan.outputs) == {"extra.minimax_h3_text_embeddings", "extra.minimax_h3_sft_target"}
