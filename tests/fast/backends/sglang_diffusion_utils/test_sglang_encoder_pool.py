"""The SFT encoder pools' deployment file must be one sglang accepts for the H3 pipeline's own stage contracts."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import json

import pytest

# sglang-miles without stage deployments or the H3 SFT stages cannot serve the pools at all
pytest.importorskip("sglang.multimodal_gen.runtime.disaggregation.deployment")
pytest.importorskip(
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.sft_encoding"
)

from miles.backends.sglang_diffusion_utils.sglang_stage_deployment import stage_deployment
from miles.rollout.encoder_hub.h3 import t2va


def test_h3_pools_compile_against_the_pipelines_contracts_as_independent_roles(tmp_path):
    """The file names stages and outputs; sglang resolves them against the pipeline's contracts, as a worker does at
    startup. A pool naming a stage the pipeline does not offer, or exporting an output no placed stage writes, fails
    here instead of when the workers start."""
    from sglang.multimodal_gen.runtime.disaggregation.deployment.plan import Deployment, ExecutionPlan

    endpoints_by_role = {"text": ["tcp://10.0.0.1:17031"], "target": ["tcp://10.0.0.1:17061", "tcp://10.0.0.2:17031"]}
    stage_specs = t2va.sglang_stage_specs()
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(stage_deployment(t2va.sglang_encoder_pools(), stage_specs, endpoints_by_role)))
    plan = ExecutionPlan.compile(Deployment.load(str(path)), stage_specs)

    assert {role: plan.roles[role].endpoints for role in plan.roles} == {
        role: tuple(endpoints) for role, endpoints in endpoints_by_role.items()
    }
    # neither pool waits on the other, so a client can ask one without running both
    assert all(not plan.roles[role].dependencies for role in plan.roles)
    assert set(plan.outputs.values()) == {"text", "target"}
