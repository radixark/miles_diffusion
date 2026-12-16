"""The SFT encoder pools' deployment file must be one sglang accepts for the H3 pipeline's own stage contracts."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])

import json
import os
import subprocess
import sys
from argparse import Namespace

import pytest

from miles.backends.sglang_diffusion_utils.sglang_stage_deployment import stage_deployment
from miles.rollout.encoder_hub.h3 import t2va
from miles.utils.arguments import resolve_sft_encoder_pool_stages


def test_h3_pools_compile_against_the_pipelines_contracts_as_independent_roles(tmp_path):
    """The file names stages and outputs; sglang resolves them against the pipeline's contracts, as a worker does at
    startup. A pool naming a stage the pipeline does not offer, or exporting an output no placed stage writes, fails
    here instead of when the workers start."""
    from sglang.multimodal_gen.runtime.disaggregation.deployment.plan import Deployment, ExecutionPlan

    endpoints_by_role = {"text": ["tcp://10.0.0.1:17031"], "target": ["tcp://10.0.0.1:17061", "tcp://10.0.0.2:17031"]}
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(stage_deployment(resolve_sft_encoder_pool_stages(t2va), endpoints_by_role)))
    plan = ExecutionPlan.compile(Deployment.load(str(path)), t2va.sglang_stage_specs())

    assert {role: plan.roles[role].endpoints for role in plan.roles} == {
        role: tuple(endpoints) for role, endpoints in endpoints_by_role.items()
    }
    # neither pool waits on the other, so a client can ask one without running both
    assert all(not plan.roles[role].dependencies for role in plan.roles)
    assert set(plan.outputs.values()) == {"text", "target"}


_PLAN_POOLS_WITHOUT_A_GPU = """
import os
from argparse import Namespace

import ray

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


class Call:
    def __init__(self, value):
        self.remote = lambda *args, **kwargs: value


class Actor:
    def __init__(self, port, bundle_index, gpu_id):
        self.reserve_endpoint = Call(f"tcp://10.0.0.1:{port}")
        self.launch = Call(None)
        self.seat = (bundle_index, gpu_id)


class ActorClass:
    ports = iter(range(17001, 18000, 30))

    def options(self, scheduling_strategy, **options):
        self.bundle_index = scheduling_strategy.placement_group_bundle_index
        return self

    def remote(self, gpu_id):
        return Actor(next(self.ports), self.bundle_index, gpu_id)


ray.remote = lambda cls: ActorClass()
ray.get = lambda values: values

from miles.ray.sglang_encoder_pool import SglangEncoderPool

args = Namespace(
    diffusion_model_family="h3",
    diffusion_task="t2va",
    sft_encoder_checkpoint="MiniMaxAI/MiniMax-H3",
    sft_encoder_pool_gpus={"text": 1, "target": 2},
    sft_encoder_pool_stages={
        "text": {"stage": "text_stage", "outputs": ["extra.text"]},
        "target": {"stage": "target_stage", "outputs": ["extra.target"]},
    },
)
pool = SglangEncoderPool(args, ("placement-group", [4, 5, 6], [1, 2, 3]))
print(pool.endpoint, pool._coordinator.seat, [worker.seat for worker in pool._workers])
"""


def test_the_pools_are_planned_where_no_gpu_is_visible():
    """The rollout manager builds the pools and Ray hides every GPU from it; sglang's pipeline modules fail to import
    there, so the constructor has to work from ``args.sft_encoder_pool_stages`` alone."""
    result = subprocess.run(
        [sys.executable, "-c", _PLAN_POOLS_WITHOUT_A_GPU],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    # one text and two target workers took the first three fake actors, each on its own bundle and that bundle's
    # GPU; the coordinator is the fourth and shares the first worker's
    assert result.stdout.strip().splitlines()[-1] == "tcp://10.0.0.1:17091 (4, 1) [(4, 1), (5, 2), (6, 3)]"


class _Actor:
    """An actor handle whose methods run at once; ``launch`` raises for the one told to fail."""

    def __init__(self, fails: bool):
        self.reserve_endpoint = Namespace(remote=lambda start_port: f"tcp://10.0.0.1:{start_port}")
        self.launch = Namespace(remote=self._launch)
        self._fails = fails

    def _launch(self, deployment, endpoint, server_args_kwargs):
        if self._fails:
            raise RuntimeError("the sglang process exited while starting")


def test_a_failed_launch_stops_every_process_of_the_deployment(monkeypatch):
    """One worker failing must end the others now: left alone they keep loading encoders onto their GPUs, and the
    rollout manager, waiting on them, reports nothing until they are done."""
    from miles.ray import sglang_encoder_pool

    actors, killed = [], []

    def create_actor(gpu_id):
        actors.append(_Actor(fails=len(actors) == 1))
        return actors[-1]

    actor_class = Namespace(options=lambda **options: Namespace(remote=create_actor))
    monkeypatch.setattr(
        sglang_encoder_pool,
        "ray",
        Namespace(remote=lambda cls: actor_class, get=lambda values: values, kill=killed.append),
    )
    args = Namespace(
        diffusion_model_family="h3",
        diffusion_task="t2va",
        sft_encoder_checkpoint="MiniMaxAI/MiniMax-H3",
        sft_encoder_pool_gpus={"text": 1, "target": 2},
        sft_encoder_pool_stages={
            "text": {"stage": "text_stage", "outputs": ["extra.text"]},
            "target": {"stage": "target_stage", "outputs": ["extra.target"]},
        },
    )
    with pytest.raises(RuntimeError, match="exited while starting"):
        sglang_encoder_pool.SglangEncoderPool(args, ("placement-group", [0, 1, 2], [0, 1, 2]))
    assert len(actors) == 4 and sorted(map(id, killed)) == sorted(map(id, actors))


def test_shutdown_stops_the_other_processes_when_one_actor_is_already_dead(monkeypatch):
    import ray

    from miles.ray import sglang_encoder_pool

    stopped = []

    def actor(name):
        return Namespace(shutdown=Namespace(remote=lambda: name))

    def get(name):
        if name == "dead":
            raise ray.exceptions.RayActorError()
        stopped.append(name)

    monkeypatch.setattr(sglang_encoder_pool, "ray", Namespace(get=get, exceptions=ray.exceptions))
    pool = object.__new__(sglang_encoder_pool.SglangEncoderPool)
    pool._coordinator, pool._workers = actor("coordinator"), [actor("dead"), actor("target")]

    pool.shutdown()
    assert stopped == ["coordinator", "target"]
