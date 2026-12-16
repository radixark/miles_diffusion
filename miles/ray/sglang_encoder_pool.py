"""The SFT encoder pools as an sglang stage deployment: one stage worker per GPU and one coordinator.

Each pool is a role of the deployment that runs one encoder-only stage and loads only that stage's components;
``EncodingClient`` reaches every pool through the coordinator's endpoint.
"""

from __future__ import annotations

import logging

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from miles.backends.sglang_diffusion_utils.sglang_stage_deployment import (
    NUM_PORTS_PER_PROCESS,
    SglangStageDeploymentProcess,
    stage_deployment,
)
from miles.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST
from miles.rollout.encoder_hub import get_encoder

logger = logging.getLogger(__name__)

STAGE_WORKER_GPU = 0.3
# beside the stage worker on the first encoder GPU; it loads no weights
COORDINATOR_GPU = 0.1
# Mooncake binds its own ports at random in 15000-17000
FIRST_PORT = 17001


def _host(endpoint: str) -> str:
    return endpoint.removeprefix("tcp://").rsplit(":", 1)[0]


def _port(endpoint: str) -> int:
    return int(endpoint.rsplit(":", 1)[1])


class SglangEncoderPool:
    """Owns the deployment's processes from launch to ``shutdown``; ``endpoint`` is the coordinator's."""

    def __init__(self, args, placement_group) -> None:
        # this runs in the rollout manager, which sees no GPU: nothing here may import a family's sglang pipeline
        encoder_module = get_encoder(args.diffusion_model_family, args.diffusion_task)
        model_server_args = encoder_module.sglang_encoder_server_args(args)
        pg, bundle_indices, gpu_ids = placement_group

        actor_class = ray.remote(SglangStageDeploymentProcess)
        # each actor pins its sglang process to its bundle's GPU itself
        env_vars = {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST}

        def actor_on_bundle(i: int, gpu_fraction: float):
            return actor_class.options(
                num_cpus=gpu_fraction,
                num_gpus=gpu_fraction,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg, placement_group_bundle_index=bundle_indices[i]
                ),
                runtime_env={"env_vars": env_vars},
            ).remote(gpu_id=int(gpu_ids[i]))

        roles = [role for role, num_gpus in args.sft_encoder_pool_gpus.items() for _ in range(num_gpus)]
        self._workers = [actor_on_bundle(i, STAGE_WORKER_GPU) for i in range(len(roles))]
        # sglang starts only where it sees a GPU, and whatever the coordinator puts on one belongs on an encoder GPU,
        # not on a trainer's: it sits with the first stage worker
        self._coordinator = actor_on_bundle(0, COORDINATOR_GPU)

        try:
            self.endpoint = self._launch(args.sft_encoder_pool_stages, roles, model_server_args)
        except BaseException:
            # a worker still loading its encoders would hold its GPU, and keep whoever waits on this constructor
            # waiting, long after the first failure
            for actor in (self._coordinator, *self._workers):
                ray.kill(actor)
            raise
        logger.info("SFT encoder pools %s behind %s", args.sft_encoder_pool_gpus, self.endpoint)

    def _launch(self, pool_stages: dict[str, dict], roles: list[str], model_server_args: dict) -> str:
        """Start every stage worker, then the coordinator; returns the coordinator's endpoint."""
        coordinator_endpoint = ray.get(self._coordinator.reserve_endpoint.remote(start_port=FIRST_PORT))
        worker_endpoints = ray.get(
            [
                worker.reserve_endpoint.remote(start_port=FIRST_PORT + 10 * NUM_PORTS_PER_PROCESS * (i + 1))
                for i, worker in enumerate(self._workers)
            ]
        )
        endpoints_by_role: dict[str, list[str]] = {}
        for role, endpoint in zip(roles, worker_endpoints, strict=True):
            endpoints_by_role.setdefault(role, []).append(endpoint)
        deployment = stage_deployment(pool_stages, endpoints_by_role)

        ray.get(
            [
                worker.launch.remote(
                    deployment,
                    endpoint,
                    {
                        **model_server_args,
                        "stage_role": role,
                        "stage_endpoint": endpoint,
                        # one of this process's own ports, not one two workers of a node can both be given
                        "scheduler_port": _port(endpoint) + 1,
                        # where EncodingClient pulls this worker's tensors from; sglang's default is loopback
                        "disagg_p2p_hostname": _host(endpoint),
                        "num_gpus": 1,
                        "warmup_mode": "off",
                    },
                )
                for worker, role, endpoint in zip(self._workers, roles, worker_endpoints, strict=True)
            ]
        )
        ray.get(
            self._coordinator.launch.remote(
                deployment,
                coordinator_endpoint,
                {
                    **model_server_args,
                    "host": _host(coordinator_endpoint),
                    # clients on other nodes dial it; sglang's default is loopback
                    "scheduler_host": _host(coordinator_endpoint),
                    "scheduler_port": _port(coordinator_endpoint),
                    "port": _port(coordinator_endpoint) + 1,
                    "strict_ports": True,
                    # the warmup request asks for a generated output, which encoder pools do not have
                    "warmup_mode": "off",
                },
            )
        )
        return coordinator_endpoint

    def shutdown(self) -> None:
        stopping = [actor.shutdown.remote() for actor in (self._coordinator, *self._workers)]
        for stopped in stopping:
            try:
                ray.get(stopped)
            except ray.exceptions.RayActorError:
                # an actor that died took its sglang process with it; the others still have theirs to stop
                pass
