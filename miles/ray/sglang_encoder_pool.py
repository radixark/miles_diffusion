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
        env_vars = {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST}
        roles = [role for role, num_gpus in args.sft_encoder_pool_gpus.items() for _ in range(num_gpus)]
        self._workers = [
            actor_class.options(
                num_cpus=STAGE_WORKER_GPU,
                num_gpus=STAGE_WORKER_GPU,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg, placement_group_bundle_index=bundle_indices[i]
                ),
                runtime_env={"env_vars": env_vars},
            ).remote(gpu_id=int(gpu_ids[i]))
            for i in range(len(roles))
        ]
        # sglang refuses to start where Ray has hidden every GPU, which it does to an actor that asks for none
        self._coordinator = actor_class.options(num_cpus=1, num_gpus=0, runtime_env={"env_vars": env_vars}).remote()

        self.endpoint = ray.get(self._coordinator.reserve_endpoint.remote(start_port=FIRST_PORT))
        worker_endpoints = ray.get(
            [
                worker.reserve_endpoint.remote(start_port=FIRST_PORT + 10 * NUM_PORTS_PER_PROCESS * (i + 1))
                for i, worker in enumerate(self._workers)
            ]
        )
        endpoints_by_role: dict[str, list[str]] = {}
        for role, endpoint in zip(roles, worker_endpoints, strict=True):
            endpoints_by_role.setdefault(role, []).append(endpoint)
        deployment = stage_deployment(args.sft_encoder_pool_stages, endpoints_by_role)

        ray.get(
            [
                worker.launch.remote(
                    deployment,
                    endpoint,
                    {
                        **model_server_args,
                        "stage_role": role,
                        "stage_endpoint": endpoint,
                        # sglang's default is a random port near 5555, which two workers of a node can both draw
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
                self.endpoint,
                {
                    **model_server_args,
                    "host": _host(self.endpoint),
                    # clients on other nodes dial it; sglang's default is loopback
                    "scheduler_host": _host(self.endpoint),
                    "scheduler_port": _port(self.endpoint),
                    "port": _port(self.endpoint) + 1,
                    "strict_ports": True,
                    # the warmup request asks for a generated output, which encoder pools do not have
                    "warmup_mode": "off",
                },
            )
        )
        logger.info("SFT encoder pools %s behind %s", args.sft_encoder_pool_gpus, self.endpoint)

    def shutdown(self) -> None:
        ray.get([actor.shutdown.remote() for actor in (self._coordinator, *self._workers)])
