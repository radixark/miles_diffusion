"""The SFT encoder pools as an sglang stage deployment: one stage worker per GPU and one coordinator.

Each pool is a role of the deployment that runs one encoder-only stage and loads only that stage's components;
``EncodingClient`` reaches every pool through the coordinator's endpoint.
"""

from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing
import os
import tempfile
import time

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from miles.backends.sglang_diffusion_utils.sglang_diffusion_engine import kill_process_tree
from miles.ray.ray_actor import RayActor
from miles.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST

logger = logging.getLogger(__name__)

STAGE_WORKER_GPU = 0.3
PING_TIMEOUT_SECONDS = 5
# endpoint, HTTP (the coordinator's), torch.distributed master
NUM_PORTS_PER_PROCESS = 3


def stage_deployment(pools: dict[str, dict], endpoints_by_role: dict[str, list[str]]) -> dict:
    """The deployment file's content: each pool's stage contract, and the pool as the role that runs it."""
    return {
        "stages": list(pools.values()),
        "roles": {
            role: {"stages": [pools[role]["name"]], "endpoints": endpoints}
            for role, endpoints in endpoints_by_role.items()
        },
        "outputs": [output for pool in pools.values() for output in pool["outputs"]],
    }


def _launch_stage_deployment_process(server_args_kwargs: dict) -> None:
    from sglang.multimodal_gen.runtime.launch_server import dispatch_launch
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    dispatch_launch(ServerArgs.from_kwargs(**server_args_kwargs))


def _ping(endpoint: str) -> None:
    import zmq.asyncio
    from sglang.multimodal_gen.runtime.disaggregation.deployment.transport import rpc

    context = zmq.asyncio.Context()
    try:
        asyncio.run(rpc(context, endpoint, {"method": "ping"}, PING_TIMEOUT_SECONDS))
    finally:
        context.destroy(linger=0)


class SglangStageDeploymentProcess(RayActor):
    """One sglang process of the deployment on this actor's node: a stage worker on its GPU, or the coordinator."""

    def __init__(self, gpu_id: int | None = None):
        self.gpu_id = gpu_id
        self.process = None

    def reserve_endpoint(self, start_port: int) -> str:
        """The endpoint this process will serve; the ports after it are its own too (``NUM_PORTS_PER_PROCESS``)."""
        ip, port = self._get_current_node_ip_and_free_port(start_port=start_port, consecutive=NUM_PORTS_PER_PROCESS)
        return f"tcp://{ip}:{port}"

    def launch(self, deployment: dict, endpoint: str, server_args_kwargs: dict) -> None:
        """Start the process and return once it answers a ping at ``endpoint``."""
        with tempfile.NamedTemporaryFile("w", prefix="sft_encoder_pools_", suffix=".json", delete=False) as file:
            json.dump(deployment, file)
        if self.gpu_id is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
        # spawn: a forked child would inherit this actor's threads and CUDA state
        self.process = multiprocessing.get_context("spawn").Process(
            target=_launch_stage_deployment_process,
            args=(
                {
                    **server_args_kwargs,
                    "stage_deployment": file.name,
                    # every sglang process binds one; the default collides between workers of a node
                    "master_port": int(endpoint.rsplit(":", 1)[1]) + 2,
                },
            ),
        )
        self.process.start()
        start = time.monotonic()
        while True:
            try:
                _ping(endpoint)
                return
            except (TimeoutError, RuntimeError):
                if not self.process.is_alive():
                    raise RuntimeError(f"the sglang process serving {endpoint} exited while starting") from None
                logger.info("waiting for sglang at %s, %.0f s so far", endpoint, time.monotonic() - start)
                time.sleep(2)

    def shutdown(self) -> None:
        if self.process is not None:
            kill_process_tree(self.process.pid)
            self.process = None


class SglangEncoderPool:
    """Owns the deployment's processes from launch to ``shutdown``; ``endpoint`` is the coordinator's."""

    def __init__(self, args, placement_group) -> None:
        from miles.rollout.encoder_hub import get_encoder

        encoder_module = get_encoder(args.diffusion_model_family, args.diffusion_task)
        pools = encoder_module.sglang_encoder_pools()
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
        self._coordinator = actor_class.options(num_cpus=1, num_gpus=0).remote()

        worker_endpoints = ray.get(
            [
                worker.reserve_endpoint.remote(start_port=15000 + 10 * NUM_PORTS_PER_PROCESS * i)
                for i, worker in enumerate(self._workers)
            ]
        )
        self.endpoint = ray.get(self._coordinator.reserve_endpoint.remote(start_port=16000))
        endpoints_by_role: dict[str, list[str]] = {}
        for role, endpoint in zip(roles, worker_endpoints, strict=True):
            endpoints_by_role.setdefault(role, []).append(endpoint)
        deployment = stage_deployment(pools, endpoints_by_role)

        ray.get(
            [
                worker.launch.remote(
                    deployment,
                    endpoint,
                    {
                        **model_server_args,
                        "stage_role": role,
                        "stage_endpoint": endpoint,
                        "num_gpus": 1,
                        "warmup_mode": "off",
                    },
                )
                for worker, role, endpoint in zip(self._workers, roles, worker_endpoints, strict=True)
            ]
        )
        coordinator_host, coordinator_port = self.endpoint.removeprefix("tcp://").rsplit(":", 1)
        ray.get(
            self._coordinator.launch.remote(
                deployment,
                self.endpoint,
                {
                    **model_server_args,
                    "host": coordinator_host,
                    # clients on other nodes dial it; sglang's default is loopback
                    "scheduler_host": coordinator_host,
                    "scheduler_port": int(coordinator_port),
                    "port": int(coordinator_port) + 1,
                    "strict_ports": True,
                    # the warmup request asks for a generated output, which encoder pools do not have
                    "warmup_mode": "off",
                },
            )
        )
        logger.info("SFT encoder pools %s behind %s", args.sft_encoder_pool_gpus, self.endpoint)

    def shutdown(self) -> None:
        ray.get([actor.shutdown.remote() for actor in (self._coordinator, *self._workers)])
