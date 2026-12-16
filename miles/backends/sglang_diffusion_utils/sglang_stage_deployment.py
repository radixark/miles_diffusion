"""One sglang process of a stage deployment, as a Ray actor, and the deployment file its processes share."""

from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing
import os
import tempfile
import time

import psutil

from miles.backends.sglang_diffusion_utils.sglang_diffusion_engine import kill_process_tree
from miles.ray.ray_actor import RayActor

logger = logging.getLogger(__name__)

PING_TIMEOUT_SECONDS = 5
# endpoint; the coordinator's HTTP port or a stage worker's scheduler port; torch.distributed master
NUM_PORTS_PER_PROCESS = 3


def stage_deployment(pool_stages: dict[str, dict], endpoints_by_role: dict[str, list[str]]) -> dict:
    """The deployment file's content: each role runs its pool's stage and exports that stage's outputs.

    ``pool_stages`` is ``args.sft_encoder_pool_stages``; the file names stages and leaves their contracts to sglang.
    """
    return {
        "roles": {
            role: {"stages": [pool_stages[role]["stage"]], "endpoints": endpoints}
            for role, endpoints in endpoints_by_role.items()
        },
        "outputs": [output for role in endpoints_by_role for output in pool_stages[role]["outputs"]],
    }


def _launch_stage_deployment_process(server_args_kwargs: dict) -> None:
    from sglang.multimodal_gen.runtime.launch_server import dispatch_launch
    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    from sglang.multimodal_gen.runtime.utils.process import kill_itself_when_parent_died

    # sglang's GPU workers die with this process; this ties it in turn to the actor, so the encoders leave the GPU
    # even when the actor is killed without reaching shutdown
    kill_itself_when_parent_died()
    dispatch_launch(ServerArgs.from_kwargs(**server_args_kwargs))


def _ping(endpoint: str) -> None:
    import zmq.asyncio
    from sglang.multimodal_gen.runtime.disaggregation.deployment.transport import rpc

    context = zmq.asyncio.Context()
    try:
        asyncio.run(rpc(context, endpoint, {"method": "ping"}, PING_TIMEOUT_SECONDS))
    finally:
        context.destroy(linger=0)


def _tree_listens_on(pid: int, port: int) -> bool:
    """Whether the process ``pid`` or one of its descendants holds the listening socket on ``port``."""
    root = psutil.Process(pid)
    for process in (root, *root.children(recursive=True)):
        try:
            connections = process.net_connections(kind="tcp")
        except psutil.NoSuchProcess:
            continue
        if any(conn.status == psutil.CONN_LISTEN and conn.laddr.port == port for conn in connections):
            return True
    return False


class SglangStageDeploymentProcess(RayActor):
    """One sglang process of the deployment on this actor's node: a stage worker on its GPU, or the coordinator."""

    def __init__(self, gpu_id: int | None = None):
        self.gpu_id = gpu_id
        self.process = None
        self.deployment_path = None

    def reserve_endpoint(self, start_port: int) -> str:
        """The endpoint this process will serve; the ports after it are its own too (``NUM_PORTS_PER_PROCESS``)."""
        ip, port = self._get_current_node_ip_and_free_port(start_port=start_port, consecutive=NUM_PORTS_PER_PROCESS)
        return f"tcp://{ip}:{port}"

    def launch(self, deployment: dict, endpoint: str, server_args_kwargs: dict) -> None:
        """Start the process and return once it, and not some other process, answers a ping at ``endpoint``."""
        with tempfile.NamedTemporaryFile("w", prefix="sft_encoder_pools_", suffix=".json", delete=False) as file:
            json.dump(deployment, file)
        self.deployment_path = file.name
        if self.gpu_id is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
        # spawn: a forked child would inherit this actor's threads and CUDA state
        self.process = multiprocessing.get_context("spawn").Process(
            target=_launch_stage_deployment_process,
            args=(
                {
                    **server_args_kwargs,
                    "stage_deployment": self.deployment_path,
                    # every sglang process binds one; the default collides between workers of a node
                    "master_port": int(endpoint.rsplit(":", 1)[1]) + 2,
                },
            ),
        )
        self.process.start()
        try:
            self._wait_until_serving(endpoint)
        except BaseException:
            self.shutdown()
            raise

    def _wait_until_serving(self, endpoint: str) -> None:
        port = int(endpoint.rsplit(":", 1)[1])
        start = time.monotonic()
        while True:
            try:
                _ping(endpoint)
            except (TimeoutError, RuntimeError):
                if not self.process.is_alive():
                    raise RuntimeError(f"the sglang process serving {endpoint} exited while starting") from None
                logger.info("waiting for sglang at %s, %.0f s so far", endpoint, time.monotonic() - start)
                time.sleep(2)
                continue
            # the port was free when reserved and is bound only once the encoders have loaded; whoever took it
            # in between would answer here and receive this job's clips
            if not _tree_listens_on(self.process.pid, port):
                raise RuntimeError(
                    f"{endpoint} is answered by a process this actor did not start: its port was taken after "
                    "it was reserved"
                )
            return

    def shutdown(self) -> None:
        if self.process is not None:
            kill_process_tree(self.process.pid)
            self.process = None
            os.unlink(self.deployment_path)
