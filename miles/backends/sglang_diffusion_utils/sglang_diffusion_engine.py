from __future__ import annotations

import dataclasses
import ipaddress
import logging
import multiprocessing
import os
import secrets
import time
from typing import TYPE_CHECKING

import requests

# sglang-miles moved it to utils.process; builds from before that split, the current image's among them, only have
# utils.common.
try:
    from sglang.srt.utils.process import kill_process_tree
except ImportError:
    from sglang.srt.utils.common import kill_process_tree

from miles.ray.ray_actor import RayActor
from miles.utils.arguments import rollout_merges_lora
from miles.utils.http_utils import get_host_info
from miles.utils.output_store import sglang_output_store_server_args

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

logger = logging.getLogger(__name__)


def _require_engine_rejects_unnamed_request_keys() -> None:
    """Raise when the installed sglang would drop a ``/rollout/generate`` field it does not name."""
    import sglang
    from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import RolloutRequest

    if RolloutRequest.model_config.get("extra") != "forbid":
        raise RuntimeError(
            f"The sglang at {sglang.__file__} (version {sglang.__version__}) drops the /rollout/generate fields it "
            "does not name, so a value this trainer sends by name would run on the engine's default. Update "
            "sglang to an sglang-miles that includes sgl-project/sglang#54522: rebuild the image or reinstall it."
        )


def _to_local_gpu_id(physical_gpu_id: int) -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not cvd:
        return physical_gpu_id
    visible = [int(x) for x in cvd.split(",") if x.strip() != ""]
    if physical_gpu_id in visible:
        return visible.index(physical_gpu_id)
    if 0 <= physical_gpu_id < len(visible):
        return physical_gpu_id
    raise RuntimeError(
        f"GPU id {physical_gpu_id} is not valid under CUDA_VISIBLE_DEVICES={cvd}. "
        f"Expected one of {visible} (physical) or 0..{len(visible)-1} (local)."
    )


def _bootstrap_scheduler_process_with_rollout_patches(spec):
    # Re-apply patches here: the spawned scheduler grandchild re-imports modules fresh, losing the parent's patches.
    # Patch after platform init, as bootstrap orders it; its own init call is then a no-op.
    from sglang.multimodal_gen.runtime.managers.worker_bootstrap import bootstrap_scheduler_process
    from sglang.multimodal_gen.runtime.platforms import initialize_current_platform

    from miles.backends.sglang_diffusion_utils.monkey_patches import apply_env_selected_rollout_patches

    initialize_current_platform()
    apply_env_selected_rollout_patches()
    bootstrap_scheduler_process(spec)


def _launch_server_module():
    """The module whose ``launch_server`` runs: newer sglang-diffusion moved it and left a shim at the old path."""
    import importlib

    path = "sglang.multimodal_gen.runtime"
    try:
        return importlib.import_module(f"{path}.entrypoints.launch_server")
    except ModuleNotFoundError as error:
        if error.name != f"{path}.entrypoints.launch_server":
            raise
        return importlib.import_module(f"{path}.launch_server")


def _launch_server_target(server_args, apply_rollout_patches: bool = False):
    # addict.Dict loses its `__frozen` attribute across spawn pickle; rebuild it.
    import addict

    if server_args.attention_backend_config is not None:
        server_args.attention_backend_config = addict.Dict(server_args.attention_backend_config)

    launch_server_module = _launch_server_module()
    if apply_rollout_patches:
        # Rebind the scheduler entrypoint in launch_server's module so spawn pickles our patched wrapper by qualname.
        launch_server_module.bootstrap_scheduler_process = _bootstrap_scheduler_process_with_rollout_patches

    launch_server_module.launch_server(server_args)


def launch_server_process(
    server_args: ServerArgs,
    apply_rollout_patches: bool = False,
) -> multiprocessing.Process:
    # use spawn to avoid potential risks of fork in terms of subthreads or CUDA.
    multiprocessing.set_start_method("spawn", force=True)
    server_args.host = server_args.host.strip("[]")
    p = multiprocessing.Process(
        target=_launch_server_target,
        args=(server_args, apply_rollout_patches),
    )
    p.start()

    # Only the engine's first node serves HTTP; it is healthy once the workers of every node have joined it.
    if server_args.node_rank == 0:
        _wait_server_healthy(
            base_url=server_args.url(),
            is_process_alive=lambda: p.is_alive(),
        )

    return p


def _wait_server_healthy(base_url, is_process_alive):
    headers = {
        "Content-Type": "application/json; charset=utf-8",
    }

    with requests.Session() as session:
        while True:
            try:
                response = session.get(f"{base_url}/health_generate", headers=headers)
                if response.status_code == 200:
                    break
            except requests.RequestException:
                pass

            if not is_process_alive():
                raise Exception("Server process terminated unexpectedly.")

            time.sleep(2)


class SGLangDiffusionEngine(RayActor):
    def __init__(self, args, rank: int, base_gpu_id: int | None = None):
        self.args = args
        self.rank = rank
        self.base_gpu_id = base_gpu_id
        self._admin_api_key = None

    def init(self, dist_init_addr, port, nccl_port, host=None, node_rank=0):
        self.router_ip = self.args.sglang_router_ip
        self.router_port = self.args.sglang_router_port

        host = host or get_host_info()[1]

        def _format_v6_uri(addr):
            if not addr or addr.startswith("["):
                return addr
            try:
                if ipaddress.ip_address(addr).version == 6:
                    return f"[{addr}]"
            except ValueError:
                pass
            return addr

        host = _format_v6_uri(host)

        server_args_dict = _compute_server_args(
            self.args,
            host=host,
            port=port,
            nccl_port=nccl_port,
            dist_init_addr=dist_init_addr,
            node_rank=node_rank,
        )

        self._admin_api_key = server_args_dict.get("admin_api_key")
        self.node_rank = server_args_dict.get("node_rank", 0)
        self.server_host = server_args_dict["host"]
        self.server_port = server_args_dict["port"]

        self._init_normal(server_args_dict)

    def _init_normal(self, server_args_dict):
        from sglang.multimodal_gen.runtime.server_args import ServerArgs

        _require_engine_rejects_unnamed_request_keys()
        logger.info(f"Launch HttpServerEngineAdapter at: {self.server_host}:{self.server_port}")
        self._pin_to_assigned_gpu()
        from miles.backends.sglang_diffusion_utils.monkey_patches import ROLLOUT_PATCH_GROUPS_ENV

        patch_groups = self.args.rollout_patch_groups
        if patch_groups:
            os.environ[ROLLOUT_PATCH_GROUPS_ENV] = ",".join(patch_groups)
            logger.info("Launching sglang-d with rollout patch groups: %s", patch_groups)
        self.process = launch_server_process(
            ServerArgs.from_kwargs(**server_args_dict),
            apply_rollout_patches=bool(patch_groups),
        )

        if self.node_rank == 0 and self.router_ip and self.router_port:
            if self.args.use_miles_router:
                response = requests.post(
                    f"http://{self.router_ip}:{self.router_port}/add_worker?url=http://{self.server_host}:{self.server_port}"
                )
                response.raise_for_status()
            else:
                # SGL-D router TODO: add_worker path for the non-miles router
                logger.warning("Skipping router add_worker: only miles_router is supported for now")

    def _pin_to_assigned_gpu(self):
        if self.base_gpu_id is None:
            return
        span = min(self.args.rollout_num_gpus_per_engine, self.args.num_gpus_per_node)
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not cvd:
            # No ambient device list (full-node multi-node ray start): pin to the physical GPUs.
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(self.base_gpu_id + i) for i in range(span))
            return
        visible = [x.strip() for x in cvd.split(",") if x.strip()]
        local_idx = _to_local_gpu_id(self.base_gpu_id)
        pinned = ",".join(visible[local_idx : local_idx + span])
        os.environ["CUDA_VISIBLE_DEVICES"] = pinned
        logger.info(
            f"Engine rank={self.rank}: pinned CUDA_VISIBLE_DEVICES={pinned} "
            f"(base_gpu_id={self.base_gpu_id}, local_idx={local_idx})"
        )

    def _make_request(self, endpoint: str, payload: dict | None = None):
        """Make a POST request to the specified endpoint with the given payload.

        Args:
            endpoint: The API endpoint to call
            payload: The JSON payload to send (default: empty dict)

        Returns:
            The JSON response from the server
        """
        if self.node_rank != 0:
            return

        url = f"http://{self.server_host}:{self.server_port}/{endpoint}"
        # An engine started with an admin key refuses weight updates and sleep requests without it.
        auth = {"headers": {"Authorization": f"Bearer {self._admin_api_key}"}} if self._admin_api_key else {}
        response = requests.post(url, json=payload or {}, **auth)
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            e.add_note(f"{response.text=}")
            raise
        return response.json()

    def health_generate(self, timeout: float = 5.0) -> bool:
        """Run /health_generate on the underlying SGLang-Diffusion HTTP server.

        Args:
            timeout: Timeout for the health request in seconds.

        Returns:
            True if the server responds with HTTP 200.

        Raises:
            requests.RequestException: If the request fails for any reason, including timeout.
        """
        if self.node_rank != 0:
            return True

        response = requests.get(
            f"http://{self.server_host}:{self.server_port}/health_generate",
            timeout=timeout,
        )
        response.raise_for_status()
        return True

    def update_weights_from_tensor(
        self,
        serialized_named_tensors: list[str],
        payload_gpu_uuids: list[str],
        load_format: str | None = None,
        target_modules: list[str] | None = None,
        weight_version: str | None = None,
        weight_update_mode: str | None = None,
        lora_alpha: int | None = None,
        lora_rank: int | None = None,
    ):
        """
        Update model weights from tensor data. The HTTP server will only post meta data, and the real weights will be copied directly from GPUs.

        Note: The model should be on GPUs rather than CPU for this functionality to work properly.
        If you encounter issues, ensure your model is loaded on GPU devices rather than CPU.
        """
        payload = {
            "serialized_named_tensors": serialized_named_tensors,
            "payload_gpu_uuids": payload_gpu_uuids,
            "load_format": load_format,
        }
        if target_modules is not None:
            payload["target_modules"] = target_modules
        if weight_version is not None:
            payload["weight_version"] = weight_version
        if weight_update_mode is not None:
            payload["weight_update_mode"] = weight_update_mode
        if lora_alpha is not None:
            payload["lora_alpha"] = lora_alpha
        if lora_rank is not None:
            payload["lora_rank"] = lora_rank
        return self._make_request(
            "update_weights_from_tensor",
            payload,
        )

    def init_weights_update_group(
        self, master_address, master_port, rank_offset, world_size, group_name, backend="nccl"
    ):
        return self._make_request(
            "init_weights_update_group",
            {
                "master_address": master_address,
                "master_port": master_port,
                "rank_offset": rank_offset,
                "world_size": world_size,
                "group_name": group_name,
                "backend": backend,
            },
        )

    def destroy_weights_update_group(self, group_name):
        return self._make_request("destroy_weights_update_group", {"group_name": group_name})

    def update_weights_from_distributed(
        self,
        names,
        dtypes,
        shapes,
        group_name,
        target_modules,
        weight_update_mode=None,
        lora_alpha=None,
        lora_rank=None,
    ):
        return self._make_request(
            "update_weights_from_distributed",
            {
                "names": names,
                "dtypes": dtypes,
                "shapes": shapes,
                "group_name": group_name,
                "target_modules": target_modules,
                "weight_update_mode": weight_update_mode,
                "lora_alpha": lora_alpha,
                "lora_rank": lora_rank,
            },
        )

    def get_weights_checksum(self, module_names: list[str] | None = None) -> dict:
        """Query the live engine for SHA-256 checksums of the named pipeline modules.

        Used by the training-side weight-sync verifier to confirm the rollout
        engine actually applied the tensors we just pushed.
        """
        return self._make_request(
            "get_weights_checksum",
            {"module_names": module_names} if module_names is not None else {},
        )

    def shutdown(self):
        logger.info(f"Shutdown engine {self.server_host}:{self.server_port}...")
        if self.node_rank == 0:
            worker_url = f"http://{self.server_host}:{self.server_port}"
            response = None
            if self.args.use_miles_router:
                response = requests.post(f"http://{self.router_ip}:{self.router_port}/remove_worker?url={worker_url}")
            else:
                # SGL-D router TODO: shutdown for sglang-diffusion router
                logger.warning("Failed to fetch workers list or remove worker: now only support miles_router")

            if response is not None:
                response.raise_for_status()
        kill_process_tree(self.process.pid)

    def release_memory_occupation(self, drop_weights: list[str] | None = None):
        """Move the engine off the GPU; the weights of ``drop_weights`` modules are freed, for a full sync to rewrite."""
        return self._make_request(
            "release_memory_occupation", {"drop_weights": drop_weights} if drop_weights else None
        )

    def resume_memory_occupation(self, tags: list[str] | None = None):
        return self._make_request("resume_memory_occupation")

    def simulate_crash(self):
        if not getattr(self, "process", None):
            logger.info("simulate_crash called but no local engine process exists; skip kill")
            return

        logger.info(f"Simulating crash on engine {self.server_host}:{self.server_port}...")
        self.shutdown()


def _nodes_per_engine(args) -> int:
    return max(1, args.rollout_num_gpus_per_engine // args.num_gpus_per_node)


def _compute_server_args(args, host, port, nccl_port, dist_init_addr=None, node_rank=0):
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    # Only set fields SGL-D's ServerArgs actually accepts. GPU pinning is done
    # in `_init_normal` via CUDA_VISIBLE_DEVICES — SGL-D has no base_gpu_id arg.
    kwargs = {
        "model_path": args.hf_checkpoint,
        "trust_remote_code": True,
        "host": host,
        "port": port,
        "nccl_port": nccl_port,
        # Distinct per engine so concurrent settle_port() probes don't race on the default.
        "master_port": nccl_port + 10000 if nccl_port is not None else None,
        # SGL-D runs one worker per num_gpus, across all the engine's nodes; tp_size * sp_degree splits that span.
        "num_gpus": args.rollout_num_gpus_per_engine,
        "tp_size": args.sglang_tp_size,
        "sp_degree": args.sglang_sp_degree,
        "enable_cfg_parallel": args.sglang_enable_cfg_parallel,
        # Skip warmup to avoid timeout during RL rollouts.
        "warmup_mode": "off",
        # Miles places rollout memory itself (offload_rollout / onload_weights); sglang-d's auto policy would
        # offload by the startup free memory, and its layerwise DiT offload breaks TP>1 full-weight sync.
        "performance_mode": "manual",
    }

    nodes_per_engine = _nodes_per_engine(args)
    if nodes_per_engine > 1:
        # Every node of the engine launches its own share of the workers and joins them at dist_init_addr.
        kwargs.update(nnodes=nodes_per_engine, node_rank=node_rank, dist_init_addr=dist_init_addr)

    if getattr(args, "diffusion_flow_shift", None) is not None:
        kwargs["flow_shift"] = float(args.diffusion_flow_shift)

    # Forward remaining ServerArgs fields set via --sglang-* CLI (ulysses_degree, ring_degree, dp_size, etc.).
    for attr in dataclasses.fields(ServerArgs):
        if hasattr(args, f"sglang_{attr.name}") and attr.name not in kwargs:
            kwargs[attr.name] = getattr(args, f"sglang_{attr.name}")

    # Engines that take the key refuse weight updates and sleep requests without one.
    if "admin_api_key" in kwargs and kwargs["admin_api_key"] is None:
        kwargs["admin_api_key"] = os.environ.get("SGLANG_ADMIN_API_KEY") or secrets.token_urlsafe(32)

    if args.use_output_store:
        kwargs.update(sglang_output_store_server_args(args, local_hostname=host.strip("[]")))
    if rollout_merges_lora(args):
        kwargs["lora_target_modules"] = args.lora_target_modules
    # dit_precision / vae_precision are PipelineConfig fields, not ServerArgs, so forward them explicitly (only when changed from the class default, to avoid clobbering a subclass override).
    from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig

    for field_name in ("dit_precision", "vae_precision"):
        val = getattr(args, f"sglang_{field_name}", None)
        if val is not None and val != getattr(PipelineConfig, field_name, None):
            kwargs[field_name] = val

    return kwargs
