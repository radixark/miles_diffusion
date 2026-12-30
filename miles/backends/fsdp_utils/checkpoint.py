from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from itertools import chain
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict
from torch.distributed.checkpoint.stateful import Stateful

from miles.utils.distributed_utils import init_gloo_group

logger = logging.getLogger(__name__)


def _cpu_process_group() -> dist.ProcessGroup | None:
    """Return a Gloo process group for CPU-side metadata coordination and checkpoint barriers.

    Routing DCP planning, object collectives, and storage barriers over Gloo avoids unnecessary GPU staging on NCCL
    ``default_pg``, prevents NCCL watchdog contention during slow filesystem I/O (such as checkpoint pruning), and
    avoids pre-connecting star P2P links on ``default_pg``.
    """
    if not dist.is_initialized() or dist.get_backend() in ("gloo", "fake"):
        return None
    return init_gloo_group()


def sync_model_dtypes(model: torch.nn.Module) -> None:
    """Match meta parameter and buffer dtypes to rank 0 before FSDP sharding."""
    rank = dist.get_rank()
    tensors = list(chain(model.parameters(), model.buffers()))
    dtypes = [tensor.dtype for tensor in tensors] if rank == 0 else None
    objects = [dtypes]
    dist.broadcast_object_list(objects, src=0, group=_cpu_process_group())
    if rank != 0:
        for tensor, dtype in zip(tensors, objects[0], strict=True):
            tensor.data = tensor.data.to(dtype)


def broadcast_full_state_to_fsdp(
    model: torch.nn.Module,
    full_state: dict,
    *,
    cpu_offload: bool,
) -> None:
    """Materialize FSDP2 shards from rank 0's full initial state dict."""
    from torch.distributed.checkpoint.state_dict import set_model_state_dict

    if dist.get_rank() == 0:
        # Rank 0 was sharded on real CPU weights; move them (and real buffers) along.
        model.to(device=torch.cuda.current_device(), non_blocking=True)
    else:
        # to_empty creates tensors on device without initializing memory.
        model.to_empty(device=torch.cuda.current_device())

    set_model_state_dict(
        model,
        full_state,
        options=StateDictOptions(
            full_state_dict=True,
            cpu_offload=cpu_offload,
            broadcast_from_rank0=True,
        ),
    )
    # State dict loading does not cover non-persistent buffers (e.g. Wan rope
    # tables), so broadcast rank 0's real values explicitly.
    for buffer in model.buffers():
        dist.broadcast(buffer, src=0)

    if cpu_offload:
        model.to("cpu", non_blocking=True)
        # CPUOffloadPolicy manages params only; buffers must live on GPU for forward.
        for buffer in model.buffers():
            buffer.data = buffer.data.to(torch.cuda.current_device())


def holds_on_every_rank(condition: bool, *, what: str) -> bool:
    """Whether ``condition`` holds on every rank; ranks that answer differently all raise, naming ``what`` holds where."""
    conditions = [None] * dist.get_world_size()
    dist.all_gather_object(conditions, condition, group=_cpu_process_group())
    if any(conditions) and not all(conditions):
        raise ValueError(f"{what} on ranks {[rank for rank, held in enumerate(conditions) if held]} only")
    return all(conditions)


def _base_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The state dict without LoRA adapters, which no checkpoint file holds."""
    return {name: tensor for name, tensor in model.state_dict().items() if not _is_lora_param_name(name)}


def _state_mismatch(model: torch.nn.Module, files: list[Path], checkpoint_name: Callable[[str], str]) -> str | None:
    """Why the files cannot hold the model's state dict: a tensor of it missing from the files or saved with another
    shape, or a buffer outside the state dict that the constructor left on meta (no file holds it). The files may
    hold tensors the model does not have."""
    from safetensors import safe_open

    state = _base_state(model)
    on_meta = [name for name, buffer in model.named_buffers() if name not in state and buffer.is_meta]
    if on_meta:
        return f"buffers outside the state dict are on meta and in no file: {on_meta}"
    saved = {}
    for file in files:
        with safe_open(file, framework="pt") as tensors:
            saved.update({name: tuple(tensors.get_slice(name).get_shape()) for name in tensors.keys()})
    differing = sorted(
        name for name, tensor in state.items() if saved.get(checkpoint_name(name)) != tuple(tensor.shape)
    )
    if differing:
        return f"{len(differing)} tensors of the model are missing from the files or saved with another shape, e.g. {differing[:5]}"
    return None


@torch.no_grad()
def load_safetensors_to_fsdp(
    model: torch.nn.Module, files: list[Path], *, cpu_offload: bool, checkpoint_name: Callable[[str], str]
) -> None:
    """Materialize FSDP2 shards by reading each rank's own slice of every parameter from the files.

    ``checkpoint_name`` turns a state dict name into the files' name of that tensor. A buffer outside the state dict is
    in no file: it keeps the value the constructor computed on this rank. Nor is a LoRA adapter: it comes out without
    values.
    """
    # Every rank raises or none does: a rank raising alone would leave the others in the collective read.
    mismatches = [None] * dist.get_world_size()
    dist.all_gather_object(mismatches, _state_mismatch(model, files, checkpoint_name), group=_cpu_process_group())
    if any(mismatches):
        found = "; ".join(f"rank {rank}: {why}" for rank, why in enumerate(mismatches) if why)
        raise ValueError(f"{[str(file) for file in files]} do not hold the model's state dict ({found})")
    device = torch.cuda.current_device()
    # Buffers were computed for real on every rank; to_empty would wipe them. One still on meta is in the state
    # dict, and the read fills it. to_empty splits a tensor two modules share, so each name keeps its own entry.
    buffers = dict(model.named_buffers(remove_duplicate=False))
    model.to_empty(device="cpu" if cpu_offload else device)
    for name, buffer in model.named_buffers(remove_duplicate=False):
        if not buffers[name].is_meta:
            buffer.copy_(buffers[name])
    # The reader takes every safetensors file of one folder, and the files' own folder may hold others (a variant).
    with tempfile.TemporaryDirectory() as folder:
        for file in files:
            os.symlink(file.resolve(), Path(folder) / file.name)
        state = {checkpoint_name(name): tensor for name, tensor in _base_state(model).items()}
        dcp.load(
            state,
            storage_reader=dcp.HuggingFaceStorageReader(folder, thread_count=4),
            process_group=_cpu_process_group(),
        )
    if cpu_offload:
        # CPUOffloadPolicy manages params only; buffers must live on GPU for forward.
        for buffer in model.buffers():
            buffer.data = buffer.data.to(device)


def _is_lora_param_name(name: str) -> bool:
    return "lora_" in name


class ModelState(Stateful):
    """Wrapper for model state. ``lora_only=True`` saves/loads only LoRA
    adapter weights; base weights come from ``args.hf_checkpoint`` on init."""

    def __init__(self, model, lora_only: bool = False):
        self.model = model
        self.lora_only = lora_only

    def state_dict(self):
        model_state_dict, _ = get_state_dict(self.model, optimizers=[])
        if self.lora_only:
            model_state_dict = {k: v for k, v in model_state_dict.items() if _is_lora_param_name(k)}
        return {"model": model_state_dict}

    def load_state_dict(self, state_dict):
        options = StateDictOptions(strict=False) if self.lora_only else None
        incompatible = set_state_dict(
            self.model,
            optimizers=[],
            model_state_dict=state_dict["model"],
            optim_state_dict=None,
            options=options,
        )
        # strict=False swallows mismatches; lora_only expects missing base keys, anything else is a bad checkpoint
        unclaimed = list(incompatible.unexpected_keys)
        unfilled = [k for k in incompatible.missing_keys if not self.lora_only or _is_lora_param_name(k)]
        if unclaimed or unfilled:
            logger.error(
                f"[FSDP] Checkpoint mismatch: {len(unclaimed)} unclaimed checkpoint keys, "
                f"{len(unfilled)} unfilled model params (e.g. {(unclaimed + unfilled)[:3]})"
            )
        else:
            logger.info(f"[FSDP] Applied {len(state_dict['model'])} params from the checkpoint")


class OptimizerState(Stateful):
    """Wrapper for optimizer state only. ``allowed_missing`` is for a load: a
    list of substring patterns; matching params the checkpoint holds no state
    for (not in ``saved_param_names``) are filtered out of the loaded state
    dict so DCP's strict matching tolerates trainable params the saving run
    never stepped."""

    def __init__(self, model, optimizer, allowed_missing: list[str] | None = None, saved_param_names=frozenset()):
        self.model = model
        self.optimizer = optimizer
        self.allowed_missing = tuple(allowed_missing or ())
        self.saved_param_names = saved_param_names

    def state_dict(self):
        _, optimizer_state_dict = get_state_dict(self.model, optimizers=self.optimizer)
        if self.allowed_missing:
            optimizer_state_dict["state"] = {
                param_name: param_state
                for param_name, param_state in optimizer_state_dict["state"].items()
                if param_name in self.saved_param_names
                or not any(pattern in param_name for pattern in self.allowed_missing)
            }
        return {"optim": optimizer_state_dict}

    def load_state_dict(self, state_dict):
        optim_state = state_dict["optim"]
        if self.allowed_missing:
            # set_state_dict KeyErrors on missing fqn for any requires_grad param (no
            # strict flag covers it); empty {} is valid never-stepped state for AdamW.
            loaded = optim_state.setdefault("state", {})
            for fqn, param in self.model.named_parameters():
                if not param.requires_grad or fqn in loaded:
                    continue
                if any(pattern in fqn for pattern in self.allowed_missing):
                    loaded[fqn] = {}
        set_state_dict(
            self.model,
            optimizers=self.optimizer,
            model_state_dict=None,
            optim_state_dict=optim_state,
        )


def _has_previous_ema(ema_dir: Path) -> bool:
    saved_keys = dcp.FileSystemReader(str(ema_dir)).read_metadata().state_dict_metadata
    return any(key.endswith(".previous_ema") for key in saved_keys)


class LRSchedulerState(Stateful):
    """Wrapper for LR scheduler state only."""

    def __init__(self, lr_scheduler):
        self.lr_scheduler = lr_scheduler

    def state_dict(self):
        return {"lr_scheduler": self.lr_scheduler.state_dict()}

    def load_state_dict(self, state_dict):
        self.lr_scheduler.load_state_dict(state_dict["lr_scheduler"])


def _read_checkpoint_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse checkpoint metadata at {path}")
        return {}


def _write_checkpoint_metadata(path: Path, metadata: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    tmp_path.replace(path)


def load(actor: Any) -> dict[str, Any] | None:
    """Load model and EMA state independently of the optional training optimizer state."""
    load_root = actor.args.load
    if load_root is None:
        return None

    root_path = Path(load_root).expanduser()
    if not root_path.exists():
        logger.info(f"[FSDP] Checkpoint directory {root_path} not found; skipping load.")
        return None

    target_step = actor.args.ckpt_step
    if target_step is None:
        tracker_file = root_path / "latest_checkpointed_iteration.txt"
        if not tracker_file.exists():
            logger.info(f"[FSDP] No tracker file at {tracker_file}; skipping load.")
            return None
        tracker_text = tracker_file.read_text().strip()
        target_step = int(tracker_text)

    checkpoint_dir = root_path / f"iter_{target_step:07d}"
    model_dir = checkpoint_dir / "model"
    optimizer_dir = checkpoint_dir / "optimizer"
    lr_scheduler_dir = checkpoint_dir / "lr_scheduler"
    ema_dir = checkpoint_dir / "ema"

    if not model_dir.exists():
        logger.info(f"[FSDP] Model checkpoint {model_dir} not found; skipping load.")
        return None

    # Load model weights (always)
    lora_only = actor.args.use_lora
    model_state = ModelState(actor.model, lora_only=lora_only)
    state_dict = {"model_state": model_state}

    try:
        dcp.load(state_dict=state_dict, checkpoint_id=str(model_dir), process_group=_cpu_process_group())
        logger.info(f"[FSDP] Loaded model from {model_dir}")
    except Exception as e:
        logger.error(f"[FSDP] Failed to load model from {model_dir}: {e}")
        return None

    if actor.ema_optimizer is not None:
        if ema_dir.exists():
            # Synchronous runs and async runs without --async-exact-resume save no previous EMA.
            restarts_previous = actor.ema_optimizer.keep_previous and not _has_previous_ema(ema_dir)
            if restarts_previous:
                # DCP fails on keys the checkpoint lacks; reset_previous puts them back after the load.
                for state in actor.ema_optimizer.state.values():
                    del state["previous_ema"]
            ema_state = OptimizerState(actor.model, actor.ema_optimizer)
            dcp.load({"ema_state": ema_state}, checkpoint_id=str(ema_dir), process_group=_cpu_process_group())
            logger.info(f"[FSDP] Loaded EMA from {ema_dir}")
            if restarts_previous:
                actor.ema_optimizer.reset_previous()
                logger.warning(
                    "[FSDP] EMA checkpoint has no previous EMA; the first async batch samples the loaded EMA"
                )
        else:
            actor.ema_optimizer.reset_from_model()
            logger.info("[FSDP] EMA checkpoint missing; initialized EMA from the loaded model")

    # Load optimizer state (optional)
    load_optimizer = not actor.args.no_load_optim
    if load_optimizer and (optimizer_dir / ".metadata").exists():
        allowed_missing = actor.train_pipeline_config.optimizer_state_allowed_missing
        state_key = "optim_state"
        # A saved state key is "<state_key>.optim.state.<param name>.<state field>"; param_groups keys sit next to them.
        prefix = f"{state_key}.optim.state."
        saved_keys = dcp.FileSystemReader(str(optimizer_dir)).read_metadata().state_dict_metadata
        saved_param_names = {
            key.removeprefix(prefix).rpartition(".")[0] for key in saved_keys if key.startswith(prefix)
        }
        optimizer_state = OptimizerState(actor.model, actor.optimizer, allowed_missing, saved_param_names)
        optim_state_dict = {state_key: optimizer_state}
        try:
            dcp.load(state_dict=optim_state_dict, checkpoint_id=str(optimizer_dir), process_group=_cpu_process_group())
            logger.info(f"[FSDP] Loaded optimizer from {optimizer_dir}")
        except Exception as e:
            logger.warning(f"[FSDP] Failed to load optimizer from {optimizer_dir}: {e}")
    elif load_optimizer:
        logger.info(f"[FSDP] Optimizer checkpoint not found at {optimizer_dir}, skipping optimizer load.")

    # Load LR scheduler state (optional)
    load_lr_scheduler = (lr_scheduler_dir / ".metadata").exists()
    if load_lr_scheduler:
        lr_scheduler_state = LRSchedulerState(actor.lr_scheduler)
        lr_scheduler_state_dict = {"lr_scheduler_state": lr_scheduler_state}
        try:
            dcp.load(
                state_dict=lr_scheduler_state_dict,
                checkpoint_id=str(lr_scheduler_dir),
                process_group=_cpu_process_group(),
            )
            logger.info(f"[FSDP] Loaded LR scheduler from {lr_scheduler_dir}")
        except Exception as e:
            logger.warning(f"[FSDP] Failed to load LR scheduler from {lr_scheduler_dir}: {e}")
    else:
        logger.info(f"[FSDP] LR scheduler checkpoint not found at {lr_scheduler_dir}, skipping LR scheduler load.")

    rng_state = None
    rng_path = checkpoint_dir / "rng.pt"
    if rng_path.exists():
        rng_state = torch.load(rng_path, map_location="cpu")

    metadata = _read_checkpoint_metadata(checkpoint_dir / "meta.json")

    return {
        "rng": rng_state,
        "metadata": metadata,
        "iteration": target_step,
    }


def finalize_load(actor: Any, checkpoint_payload: dict[str, Any] | None) -> None:
    if checkpoint_payload is None:
        dist.barrier(group=_cpu_process_group())
        return

    if checkpoint_payload.get("rng") is not None and not actor.args.no_load_rng:
        rng_state = checkpoint_payload["rng"]
        if "torch" in rng_state:
            torch.set_rng_state(rng_state["torch"])
        if torch.cuda.is_available() and "cuda" in rng_state:
            torch.cuda.set_rng_state_all(rng_state["cuda"])

    metadata = checkpoint_payload.get("metadata") or {}
    iteration = checkpoint_payload.get("iteration")
    if metadata:
        actor.global_step = int(metadata.get("global_step", actor.global_step))
        actor.micro_step = int(metadata.get("micro_step", actor.micro_step))
        next_rollout = metadata.get("next_rollout_id")
        if next_rollout is not None:
            actor.args.start_rollout_id = next_rollout
    elif iteration is not None:
        if actor.args.start_rollout_id is None:
            actor.args.start_rollout_id = iteration

    torch.cuda.synchronize()
    dist.barrier(group=_cpu_process_group())


def save(actor: Any, iteration: int) -> None:
    """Save model and EMA state even when training optimizer state is omitted."""
    torch.cuda.synchronize()

    base_dir = Path(actor.args.save).expanduser()
    step_id = iteration + 1
    checkpoint_dir = base_dir / f"iter_{step_id:07d}"
    model_dir = checkpoint_dir / "model"
    optimizer_dir = checkpoint_dir / "optimizer"
    lr_scheduler_dir = checkpoint_dir / "lr_scheduler"
    ema_dir = checkpoint_dir / "ema"

    if dist.get_rank() == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        if not actor.args.no_save_optim:
            optimizer_dir.mkdir(parents=True, exist_ok=True)
            lr_scheduler_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier(group=_cpu_process_group())

    # Save model weights
    lora_only = actor.args.use_lora
    model_state = ModelState(actor.model, lora_only=lora_only)
    state_dict = {"model_state": model_state}
    dcp.save(state_dict, checkpoint_id=str(model_dir), process_group=_cpu_process_group())

    if actor.ema_optimizer is not None:
        ema_state = OptimizerState(actor.model, actor.ema_optimizer)
        dcp.save({"ema_state": ema_state}, checkpoint_id=str(ema_dir), process_group=_cpu_process_group())

    # --no-save-optim drops both the optimizer and the LR scheduler.
    if not actor.args.no_save_optim:
        optimizer_state = OptimizerState(actor.model, actor.optimizer)
        dcp.save(
            {"optim_state": optimizer_state},
            checkpoint_id=str(optimizer_dir),
            process_group=_cpu_process_group(),
        )

        lr_scheduler_state = LRSchedulerState(actor.lr_scheduler)
        dcp.save(
            {"lr_scheduler_state": lr_scheduler_state},
            checkpoint_id=str(lr_scheduler_dir),
            process_group=_cpu_process_group(),
        )

    if dist.get_rank() == 0:
        rng_state = {"torch": torch.get_rng_state()}
        rng_state["cuda"] = torch.cuda.get_rng_state_all()
        torch.save(rng_state, checkpoint_dir / "rng.pt")

        metadata = {
            "iteration": step_id,
            "rollout_id": iteration,
            "next_rollout_id": iteration + 1,
            "global_step": actor.global_step,
            "micro_step": actor.micro_step,
            "world_size": dist.get_world_size(),
            "timestamp": time.time(),
        }
        _write_checkpoint_metadata(checkpoint_dir / "meta.json", metadata)

        tracker_file = base_dir / "latest_checkpointed_iteration.txt"
        tracker_file.write_text(str(step_id))
        logger.info(f"[FSDP] Saved checkpoint to {checkpoint_dir}")
        if actor.args.save_total_limit is not None:
            # By time, not by step: the directory may hold later steps of an earlier run.
            by_time = sorted(base_dir.glob("iter_*"), key=lambda path: path.stat().st_mtime)
            for old_dir in by_time[: -actor.args.save_total_limit]:
                shutil.rmtree(old_dir)

    dist.barrier(group=_cpu_process_group())
