"""LoRA on MAGI-2's linears and on its experts, one adapter per expert.

A weight with an adapter is merged before it is used, in the forward and in the weight sync alike, so the rollout engine
serves the exact weights the trainer computes with and needs no LoRA of its own.

    weight [N, out, in]  +  scaling * lora_B [N, out, r] @ lora_A [N, r, in]      N experts of a layer, or modalities

The adapters sit next to the weight they change: they are stacked over the experts as it is, so expert parallelism, FSDP
and checkpoints treat them as any stacked parameter.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from miles.backends.fsdp_utils.models.native.magi2.adapted import Adapted

# the weights a LoRA can change, all of them unless --lora-target-modules names some: every projection that runs in bf16
TARGETS = (
    "linear_qkv",
    "linear_proj",
    "gate_up_proj",
    "down_proj",
    "split_linear",
    "merge_linear",
    "shared_gate_up_proj",
    "shared_down_proj",
    "modality_gate_up_proj",
    "modality_down_proj",
    "experts",
)


def add_lora(
    model: nn.Module, *, rank: int, alpha: float, targets: tuple[str, ...], dtype: torch.dtype = torch.float32
) -> None:
    """Freeze ``model`` and give every target its adapters, without values: ``init_lora`` sets them after sharding."""
    model.requires_grad_(False)
    found = set()
    for name, module in model.named_modules():
        target = name.rpartition(".")[2]
        if not isinstance(module, Adapted) or target not in targets:
            continue
        found.add(target)
        module.lora_scaling = alpha / rank
        for weight_name, (count, out_features, in_features) in module.adapter_shapes().items():
            for half, shape in (("A", (count, rank, in_features)), ("B", (count, out_features, rank))):
                parameter = nn.Parameter(torch.empty(shape, dtype=dtype, device="meta"))
                module.register_parameter(f"lora_{half}_{weight_name}", parameter)
    if missing := set(targets) - (found & set(TARGETS)):
        raise ValueError(f"--lora-target-modules {sorted(missing)} are not MAGI-2 modules; it has {list(TARGETS)}")


@torch.no_grad()
def init_lora(model: nn.Module, *, seed: int, init_weights: str) -> None:
    """lora_B to zero and lora_A as PEFT draws it for ``--lora-init-weights``, each expert its own.

    A lora_A is drawn whole from its name, and each rank keeps its shard, so every layout starts from the same values.
    """
    for name, parameter in model.named_parameters():
        half = name.rpartition(".")[2][:7]
        local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
        if half == "lora_B_":
            local.zero_()
        elif half == "lora_A_":
            digest = hashlib.sha256(f"{seed}/{name}".encode()).digest()
            generator = torch.Generator("cuda").manual_seed(int.from_bytes(digest[:7], "little"))
            whole = torch.empty(parameter.shape, dtype=parameter.dtype, device="cuda")
            rank, in_features = parameter.shape[-2:]
            if init_weights == "gaussian":
                whole.normal_(0, 1 / rank, generator=generator)
            else:
                bound = 1 / math.sqrt(in_features)
                whole.uniform_(-bound, bound, generator=generator)
            local.copy_(_shard_of(whole, parameter))


def _shard_of(whole: torch.Tensor, parameter: torch.Tensor) -> torch.Tensor:
    if not isinstance(parameter, DTensor):
        return whole
    for mesh_dim, placement in enumerate(parameter.placements):
        if placement.is_shard():
            size, index = parameter.device_mesh.size(mesh_dim), parameter.device_mesh.get_local_rank(mesh_dim)
            chunks = whole.chunk(size, dim=placement.dim)
            # As FSDP shards a dimension its ranks do not divide: the last ranks may hold nothing.
            whole = chunks[index] if index < len(chunks) else whole.narrow(placement.dim, 0, 0)
    return whole


@contextmanager
def lora_disabled(model: nn.Module) -> Iterator[None]:
    """The model without its adapters: the frozen base, a reference for a KL or MSE term."""
    adapted = [module for module in model.modules() if isinstance(module, Adapted)]
    for module in adapted:
        module.lora_enabled = False
    try:
        yield
    finally:
        for module in adapted:
            module.lora_enabled = True
