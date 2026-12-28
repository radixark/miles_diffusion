"""Native LoRA: adapters on a native family's ``nn.Linear`` and ``GroupedLinear`` modules, where PEFT wraps neither.

The interface follows PEFT's: ``get_native_lora_model(model, LoraConfig)`` as ``get_peft_model``, adapters named
``<module>.lora_A.weight`` / ``<module>.lora_B.weight`` as in PEFT's saved adapters, and ``model.disable_adapter()``.
The forward adds each adapter's low-rank update to its module's output, or under ``--lora-forward merged`` runs on the
weight with the adapter merged in; the weight sync sends the weight with the adapter merged in, so the rollout engine
needs no LoRA of its own.

    nn.Linear      weight [out, in]                   lora_A.weight [r, in]      lora_B.weight [out, r]
    GroupedLinear  weight [N, out, in] or [N*out, in]  lora_A.weight [N, r, in]   lora_B.weight [N, out, r]
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from peft import LoraConfig
from peft.tuners.tuners_utils import check_target_module_exists
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor

from .grouped_linear import GroupedLinear, merge_lora

# 16 bytes of bf16
GROUPED_LINEAR_RANK_MULTIPLE = 8


class LoraWeight(nn.Module):
    """One half of an adapter: its ``weight`` is ``<module>.lora_A.weight`` or ``<module>.lora_B.weight``."""

    def __init__(self, shape: tuple[int, ...], *, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(shape, dtype=dtype, device=device))


class LoraLinear(nn.Linear):
    """An ``nn.Linear`` with an adapter; ``get_native_lora_model`` turns a targeted ``nn.Linear`` into one in place."""

    lora_scaling: float
    lora_enabled: bool = True
    lora_merged_forward: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.lora_enabled:
            return super().forward(x)
        if self.lora_merged_forward:
            weight = merge_lora(
                self.weight[None], self.lora_A.weight[None], self.lora_B.weight[None], self.lora_scaling
            )
            return F.linear(x, weight[0], self.bias)
        out = super().forward(x)
        return out + self.lora_scaling * F.linear(F.linear(x, self.lora_A.weight), self.lora_B.weight)


class NativeLoraModel(nn.Module):
    """What ``get_native_lora_model`` adds to a model's class: ``PeftModel``'s ``disable_adapter`` and
    ``print_trainable_parameters``, and the ``lora_config`` the adapters were made from."""

    lora_config: LoraConfig

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        modules = adapted_modules_by_weight_name(self).values()
        for module in modules:
            module.lora_enabled = False
        try:
            yield
        finally:
            for module in modules:
                module.lora_enabled = True

    def print_trainable_parameters(self) -> None:
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        total = sum(parameter.numel() for parameter in self.parameters())
        print(
            f"trainable params: {trainable:,d} || all params: {total:,d} || trainable%: {100 * trainable / total:.4f}"
        )


def get_native_lora_model(
    model: nn.Module, config: LoraConfig, *, dtype: torch.dtype, merged_forward: bool = False
) -> nn.Module:
    """Freeze ``model`` and give every module ``config.target_modules`` names an adapter, without values until
    ``init_adapters``.

    Args:
        model: the model before sharding.
        config: ``r``, ``lora_alpha``, ``target_modules`` (matched as PEFT matches them) and ``init_lora_weights``.
        dtype: the adapters' dtype.
        merged_forward: run each adapted module on its weight with the adapter merged in (``--lora-forward merged``).
    Returns:
        ``model`` itself, its class extended with ``NativeLoraModel`` and each targeted ``nn.Linear`` a ``LoraLinear``.
    """
    model.requires_grad_(False)
    rank = config.r
    adapted_names = []
    # a snapshot: the adapters added below are modules too, and no target
    for name, module in list(model.named_modules()):
        if not name or not check_target_module_exists(config, name):
            continue
        if type(module) is nn.Linear:
            module.__class__ = LoraLinear
            shapes = (rank, module.in_features), (module.out_features, rank)
        elif isinstance(module, GroupedLinear):
            if rank % GROUPED_LINEAR_RANK_MULTIPLE:
                raise ValueError(
                    f"--lora-rank {rank} on {name}, a GroupedLinear: torch._grouped_mm takes 16-byte strides, so the "
                    f"rank must be a multiple of {GROUPED_LINEAR_RANK_MULTIPLE}"
                )
            shapes = (module.num_groups, rank, module.in_features), (module.num_groups, module.out_features, rank)
        else:
            raise TypeError(
                f"--lora-target-modules match {name}, a {type(module).__name__}; native LoRA adapts plain nn.Linear "
                "and GroupedLinear"
            )
        adapted_names.append(name)
        device = module.weight.device
        module.lora_A, module.lora_B = (LoraWeight(shape, dtype=dtype, device=device) for shape in shapes)
        module.lora_scaling = config.lora_alpha / rank
        module.lora_merged_forward = merged_forward
    targets = config.target_modules
    if isinstance(targets, str):
        unmatched = [] if adapted_names else [targets]
    else:
        unmatched = sorted(
            target
            for target in targets
            if not any(name == target or name.endswith(f".{target}") for name in adapted_names)
        )
    if unmatched:
        raise ValueError(f"--lora-target-modules {unmatched} match no module of {type(model).__name__}")
    model.__class__ = type(f"NativeLora{type(model).__name__}", (NativeLoraModel, type(model)), {})
    model.lora_config = config
    return model


@torch.no_grad()
def init_adapters(model: NativeLoraModel, *, seed: int) -> None:
    """lora_B to zero and lora_A as PEFT draws it for ``model.lora_config.init_lora_weights``.

    A lora_A is drawn whole from its name and ``seed``, on the GPU when there is one, and each rank keeps its shard, so
    every layout starts alike, CPU offload included. A model FSDP has not sharded keeps it whole.
    """
    init_lora_weights = model.lora_config.init_lora_weights
    # one device for every draw, wherever the shard lives: CPU offload starts from the same values
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    for name, parameter in model.named_parameters():
        if name.endswith(".lora_B.weight"):
            parameter.zero_()
        elif name.endswith(".lora_A.weight"):
            digest = hashlib.sha256(f"{seed}/{name}".encode()).digest()
            generator = torch.Generator(device).manual_seed(int.from_bytes(digest[:7], "little"))
            whole = torch.empty(parameter.shape, dtype=parameter.dtype, device=device)
            rank, in_features = parameter.shape[-2:]
            if init_lora_weights == "gaussian":
                whole.normal_(0, 1 / rank, generator=generator)
            elif init_lora_weights is True:
                # PEFT's kaiming-uniform with a = sqrt(5)
                bound = 1 / math.sqrt(in_features)
                whole.uniform_(-bound, bound, generator=generator)
            else:
                raise ValueError(f'native LoRA takes init_lora_weights "gaussian" or True, got {init_lora_weights!r}')
            if isinstance(parameter, DTensor):
                # every rank drew the same whole, so each takes its shard without communicating
                whole = distribute_tensor(whole, parameter.device_mesh, parameter.placements, src_data_rank=None)
            parameter.copy_(whole)


def adapter_param_dtype_patterns(model: nn.Module) -> dict[str, str]:
    """FSDP parameter dtype patterns the adapters need: float32 for a merged forward, which merges as the sync does."""
    modules = adapted_modules_by_weight_name(model).values()
    return {"*.lora_*": "fp32"} if any(module.lora_merged_forward for module in modules) else {}


def adapted_modules_by_weight_name(model: nn.Module) -> dict[str, nn.Module]:
    """``<module>.weight`` -> module, for every module that carries an adapter."""
    return {
        f"{name}.weight": module
        for name, module in model.named_modules()
        if isinstance(module, LoraLinear) or (isinstance(module, GroupedLinear) and module.lora_scaling is not None)
    }


@torch.no_grad()
def merge_adapter_into_weight(
    weight: torch.Tensor,
    lora_A: torch.Tensor,
    lora_B: torch.Tensor,
    scaling: float,
    *,
    dtype: torch.dtype,
    max_bytes: int,
) -> torch.Tensor:
    """The weight the sync sends: ``weight`` in ``dtype`` with its adapter merged in (``merge_lora``).

    Args:
        weight: a ``LoraLinear`` or ``GroupedLinear`` weight, whole, in the layout the module stores it.
        lora_A: its adapter's ``lora_A.weight``, completed as ``weight`` was.
        lora_B: its adapter's ``lora_B.weight``, completed as ``weight`` was.
        scaling: the module's ``lora_scaling``.
        dtype: the forward dtype under a merged forward, which reads ``weight`` in it; else ``weight``'s own.
        max_bytes: the wide temporaries of one run of groups, at least one group whatever it takes.
    Returns:
        The merged weight in ``dtype``, shaped as ``weight``.
    """
    if lora_A.ndim == 2:
        lora_A, lora_B = lora_A[None], lora_B[None]
    by_group = weight.view(lora_B.shape[0], lora_B.shape[1], lora_A.shape[2])
    merged = torch.empty(by_group.shape, dtype=dtype, device=by_group.device)
    # a run's wide copy of its weight and the wide sum
    wide = torch.promote_types(dtype, torch.float32)
    groups_per_run = max(1, max_bytes // (2 * by_group[0].numel() * wide.itemsize))
    for start in range(0, by_group.shape[0], groups_per_run):
        run = slice(start, start + groups_per_run)
        merged[run] = merge_lora(by_group[run].to(dtype), lora_A[run], lora_B[run], scaling)
    return merged.view(weight.shape)
