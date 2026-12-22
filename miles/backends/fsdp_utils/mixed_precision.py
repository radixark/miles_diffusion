"""Compile root-relative precision rules for module-relative FSDP policies.

The public rules always use FQNs from the model root, while each
``MixedPrecisionPolicy`` resolves its map from the modules passed to that
``fully_shard`` call:

    root rule: "blocks.0.norm.weight"
                         |
                         v
    model root ----- compile_param_dtype_maps -----+
                                                    |
                         +--------------------------+------------------+
                         |                                             |
                         v                                             v
    fully_shard(model.blocks[0])                    fully_shard(model)
    {"norm.weight": fp32}                           {"root_scale": fp32}

Two passes. Pass 1 expands the patterns against root FQNs into one dtype per
matched parameter. Pass 2 walks the wraps in fully_shard call order, claiming
parameters first-wrap-wins — the same visited-set rule FSDP2 itself applies —
and re-keys each override to the FQN local to its owning wrap; parameters no
wrap claims land in ``root_map`` under their root FQN.

Pass 1 also tells ``store_frozen_params_in_forward_dtype`` which dtype a frozen
parameter's forward reads, so that it can be stored in it.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn


_SUPPORTED_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def parse_dtype_from_str(dtype_name: str) -> torch.dtype:
    try:
        return _SUPPORTED_DTYPES[dtype_name]
    except KeyError as error:
        raise ValueError(f"Unsupported dtype {dtype_name!r}") from error


@dataclass(frozen=True)
class CompiledParamDtypeMaps:
    wrap_maps: list[dict[str, torch.dtype]]  # parallel to the wraps argument
    root_map: dict[str, torch.dtype]
    override_count: int
    override_numel: int


def resolve_param_dtype_overrides(
    model: nn.Module, root_fqn_patterns: Mapping[str, str]
) -> dict[nn.Parameter, torch.dtype]:
    """The forward dtype of each parameter a pattern matches; the others run in the group default.

    Patterns apply in declaration order and a later pattern overrides an earlier one, so a narrow
    rule can carve a parameter back out of a broad one.
    """
    assigned_dtypes: dict[nn.Parameter, torch.dtype] = {}
    for pattern, dtype_name in root_fqn_patterns.items():
        dtype = parse_dtype_from_str(dtype_name)
        matched = False
        for fqn, param in model.named_parameters(remove_duplicate=False):
            if fnmatch.fnmatchcase(fqn, pattern):
                matched = True
                assigned_dtypes[param] = dtype
        if not matched:
            raise ValueError(f"FSDP parameter dtype pattern {pattern!r} did not match any parameter")
    return assigned_dtypes


def store_frozen_params_in_forward_dtype(
    model: nn.Module, root_fqn_patterns: Mapping[str, str], default_dtype: torch.dtype
) -> None:
    """Cast each frozen parameter once to the dtype FSDP casts it to at every all-gather.

    No optimizer step ever reads a frozen parameter in its master dtype, so the forward gets the same
    values from half the memory (fp32 master, bf16 forward) and without the cast. Trainable parameters
    keep the master dtype.
    """
    forward_dtype_by_param = resolve_param_dtype_overrides(model, root_fqn_patterns)
    for param in model.parameters():
        if not param.requires_grad:
            param.data = param.data.to(forward_dtype_by_param.get(param, default_dtype))


def compile_param_dtype_maps(
    model: nn.Module,
    wraps: Sequence[nn.Module | Sequence[nn.Module]],
    root_fqn_patterns: Mapping[str, str],
    default_dtype: torch.dtype,
) -> CompiledParamDtypeMaps:
    """Each entry of ``wraps`` is one child ``fully_shard`` call, in call order — a single module or,
    like ``fully_shard`` itself, a list of modules grouped into one wrap.

    Within one wrap the runtime map is keyed by wrap-local FQN, so two member modules may share a
    local FQN only when they agree on its dtype.
    """
    # An assignment equal to the group default compiles to nothing (this is also what a carve-out is).
    assigned_dtypes = {
        param: dtype
        for param, dtype in resolve_param_dtype_overrides(model, root_fqn_patterns).items()
        if dtype != default_dtype
    }

    claimed: set[nn.Parameter] = set()
    wrap_maps: list[dict[str, torch.dtype]] = []
    for wrap in wraps:
        # The runtime map is keyed by wrap-local FQN, so "no override" (None) must collide too:
        # a mapped FQN would silently apply to every member module sharing that name.
        seen: dict[str, torch.dtype | None] = {}
        for module in (wrap,) if isinstance(wrap, nn.Module) else wrap:
            for local_fqn, param in module.named_parameters():
                if param in claimed:
                    continue
                claimed.add(param)
                dtype = assigned_dtypes.get(param)
                if local_fqn in seen and seen[local_fqn] != dtype:
                    raise ValueError(
                        f"two parameters in one fully_shard group share the local FQN {local_fqn!r} "
                        f"but want different dtypes ({seen[local_fqn]} vs {dtype}, None = no override); "
                        "not supported — the dtype map is keyed by local FQN, so they cannot be told apart"
                    )
                seen[local_fqn] = dtype
        wrap_maps.append({fqn: dtype for fqn, dtype in seen.items() if dtype is not None})

    root_fqns: dict[nn.Parameter, str] = {}
    for fqn, param in model.named_parameters(remove_duplicate=False):
        root_fqns.setdefault(param, fqn)
    root_map = {root_fqns[param]: dtype for param, dtype in assigned_dtypes.items() if param not in claimed}
    return CompiledParamDtypeMaps(
        wrap_maps,
        root_map,
        len(assigned_dtypes),
        sum(param.numel() for param in assigned_dtypes),
    )


__all__ = [
    "CompiledParamDtypeMaps",
    "compile_param_dtype_maps",
    "parse_dtype_from_str",
    "resolve_param_dtype_overrides",
    "store_frozen_params_in_forward_dtype",
]
