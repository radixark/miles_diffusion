"""MiniMax H3 checkpoint loading: the release's Diffusers-layout DiT folders, ``transformer`` and ``transformer_ref``."""

from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file

from miles.backends.fsdp_utils.model_backend import diffusers_weight_files

from .modeling import H3Transformer
from .parallel_plan import FSDP_PARALLEL_PLAN


def safetensors_files(component: str, *, checkpoint_path: str) -> list[Path] | None:
    return diffusers_weight_files(checkpoint_path, component)


def _dtype(name: str, master_dtype: torch.dtype) -> torch.dtype:
    """float32 for the parameters the checkpoint keeps float32, which the FSDP plan names; else the master dtype."""
    fp32 = any(fnmatch.fnmatchcase(name, pattern) for pattern in FSDP_PARALLEL_PLAN.param_dtype_patterns)
    return torch.float32 if fp32 else master_dtype


def load_component(
    component: str,
    *,
    checkpoint_path: str,
    master_dtype: torch.dtype,
    materialize_weights: bool,
) -> H3Transformer:
    """The DiT of ``component``, with the checkpoint's weights or without any (parameters left on meta).

    Either way every parameter has its final dtype, the one a Diffusers load of the folder gives it.
    """
    config_folder = checkpoint_path
    if not os.path.isdir(checkpoint_path):
        from huggingface_hub import snapshot_download

        config_folder = snapshot_download(checkpoint_path, allow_patterns=[f"{component}/config.json"])
    config = json.loads((Path(config_folder) / component / "config.json").read_text())
    # No initialization: the weights come from the files, here or in the per-rank read.
    with init_empty_weights(include_buffers=False):
        model = H3Transformer(**{key: value for key, value in config.items() if not key.startswith("_")})
    if not materialize_weights:
        for name, parameter in model.named_parameters():
            parameter.data = parameter.data.to(_dtype(name, master_dtype))
        return model
    state = {}
    # Cast shard by shard, so the file's own tensors are not all held next to their casts.
    for file in safetensors_files(component, checkpoint_path=checkpoint_path):
        for name, tensor in load_file(file).items():
            state[name] = tensor.to(_dtype(name, master_dtype))
    model.load_state_dict(state, strict=True, assign=True)
    return model
