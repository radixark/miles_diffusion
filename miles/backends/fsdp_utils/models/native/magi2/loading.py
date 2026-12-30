"""MAGI-2 checkpoint loading: a folder of safetensors files with their index, every tensor whole."""

from __future__ import annotations

import fnmatch
import json
import re
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file

from .modeling import Magi2Transformer
from .parallel_plan import FSDP_PARALLEL_PLAN

# The released config.json, an entry of mhc_config or moe_config under its section's name -> the Magi2Transformer
# argument it sets.
CONFIG_ARGUMENTS = {
    "num_layers": "num_layers",
    "hidden_size": "hidden_size",
    "head_dim": "head_dim",
    "num_heads_q": "num_heads",
    "num_heads_kv": "num_kv_heads",
    "intermediate_size": "intermediate_size",
    "mm_layers": "modality_layers",
    "video_in_channels": "video_channels",
    "audio_in_channels": "audio_channels",
    "text_in_channels": "text_channels",
    "mhc_config.num_stream": "num_streams",
    "moe_config.num_heads": "num_moe_heads",
    "moe_config.num_experts": "experts_per_head",
    "moe_config.top_k": "top_k",
    "moe_config.route_scale": "route_scale",
    "moe_config.moe_layers": "moe_layers",
    "moe_config.split_merge_intermediate_size": "moe_dim",
    "moe_config.expert_intermediate_size": "expert_intermediate_size",
    "moe_config.shared_expert_intermediate_size": "shared_expert_intermediate_size",
    "moe_config.modality_specific_expert_intermediate_size": "modality_expert_intermediate_size",
}


def transformer_arguments(config: dict) -> dict:
    """``Magi2Transformer``'s arguments of a ``config.json`` as the release writes it."""
    entries = {}
    for key, value in config.items():
        if isinstance(value, dict):
            entries.update({f"{key}.{inner}": inner_value for inner, inner_value in value.items()})
        else:
            entries[key] = value
    if entries.pop("use_multimodal_rope", True) is not True:
        raise ValueError("MAGI-2's transformer has the multimodal rope alone; config.json turns it off")
    if unknown := sorted(set(entries) - set(CONFIG_ARGUMENTS)):
        raise ValueError(f"config.json sets {unknown}, which MAGI-2's transformer does not take")
    return {CONFIG_ARGUMENTS[key]: value for key, value in entries.items()}


def checkpoint_name(name: str) -> str:
    """A model tensor's name in the checkpoint, which keeps the experts' weights next to their router, as tensors of
    their own: ``...moe_mlp.experts.W_down.weight`` is ``...moe_mlp.W_down`` there."""
    return re.sub(r"\.moe_mlp\.experts\.(W_gate_up|W_down)\.weight$", r".moe_mlp.\1", name)


def safetensors_files(component: str, *, checkpoint_path: str) -> list[Path] | None:
    folder = Path(checkpoint_path) / component
    index = folder / "model.safetensors.index.json"
    if not index.is_file():
        return None
    files = [folder / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
    return files if all(file.is_file() for file in files) else None


def tensor_dtype(name: str, master_dtype: torch.dtype) -> torch.dtype:
    fp32 = any(fnmatch.fnmatchcase(name, pattern) for pattern in FSDP_PARALLEL_PLAN.param_dtype_patterns)
    return torch.float32 if fp32 else master_dtype


def load_component(
    component: str,
    *,
    checkpoint_path: str,
    master_dtype: torch.dtype,
    materialize_weights: bool,
) -> Magi2Transformer:
    """The transformer of ``component``, with the checkpoint's weights or without any (parameters left on meta).

    A ``config.json`` in the folder, as the release writes it, gives its sizes; without one it has the released sizes.
    """
    config_file = Path(checkpoint_path) / component / "config.json"
    config = json.loads(config_file.read_text()) if config_file.is_file() else {}
    # No initialization: the weights come from the files, here or in the per-rank read.
    with init_empty_weights(include_buffers=False):
        model = Magi2Transformer(**transformer_arguments(config))
    if not materialize_weights:
        for name, parameter in model.named_parameters():
            parameter.data = parameter.data.to(tensor_dtype(name, master_dtype))
        return model
    files = safetensors_files(component, checkpoint_path=checkpoint_path)
    if files is None:
        raise FileNotFoundError(f"{config_file.parent} does not hold model.safetensors.index.json and all its files")
    model_names = {checkpoint_name(name): name for name in model.state_dict()}
    state = {}
    for file in files:
        for name, tensor in load_file(file).items():
            state[model_names[name]] = tensor.to(tensor_dtype(model_names[name], master_dtype))
    model.load_state_dict(state, strict=True, assign=True)
    return model
