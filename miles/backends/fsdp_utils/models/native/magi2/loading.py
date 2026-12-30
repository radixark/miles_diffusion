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


def _parse_magi2_config(raw: dict) -> dict:
    """Map either the released HF config.json schema or flat Magi2Transformer kwargs."""
    if not raw or ("moe_config" not in raw and "num_heads_q" not in raw):
        return raw
    moe = raw.get("moe_config") or {}
    mhc = raw.get("mhc_config") or {}
    mapped = {
        "num_layers": raw.get("num_layers", 40),
        "hidden_size": raw.get("hidden_size", 6144),
        "num_heads": raw.get("num_heads_q", raw.get("num_heads", 64)),
        "num_kv_heads": raw.get("num_heads_kv", raw.get("num_kv_heads", 8)),
        "head_dim": raw.get("head_dim", 128),
        "num_streams": mhc.get("num_stream", raw.get("num_streams", 4)),
        "intermediate_size": raw.get("intermediate_size", 16384),
        "modality_layers": tuple(raw.get("mm_layers", (0, 1, 38, 39))),
        "moe_layers": tuple(moe.get("moe_layers", tuple(range(2, 38)))),
        "moe_dim": moe.get("split_merge_intermediate_size", 8192),
        "num_moe_heads": moe.get("num_heads", 16),
        "experts_per_head": moe.get("num_experts", 256),
        "top_k": moe.get("top_k", 8),
        "route_scale": moe.get("route_scale", 5.16),
        "expert_intermediate_size": moe.get("expert_intermediate_size", 2048),
        "shared_expert_intermediate_size": moe.get("shared_expert_intermediate_size", 2048),
        "modality_expert_intermediate_size": moe.get("modality_specific_expert_intermediate_size", 2048),
        "video_channels": raw.get("video_in_channels", 48),
        "audio_channels": raw.get("audio_in_channels", 64),
        "text_channels": raw.get("text_in_channels", 5120),
    }
    return mapped


def load_component(
    component: str,
    *,
    checkpoint_path: str,
    master_dtype: torch.dtype,
    materialize_weights: bool,
) -> Magi2Transformer:
    """The transformer of ``component``, with the checkpoint's weights or without any (parameters left on meta).

    A ``config.json`` in the folder gives ``Magi2Transformer``'s arguments; without one it has the released sizes.
    """
    config_file = Path(checkpoint_path) / component / "config.json"
    config = _parse_magi2_config(json.loads(config_file.read_text())) if config_file.is_file() else {}
    # No initialization: the weights come from the files, here or in the per-rank read.
    with init_empty_weights(include_buffers=False):
        model = Magi2Transformer(**config)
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
