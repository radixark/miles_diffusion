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
    """Translate a released HuggingFace ``config.json`` into ``Magi2Transformer`` kwargs.

    Flat ``Magi2Transformer`` kwargs (such as those written by dummy test checkpoints) pass through unchanged.
    """
    if not raw or not any(key in raw for key in ("num_heads_q", "num_heads_kv", "moe_config", "mhc_config")):
        return raw
    if raw.get("use_multimodal_rope") is False:
        raise ValueError("Magi2Transformer requires use_multimodal_rope=True")

    moe = raw.get("moe_config") or {}
    mhc = raw.get("mhc_config") or {}
    key_map = (
        ("num_layers", raw, "num_layers"),
        ("hidden_size", raw, "hidden_size"),
        ("num_heads", raw, "num_heads_q"),
        ("num_kv_heads", raw, "num_heads_kv"),
        ("head_dim", raw, "head_dim"),
        ("num_streams", mhc, "num_stream"),
        ("intermediate_size", raw, "intermediate_size"),
        ("modality_layers", raw, "mm_layers"),
        ("moe_layers", moe, "moe_layers"),
        ("moe_dim", moe, "split_merge_intermediate_size"),
        ("num_moe_heads", moe, "num_heads"),
        ("experts_per_head", moe, "num_experts"),
        ("top_k", moe, "top_k"),
        ("route_scale", moe, "route_scale"),
        ("expert_intermediate_size", moe, "expert_intermediate_size"),
        ("shared_expert_intermediate_size", moe, "shared_expert_intermediate_size"),
        ("modality_expert_intermediate_size", moe, "modality_specific_expert_intermediate_size"),
        ("video_channels", raw, "video_in_channels"),
        ("audio_channels", raw, "audio_in_channels"),
        ("text_channels", raw, "text_in_channels"),
    )
    parsed = {}
    for target_key, source, source_key in key_map:
        if source_key in source:
            value = source[source_key]
            if target_key in ("modality_layers", "moe_layers"):
                value = tuple(value)
            parsed[target_key] = value
    return parsed


def load_component(
    component: str,
    *,
    checkpoint_path: str,
    master_dtype: torch.dtype,
    materialize_weights: bool,
) -> Magi2Transformer:
    """The transformer of ``component``, with the checkpoint's weights or without any (parameters left on meta).

    A ``config.json`` in the folder gives either the released HuggingFace schema or flat ``Magi2Transformer``
    arguments; without one it uses the released sizes.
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
