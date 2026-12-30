"""MAGI-2 checkpoint config parsing for both released HuggingFace and flat dummy schemas."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import json

import pytest
import torch
from accelerate import init_empty_weights

from miles.backends.fsdp_utils.models.native.magi2 import loading, modeling


def _write_config(tmp_path, config: dict):
    folder = tmp_path / "transformer"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config))
    return tmp_path


def test_load_component_accepts_released_hf_config_schema(tmp_path):
    """The released sand-ai/MAGI-2 config.json maps cleanly onto Magi2Transformer's defaults."""
    released_hf_config = {
        "num_layers": 40,
        "hidden_size": 6144,
        "head_dim": 128,
        "num_heads_q": 64,
        "num_heads_kv": 8,
        "video_in_channels": 48,
        "audio_in_channels": 64,
        "text_in_channels": 5120,
        "intermediate_size": 16384,
        "mm_layers": [0, 1, 38, 39],
        "use_multimodal_rope": True,
        "mhc_config": {"num_stream": 4},
        "moe_config": {
            "num_experts": 256,
            "top_k": 8,
            "route_scale": 5.16,
            "num_heads": 16,
            "moe_layers": list(range(2, 38)),
            "expert_intermediate_size": 2048,
            "shared_expert_intermediate_size": 2048,
            "modality_specific_expert_intermediate_size": 2048,
            "split_merge_intermediate_size": 8192,
        },
    }
    ckpt = _write_config(tmp_path, released_hf_config)
    from_hf = loading.load_component(
        "transformer", checkpoint_path=str(ckpt), master_dtype=torch.bfloat16, materialize_weights=False
    )
    with init_empty_weights(include_buffers=False):
        default_model = modeling.Magi2Transformer()

    assert {k: v.shape for k, v in from_hf.state_dict().items()} == {
        k: v.shape for k, v in default_model.state_dict().items()
    }


def test_load_component_maps_non_default_hf_and_flat_configs(tmp_path):
    """Non-default HF fields override Magi2Transformer defaults, and flat kwargs still pass through."""
    hf_small = {
        "num_layers": 2,
        "hidden_size": 64,
        "head_dim": 16,
        "num_heads_q": 8,
        "num_heads_kv": 4,
        "video_in_channels": 12,
        "audio_in_channels": 16,
        "text_in_channels": 24,
        "intermediate_size": 48,
        "mm_layers": [0],
        "use_multimodal_rope": True,
        "mhc_config": {"num_stream": 2},
        "moe_config": {
            "num_experts": 4,
            "top_k": 2,
            "route_scale": 3.5,
            "num_heads": 4,
            "moe_layers": [1],
            "expert_intermediate_size": 12,
            "shared_expert_intermediate_size": 16,
            "modality_specific_expert_intermediate_size": 16,
            "split_merge_intermediate_size": 32,
        },
    }
    flat_small = {
        "num_layers": 2,
        "hidden_size": 64,
        "head_dim": 16,
        "num_heads": 8,
        "num_kv_heads": 4,
        "video_channels": 12,
        "audio_channels": 16,
        "text_channels": 24,
        "intermediate_size": 48,
        "modality_layers": [0],
        "num_streams": 2,
        "moe_layers": [1],
        "moe_dim": 32,
        "num_moe_heads": 4,
        "experts_per_head": 4,
        "top_k": 2,
        "route_scale": 3.5,
        "expert_intermediate_size": 12,
        "shared_expert_intermediate_size": 16,
        "modality_expert_intermediate_size": 16,
    }
    hf_model = loading.load_component(
        "transformer",
        checkpoint_path=str(_write_config(tmp_path / "hf", hf_small)),
        master_dtype=torch.bfloat16,
        materialize_weights=False,
    )
    flat_model = loading.load_component(
        "transformer",
        checkpoint_path=str(_write_config(tmp_path / "flat", flat_small)),
        master_dtype=torch.bfloat16,
        materialize_weights=False,
    )
    assert {k: v.shape for k, v in hf_model.state_dict().items()} == {
        k: v.shape for k, v in flat_model.state_dict().items()
    }
    assert hf_model.num_streams == 2
    assert hf_model.num_kv_heads == 4


def test_load_component_rejects_disabled_multimodal_rope(tmp_path):
    ckpt = _write_config(tmp_path, {"num_heads_q": 8, "use_multimodal_rope": False})
    with pytest.raises(ValueError, match="use_multimodal_rope=True"):
        loading.load_component(
            "transformer", checkpoint_path=str(ckpt), master_dtype=torch.bfloat16, materialize_weights=False
        )
