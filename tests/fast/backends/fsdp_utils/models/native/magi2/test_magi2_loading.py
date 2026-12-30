"""MAGI-2's transformer from the config.json of its checkpoint folder, as the release writes it.

sand-ai/MAGI-2's config.json ──► transformer_arguments ──► every argument, at the transformer's released sizes
                             ──► load_component ───────► the released transformer, parameter for parameter
an entry the transformer does not take, or use_multimodal_rope false ──► refused
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import inspect
import json

import pytest
import torch
from accelerate import init_empty_weights

from miles.backends.fsdp_utils.models.native.magi2 import loading, modeling

# config.json of sand-ai/MAGI-2 at b2622a9d6c127c66ca73d28a73fdd7050f9e171c
RELEASED = {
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


def test_the_released_config_sets_every_argument_to_its_released_size():
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(modeling.Magi2Transformer.__init__).parameters.items()
        if name != "self"
    }
    arguments = loading.transformer_arguments(RELEASED)
    assert {name: tuple(value) if isinstance(value, list) else value for name, value in arguments.items()} == defaults


def test_load_component_builds_the_released_transformer_from_it(tmp_path):
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "config.json").write_text(json.dumps(RELEASED))
    model = loading.load_component(
        "base", checkpoint_path=str(tmp_path), master_dtype=torch.bfloat16, materialize_weights=False
    )
    with init_empty_weights():
        released = modeling.Magi2Transformer()
    shapes = {name: parameter.shape for name, parameter in model.named_parameters()}
    assert shapes == {name: parameter.shape for name, parameter in released.named_parameters()}


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(num_heads=64), "num_heads"),
        (dict(moe_config=RELEASED["moe_config"] | dict(num_shared_experts=1)), "moe_config.num_shared_experts"),
        (dict(use_multimodal_rope=False), "multimodal rope"),
    ],
)
def test_what_the_transformer_does_not_take_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        loading.transformer_arguments(RELEASED | change)
