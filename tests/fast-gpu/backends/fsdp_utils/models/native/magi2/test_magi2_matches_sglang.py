"""The native MAGI-2 gives sglang-diffusion's velocity bit for bit, on random weights."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, suite="stage-b-3-gpu-h200", labels=["fsdp"])

import inspect
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
import _dummy

from miles.backends.fsdp_utils.models.native.magi2 import attention, loading, modeling


@pytest.fixture(autouse=True)
def sglang_with_magi2():
    pytest.importorskip("sglang.multimodal_gen.runtime.models.dits.magi2_base")


@pytest.fixture
def deterministic_algorithms(monkeypatch):
    """sglang adds up a row's experts with ``index_add_``, which has one order on CUDA in this mode only."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


def test_released_sizes_are_sglangs():
    from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2BaseArchConfig

    parameters = inspect.signature(modeling.Magi2Transformer).parameters
    sizes = {name: parameter.default for name, parameter in parameters.items()}
    released = Magi2BaseArchConfig()
    assert _dummy.sglang_config(sizes).arch_config == released
    # not in sglang_config
    assert (sizes["num_streams"], sizes["route_scale"]) == (released.num_stream, released.moe_route_scale)
    channels = (released.num_channels_latents, released.audio_in_channels)
    assert (sizes["video_channels"], sizes["audio_channels"]) == channels


def test_velocity_is_sglangs_bit_for_bit(tmp_path, deterministic_algorithms):
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import load_magi2_base_dit

    _dummy.save_checkpoint(tmp_path)
    inputs = _dummy.packed_inputs()
    engine = load_magi2_base_dit(
        component_path=str(tmp_path / "transformer"),
        config=_dummy.sglang_config(),
        device=torch.device("cuda"),
    )
    names = {"latents": "x", "num_valid": "valid"}
    engine_inputs = {names.get(name, name): x for name, x in inputs.items() if name != "text_index"}
    with torch.inference_mode():
        expected = engine(**engine_inputs)

    model = loading.load_component(
        "transformer", checkpoint_path=str(tmp_path), master_dtype=torch.bfloat16, materialize_weights=True
    ).cuda()
    attention.set_attention_backend(model, _dummy.ATTENTION_BACKEND)
    velocity = model(**inputs)
    assert velocity.requires_grad and expected.abs().sum() > 0
    assert torch.equal(velocity, expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
