from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, suite="stage-b-5-gpu-h200", labels=["fsdp"])

import fnmatch
import importlib
import sys

import pytest
import torch

from miles.backends.fsdp_utils.model_backend import MilesModelBackend
from miles.backends.fsdp_utils.models.diffusers.installed_flash_attn import (
    INSTALLED_FLASH_ATTN,
    select_installed_flash_attn,
)
from miles.backends.fsdp_utils.models.native.h3 import modeling, parallel_plan

diffusers_h3 = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

# head dim 32: the smallest that flash-attn 4 compiles a kernel for
TINY = dict(
    num_attention_heads=2,
    attention_head_dim=32,
    hidden_size=24,
    num_layers=2,
    num_refiner_layers=1,
    ffn_dim=32,
    in_channels=24,
    audio_in_channels=32,
    patch_size=(1, 2, 2),
    text_dim=8,
    freq_dim=8,
    time_embed_hidden_dim=20,
    time_embed_dim=12,
    rope_freq_dim=2,
)


class _H3Config:
    model_package = "miles.backends.fsdp_utils.models.native.h3"


def _tiny_pair():
    """The Diffusers model and the native one with the same random weights, in the checkpoint's mixed precision."""
    torch.manual_seed(7)
    reference = diffusers_h3.MiniMaxH3Transformer3DModel(**TINY)
    for parameter in reference.parameters():
        torch.nn.init.normal_(parameter, std=0.5)
    native = modeling.H3Transformer(**TINY)
    native.load_state_dict(reference.state_dict(), strict=True)
    fp32_patterns = parallel_plan.FSDP_PARALLEL_PLAN.param_dtype_patterns
    for model in (reference, native):
        for name, parameter in model.named_parameters():
            is_fp32 = any(fnmatch.fnmatchcase(name, pattern) for pattern in fp32_patterns)
            parameter.data = parameter.data.to(torch.float32 if is_fp32 else torch.bfloat16)
    return reference.cuda(), native.cuda()


def _inputs():
    """One packed sequence of 5 video, 3 audio and 4 text rows at two times, the rows interleaved."""
    generator = torch.Generator().manual_seed(11)
    order = torch.randperm(12, generator=generator)
    video_indices, audio_indices, text_indices = order[:5], order[5:8], order[8:]
    token_tags = torch.empty(12, dtype=torch.long)
    token_tags[video_indices], token_tags[text_indices], token_tags[audio_indices] = 0, 1, 2
    inputs = dict(
        hidden_states=torch.randn(1, 5, 96, generator=generator).to(torch.bfloat16),
        audio_hidden_states=torch.randn(1, 3, 32, generator=generator).to(torch.bfloat16),
        encoder_hidden_states=torch.randn(1, 4, 8, generator=generator).to(torch.bfloat16),
        timestep=torch.tensor([0.3, 0.7]).to(torch.bfloat16),
        timestep_indices=torch.randint(2, (12,), generator=generator),
        token_tags=token_tags,
        position_ids=torch.randint(6, (12, 3), generator=generator).float(),
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
    )
    return {name: tensor.cuda() for name, tensor in inputs.items()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The installed flash-attn kernels run on CUDA only")
@pytest.mark.parametrize("attention_backend", ["_flash_3", "_flash_4"])
def test_on_an_installed_flash_kernel_the_package_is_the_diffusers_model(attention_backend):
    """Same outputs and gradients, bit for bit, as the Diffusers class on the same installed kernel. The modulation
    tables are the exception: their gradient is summed in float32 here (test_h3_modulation_gradient.py)."""
    reference, native = _tiny_pair()
    select_installed_flash_attn(reference, attention_backend, deterministic=True)
    backend = MilesModelBackend(_H3Config())
    backend.enable_deterministic_attention(attention_backend)
    backend.set_attention_backend(native, attention_backend)

    expected = reference(**_inputs(), return_dict=False)
    got = native(**_inputs())
    for name, want, have in zip(("video", "audio"), expected, got, strict=True):
        assert torch.equal(have, want), name
    sum(output.float().square().sum() for output in expected).backward()
    sum(output.float().square().sum() for output in got).backward()
    for (name, parameter), reference_parameter in zip(native.named_parameters(), reference.parameters(), strict=True):
        assert parameter.grad.float().abs().sum() > 0, name
        if not (name.startswith(("time_embedder.", "norm_out.linear.")) or ".adaln_proj." in name):
            assert torch.equal(parameter.grad, reference_parameter.grad), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The installed flash-attn kernels run on CUDA only")
@pytest.mark.parametrize("attention_backend", ["_flash_3", "_flash_4"])
@pytest.mark.parametrize("num_cached_blocks", [1, 2])
def test_a_cached_attention_output_gives_the_gradients_of_a_recomputed_one(
    attention_backend, num_cached_blocks, monkeypatch
):
    """Under gradient checkpointing the cache hands the kernel's backward the first pass's output in the place of a
    recomputed one: a package saving its tensors in another order than (q, k, v, out, lse) would get the wrong
    ones, and train on wrong gradients without a word."""
    _, native = _tiny_pair()
    backend = MilesModelBackend(_H3Config())
    backend.enable_deterministic_attention(attention_backend)
    backend.set_attention_backend(native, attention_backend)
    backend.enable_gradient_checkpointing(native)
    package = importlib.import_module(INSTALLED_FLASH_ATTN[attention_backend][0])
    flash_attn_func = package.flash_attn_func
    kernel_runs = []

    def counted_flash_attn_func(**kwargs):
        kernel_runs.append(kwargs["q"].shape)
        return flash_attn_func(**kwargs)

    monkeypatch.setattr(package, "flash_attn_func", counted_flash_attn_func)

    def outputs_gradients_and_kernel_runs():
        kernel_runs.clear()
        native.zero_grad()
        outputs = native(**_inputs())
        sum(output.float().square().sum() for output in outputs).backward()
        return outputs, [parameter.grad.clone() for parameter in native.parameters()], len(kernel_runs)

    expected_outputs, expected_gradients, recomputing_runs = outputs_gradients_and_kernel_runs()
    # per block the output of 12 rows on 2 heads of 32 bfloat16 channels, and its float32 log-sum-exp
    block_cache_nbytes = 12 * 2 * (32 * 2 + 4)
    backend.enable_attention_output_cache(native, max_nbytes=num_cached_blocks * block_cache_nbytes)
    outputs, gradients, caching_runs = outputs_gradients_and_kernel_runs()

    assert recomputing_runs - caching_runs == num_cached_blocks
    for name, want, have in zip(("video", "audio"), expected_outputs, outputs, strict=True):
        assert torch.equal(have, want), name
    for (name, _), want, have in zip(native.named_parameters(), expected_gradients, gradients, strict=True):
        assert have.float().abs().sum() > 0, name
        assert torch.equal(have, want), name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
