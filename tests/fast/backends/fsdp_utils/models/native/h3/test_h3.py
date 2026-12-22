"""Native MiniMax H3 package: its DiT is diffusers' MiniMaxH3Transformer3DModel written out for training.

    same config    ──► the same state dict, name by name in the same order and shape by shape, at the release's size
    same weights   ──► the same output and the same gradients, bit for bit: fp32 and the checkpoint's mixed precision,
                       fp32 and bf16 inputs, with and without gradient checkpointing, plain and under the H3 LoRA
                       (on CPU; on CUDA the bf16 modulation gradients differ on purpose: tests/fast-gpu/.../native/h3)
    a checkpoint   ──► loaded with the values and dtypes a Diffusers load gives; built without weights, the same
                       dtypes on meta; the files every rank reads are the Diffusers ones
    the package    ──► FSDP plan over its own block classes, an SP plan whose boundaries are modules of the
                       model (its numerics: tests/fast-gpu/.../native/h3); sharded attention runs the
                       selected kernel
    attention      ──► SDPA unless an installed flash kernel is selected: then every attention calls it, with
                       deterministic mode's flag (the real kernels: tests/fast-gpu/.../native/h3)
    output cache   ──► under gradient checkpointing a block whose attention output is cached runs its kernel once
                       instead of twice, to the same gradients (the real kernels: tests/fast-gpu/.../native/h3)
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

import fnmatch
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from accelerate import init_empty_weights
from peft import LoraConfig, get_peft_model

from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig
from miles.backends.fsdp_utils.model_loader import model_init_context
from miles.backends.fsdp_utils.models.diffusers.installed_flash_attn import INSTALLED_FLASH_ATTN
from miles.backends.fsdp_utils.models.native.h3 import modeling, parallel_plan
from miles.utils.misc import load_function

diffusers_h3 = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

# Every epsilon, the rotary base and the two time-embedding widths differ, so a value wired to the wrong place shows.
TINY = dict(
    num_attention_heads=2,
    attention_head_dim=16,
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
    rope_theta=77.0,
    norm_eps=1e-5,
    qk_norm_eps=2e-4,
    final_norm_eps=3e-3,
)


def _build_backend_from_h3_config():
    """The backend the trainer actor builds for H3, by the class path the family config names."""
    return load_function(H3TrainPipelineConfig.model_backend_path)(H3TrainPipelineConfig)


def _is_fp32(name):
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in parallel_plan.FSDP_PARALLEL_PLAN.param_dtype_patterns)


def _tiny_pair(master_dtype=torch.float32):
    """The Diffusers model with random weights and the native model holding the same ones, both in the layout of
    the release under ``master_dtype``: float32 input and output projections, the rest in the master dtype."""
    with torch.random.fork_rng():
        torch.manual_seed(7)
        reference = diffusers_h3.MiniMaxH3Transformer3DModel(**TINY)
        # The norms initialize to ones, which would hide a norm applied twice or not at all.
        for parameter in reference.parameters():
            torch.nn.init.normal_(parameter, std=0.5)
    native = modeling.H3Transformer(**TINY)
    native.load_state_dict(reference.state_dict(), strict=True)
    for model in (reference, native):
        for name, parameter in model.named_parameters():
            parameter.data = parameter.data.to(torch.float32 if _is_fp32(name) else master_dtype)
    return reference, native


def _inputs(dtype=torch.float32):
    """One packed sequence of 5 video, 3 audio and 4 text rows at two times, the rows interleaved."""
    generator = torch.Generator().manual_seed(11)
    order = torch.randperm(12, generator=generator)
    video_indices, audio_indices, text_indices = order[:5], order[5:8], order[8:]
    token_tags = torch.empty(12, dtype=torch.long)
    token_tags[video_indices], token_tags[text_indices], token_tags[audio_indices] = 0, 1, 2
    return dict(
        hidden_states=torch.randn(1, 5, 96, generator=generator).to(dtype),
        audio_hidden_states=torch.randn(1, 3, 32, generator=generator).to(dtype),
        encoder_hidden_states=torch.randn(1, 4, 8, generator=generator).to(dtype),
        timestep=torch.tensor([0.3, 0.7]).to(dtype),
        timestep_indices=torch.randint(2, (12,), generator=generator),
        token_tags=token_tags,
        position_ids=torch.randint(6, (12, 3), generator=generator).float(),
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
    )


def _assert_same_function(reference, native, inputs):
    """Same outputs, and the same gradient on every trainable parameter, in the same parameter order."""
    expected = reference(**inputs, return_dict=False)
    got = native(**inputs)
    for name, want, have in zip(("video", "audio"), expected, got, strict=True):
        assert have.dtype == want.dtype and torch.equal(have, want), name
    sum(output.float().square().sum() for output in expected).backward()
    sum(output.float().square().sum() for output in got).backward()
    trained = [(name, parameter) for name, parameter in native.named_parameters() if parameter.requires_grad]
    reference_trained = [(name, p) for name, p in reference.named_parameters() if p.requires_grad]
    assert [name for name, _ in trained] == [name for name, _ in reference_trained] != []
    for (name, parameter), (_, reference_parameter) in zip(trained, reference_trained, strict=True):
        assert torch.equal(parameter.grad, reference_parameter.grad), name
        assert parameter.grad.float().abs().sum() > 0, name


def test_the_state_dict_is_the_diffusers_models_at_the_release_size():
    with init_empty_weights(include_buffers=True):
        reference = diffusers_h3.MiniMaxH3Transformer3DModel()
        native = modeling.H3Transformer()

    def layout(model):
        return [(name, tuple(tensor.shape)) for name, tensor in model.state_dict().items()]

    # In order too: the optimizer, gradient clipping and a seeded LoRA init all walk the parameters in it.
    assert layout(native) == layout(reference)
    assert sum(parameter.numel() for parameter in native.parameters()) > 30e9


@pytest.mark.parametrize("gradient_checkpointing", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("master_dtype", [torch.float32, torch.bfloat16])
def test_output_and_gradients_equal_the_diffusers_models(master_dtype, input_dtype, gradient_checkpointing):
    reference, native = _tiny_pair(master_dtype)
    if gradient_checkpointing:
        reference.enable_gradient_checkpointing()
        modeling.enable_gradient_checkpointing(native)
        assert native.gradient_checkpointing and native.token_refiner.gradient_checkpointing

    _assert_same_function(reference, native, _inputs(input_dtype))


def test_the_h3_lora_trains_the_same_adapters_to_the_same_gradients():
    """Every H3 recipe in CI trains LoRA: the same seed has to give both models the same adapters."""
    pair = _tiny_pair(torch.bfloat16)
    adapted = []
    for model in pair:
        torch.manual_seed(3)
        config = LoraConfig(r=4, lora_alpha=8, target_modules=list(H3TrainPipelineConfig.lora_target_modules))
        adapted.append(get_peft_model(model, config, autocast_adapter_dtype=False))
        # A fresh adapter's B is zero, which would leave A without a gradient to compare.
        for name, parameter in adapted[-1].named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(parameter, std=0.1)
    reference, native = adapted

    assert [name for name, _ in native.named_parameters()] == [name for name, _ in reference.named_parameters()]
    for (name, parameter), (_, reference_parameter) in zip(
        native.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert torch.equal(parameter, reference_parameter), name
    _assert_same_function(reference, native, _inputs(torch.bfloat16))


@pytest.mark.parametrize("master_dtype", [torch.float32, torch.bfloat16])
def test_a_checkpoint_loads_as_a_diffusers_load_does(tmp_path, master_dtype):
    # Saved as the release is: bfloat16 blocks next to float32 projections.
    reference, _ = _tiny_pair(torch.bfloat16)
    reference.save_pretrained(tmp_path / "transformer")
    expected = diffusers_h3.MiniMaxH3Transformer3DModel.from_pretrained(
        tmp_path, subfolder="transformer", torch_dtype=master_dtype
    )

    backend = _build_backend_from_h3_config()
    with model_init_context(materialize_weights=True):
        loaded = backend.load_component(
            "transformer", checkpoint_path=str(tmp_path), master_dtype=master_dtype, materialize_weights=True
        )
    with model_init_context(materialize_weights=False):
        empty = backend.load_component(
            "transformer", checkpoint_path=str(tmp_path), master_dtype=master_dtype, materialize_weights=False
        )

    def tensors(model):
        # Buffers too: the rotary frequencies are no part of the state dict and stay float32 under any master.
        return {**dict(model.named_parameters()), **dict(model.named_buffers())}

    want = tensors(expected)
    assert list(tensors(loaded)) == list(want)
    for name, tensor in tensors(loaded).items():
        assert tensor.dtype == want[name].dtype and torch.equal(tensor, want[name]), name
    # Without weights every parameter is on meta with the dtype the per-rank read casts the file values into.
    assert all(parameter.is_meta for parameter in empty.parameters())
    assert {name: tensor.dtype for name, tensor in tensors(empty).items()} == {
        name: tensor.dtype for name, tensor in want.items()
    }
    assert {parameter.dtype for parameter in expected.parameters()} == {torch.float32, master_dtype}
    assert backend.safetensors_files("transformer", checkpoint_path=str(tmp_path)) == [
        tmp_path / "transformer" / "diffusion_pytorch_model.safetensors"
    ]


def test_package_plans_and_attention_backend():
    backend = _build_backend_from_h3_config()
    _, native = _tiny_pair()

    plan = backend.fsdp_parallel_plan(native)
    wrapped = {type(module).__name__ for module in native.modules()} & set(plan.no_split_modules)
    assert wrapped == set(plan.no_split_modules)
    # One boundary per block, none of them a wildcard, and every path a module of the model.
    plan = backend.sequence_parallel_plan(native)
    assert plan.num_attention_heads == TINY["num_attention_heads"]
    assert sum(path.startswith("transformer_blocks.") for path in plan.boundaries) == TINY["num_layers"]
    for path in plan.boundaries:
        native.get_submodule(path)


def test_sequence_parallel_attention_runs_the_selected_kernel(monkeypatch):
    """Sharded attention goes through `usp_attention`; handed SDPA there, a selected flash kernel would be dropped
    under SP without a word."""
    received = []

    def usp_attention(query, key, value, ulysses_group, ring_group, local_attention_fn, ring_algorithm):
        received.append(local_attention_fn)
        return local_attention_fn(query, key, value)

    def selected_kernel(query, key, value):
        return modeling.attend_with_sdpa(query, key, value)

    monkeypatch.setattr(modeling, "usp_attention", usp_attention)
    _, native = _tiny_pair()
    for block in native.transformer_blocks:
        block.attn.attend = selected_kernel
        block.attn.sequence_parallel_groups = (None, None)
    native(**_inputs())
    assert received == [selected_kernel] * TINY["num_layers"]


def test_a_selected_flash_kernel_runs_every_attention_with_the_deterministic_flag(monkeypatch):
    """A kernel selected but not called would train on SDPA without a word; one called without the flag would
    make a deterministic run irreproducible."""
    deterministic_flags = []

    def flash_attn_func(q, k, v, deterministic=False):
        deterministic_flags.append(deterministic)
        # flash-attn 4 returns (out, lse)
        return modeling.attend_with_sdpa(q, k, v), None

    monkeypatch.setitem(sys.modules, "flash_attn.cute", SimpleNamespace(flash_attn_func=flash_attn_func))
    backend = _build_backend_from_h3_config()
    reference, native = _tiny_pair()
    backend.enable_deterministic_attention("_flash_4")
    backend.set_attention_backend(native, "_flash_4")

    for want, have in zip(reference(**_inputs(), return_dict=False), native(**_inputs()), strict=True):
        assert torch.equal(have, want)
    num_attentions = sum(isinstance(module, modeling.Attention) for module in native.modules())
    assert deterministic_flags == [True] * num_attentions

    backend.set_attention_backend(native, "native")
    native(**_inputs())
    assert len(deterministic_flags) == num_attentions
    with pytest.raises(ValueError, match="not supported"):
        backend.set_attention_backend(native, "flash")


class _FakeFlashAttnFunc(torch.autograd.Function):
    """Softmax attention under flash-attn's autograd contract: it saves (q, k, v, out, lse), and its backward reads
    the saved output and log-sum-exp where SDPA's would compute them again."""

    @staticmethod
    def forward(ctx, q, k, v):
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(q.shape[-1])
        lse = scores.logsumexp(dim=-1)
        out = torch.einsum("bhqk,bkhd->bqhd", (scores - lse[..., None]).exp(), v)
        ctx.save_for_backward(q, k, v, out, lse)
        return out, lse

    @staticmethod
    def backward(ctx, grad_out, grad_lse):
        q, k, v, out, lse = ctx.saved_tensors
        scale = 1 / math.sqrt(q.shape[-1])
        probs = (torch.einsum("bqhd,bkhd->bhqk", q, k) * scale - lse[..., None]).exp()
        grad_probs = torch.einsum("bqhd,bkhd->bhqk", grad_out, v)
        grad_scores = probs * (grad_probs - (grad_out * out).sum(-1).transpose(1, 2)[..., None])
        return (
            torch.einsum("bhqk,bkhd->bqhd", grad_scores, k) * scale,
            torch.einsum("bhqk,bqhd->bkhd", grad_scores, q) * scale,
            torch.einsum("bhqk,bqhd->bkhd", probs, grad_out),
        )


def _stub_installed_flash_attn(monkeypatch, attention_backend):
    """Put ``_FakeFlashAttnFunc`` behind the package ``attention_backend`` names, with that package's way of
    returning the log-sum-exp; the list returned grows by one at every kernel run."""
    kernel_runs = []

    def flash_3_attn_func(q, k, v, return_attn_probs=False):
        kernel_runs.append(q.shape)
        out, lse = _FakeFlashAttnFunc.apply(q, k, v)
        return (out, lse) if return_attn_probs else out

    def flash_4_attn_func(q, k, v, return_lse=False):
        kernel_runs.append(q.shape)
        return _FakeFlashAttnFunc.apply(q, k, v)

    flash_attn_func = {"_flash_3": flash_3_attn_func, "_flash_4": flash_4_attn_func}[attention_backend]
    module_name = INSTALLED_FLASH_ATTN[attention_backend][0]
    monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(flash_attn_func=flash_attn_func))
    return kernel_runs


@pytest.mark.parametrize("attention_backend", ["_flash_3", "_flash_4"])
@pytest.mark.parametrize("num_cached_blocks", [0, 1, 2])
def test_a_cached_attention_output_spares_the_recomputation_its_kernel(
    attention_backend, num_cached_blocks, monkeypatch
):
    """Gradient checkpointing runs every attention kernel twice. A block whose output the budget has room for runs
    it once, and the backward gets the cached output in the place of the recomputed one; a block whose output does
    not fit recomputes it. A cache filled and not read back would hold its memory for nothing."""
    kernel_runs = _stub_installed_flash_attn(monkeypatch, attention_backend)
    backend = _build_backend_from_h3_config()
    _, native = _tiny_pair()
    backend.set_attention_backend(native, attention_backend)
    backend.enable_gradient_checkpointing(native)

    def outputs_gradients_and_kernel_runs():
        kernel_runs.clear()
        native.zero_grad()
        outputs = native(**_inputs())
        sum(output.float().square().sum() for output in outputs).backward()
        return outputs, [parameter.grad.clone() for parameter in native.parameters()], len(kernel_runs)

    expected_outputs, expected_gradients, recomputing_runs = outputs_gradients_and_kernel_runs()
    # per block the output of 12 rows on 2 heads of 16 float32 channels, and its float32 log-sum-exp
    block_cache_nbytes = 12 * 2 * (16 * 4 + 4)
    # one byte short of one more block
    backend.enable_attention_output_cache(native, max_nbytes=(num_cached_blocks + 1) * block_cache_nbytes - 1)
    outputs, gradients, caching_runs = outputs_gradients_and_kernel_runs()

    num_attentions = sum(isinstance(module, modeling.Attention) for module in native.modules())
    assert recomputing_runs == 2 * num_attentions
    assert recomputing_runs - caching_runs == num_cached_blocks
    for name, want, have in zip(("video", "audio"), expected_outputs, outputs, strict=True):
        assert torch.equal(have, want), name
    for (name, _), want, have in zip(native.named_parameters(), expected_gradients, gradients, strict=True):
        assert have.abs().sum() > 0, name
        assert torch.equal(have, want), name
