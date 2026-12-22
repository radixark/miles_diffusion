from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="stage-b-5-gpu-h200", labels=["fsdp"])

import copy
import sys

import pytest
import torch

from miles.backends.fsdp_utils.models.native.h3 import modeling

TINY = dict(
    num_attention_heads=2,
    attention_head_dim=16,
    hidden_size=32,
    num_layers=2,
    num_refiner_layers=1,
    ffn_dim=48,
    in_channels=24,
    audio_in_channels=32,
    patch_size=(1, 2, 2),
    text_dim=8,
    freq_dim=8,
    time_embed_hidden_dim=24,
    time_embed_dim=16,
    rope_freq_dim=2,
)
FP32_MODULES = ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out")
NUM_ROWS = 20_000


def _inputs(dtype):
    """One packed sequence at two times: half video rows, a quarter audio, the rest text, interleaved."""
    generator = torch.Generator().manual_seed(11)
    order = torch.randperm(NUM_ROWS, generator=generator)
    video_indices, audio_indices, text_indices = order[:10_000], order[10_000:15_000], order[15_000:]
    token_tags = torch.empty(NUM_ROWS, dtype=torch.long)
    token_tags[video_indices], token_tags[text_indices], token_tags[audio_indices] = 0, 1, 2
    inputs = dict(
        hidden_states=torch.randn(1, len(video_indices), 96, generator=generator).to(dtype),
        audio_hidden_states=torch.randn(1, len(audio_indices), 32, generator=generator).to(dtype),
        encoder_hidden_states=torch.randn(1, len(text_indices), 8, generator=generator).to(dtype),
        timestep=torch.tensor([0.3, 0.7]).to(dtype),
        timestep_indices=torch.randint(2, (NUM_ROWS,), generator=generator),
        token_tags=token_tags,
        position_ids=torch.randint(6, (NUM_ROWS, 3), generator=generator).float(),
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
    )
    return {name: tensor.cuda() for name, tensor in inputs.items()}


def _table_gradients(model, inputs):
    """The gradient of every modulation table: the rows of its projection's weight that produce it."""
    sum(output.float().square().mean() for output in model(**inputs)).backward()
    projections = {"norm_out": model.norm_out.linear.weight.grad.unflatten(0, (2, -1))}
    for index, block in enumerate(model.transformer_blocks):
        gradient = block.adaln_proj.linear.weight.grad.unflatten(0, (modeling.MODALITY_NUM, 6, -1))
        projections[f"block {index}"] = gradient.transpose(0, 1)
    return {
        f"{name}, table {index}": table.double()
        for name, tables in projections.items()
        for index, table in enumerate(tables)
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA: its bfloat16 index_add_ is what rounds")
def test_each_bf16_modulation_tables_gradient_is_the_float32_models():
    """Thousands of rows select each table row; summed in bfloat16, that table's gradient is off by 0.2 or more."""
    torch.manual_seed(7)
    model = modeling.H3Transformer(**TINY)
    for name, parameter in model.named_parameters():
        torch.nn.init.normal_(parameter, std=0.3)
        parameter.data = parameter.data.to(torch.float32 if name.startswith(FP32_MODULES) else torch.bfloat16)
    model.cuda()
    reference = copy.deepcopy(model).float()

    gradients = _table_gradients(model, _inputs(torch.bfloat16))
    for name, expected in _table_gradients(reference, _inputs(torch.float32)).items():
        distance = (gradients[name] - expected).norm() / expected.norm()
        # the forward's bfloat16 rounding moves a table by 6e-3; a lookup back on index_select moves its table by 0.23+
        assert distance < 0.1, f"{name}: {distance:.3f}"


@pytest.fixture
def deterministic_algorithms():
    """CUDA's float32 index_add_ sums in no fixed order otherwise: two runs of one form could round a gradient apart."""
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA: its bfloat16 index_add_ is what rounds")
@pytest.mark.parametrize("tables_require_grad", [True, False], ids=["trained tables", "frozen tables"])
def test_modulation_gives_the_bits_of_one_plus_scale_on_every_selected_row(
    tables_require_grad, deterministic_algorithms
):
    """The form diffusers writes, with each table gathered through float32, is the oracle: 1 + scale taken on the
    table, or a frozen table's rows selected without the float32 copy, must change no bit of the output or of a
    gradient."""
    generator = torch.Generator().manual_seed(3)
    # wider than 32: up to there the deterministic bfloat16 index_add_ sums as the float32 one does
    width = 64

    def bf16(*shape):
        return torch.randn(*shape, generator=generator).to(torch.bfloat16).cuda()

    hidden_states = bf16(1, NUM_ROWS, width).requires_grad_()
    scale, shift = (bf16(2 * modeling.MODALITY_NUM, width).requires_grad_(tables_require_grad) for _ in range(2))
    indices = torch.randint(2 * modeling.MODALITY_NUM, (NUM_ROWS,), generator=generator).cuda()
    grad_output = bf16(1, NUM_ROWS, width)

    def select_rows_through_float32(table):
        return table.float().index_select(0, indices).to(table.dtype)

    def output_and_gradients(modulate):
        leaves = [hidden_states, scale, shift] if tables_require_grad else [hidden_states]
        output = modulate()
        return [output.detach(), *torch.autograd.grad(output, leaves, grad_output)]

    expected = output_and_gradients(
        lambda: hidden_states * (1.0 + select_rows_through_float32(scale)) + select_rows_through_float32(shift)
    )
    got = output_and_gradients(lambda: modeling._modulate(hidden_states, scale, shift, indices))

    names = ("output", "hidden states", "scale", "shift") if tables_require_grad else ("output", "hidden states")
    for name, want, have in zip(names, expected, got, strict=True):
        assert have.dtype == want.dtype == torch.bfloat16 and torch.equal(have, want), name
        assert have.float().abs().sum() > 0, name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
