"""Attention with sinks on the installed flash-attn kernels, forward and gradients, against a float64 softmax."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, suite="stage-b-3-gpu-h200", labels=["fsdp"])

import sys

import pytest
import torch

from miles.backends.fsdp_utils.models.sink_attention import select_sink_attention

NUM_QUERIES, NUM_KEYS, HEADS, KV_HEADS, HEAD_DIM = 900, 1500, 16, 2, 128


def _attend_in_float64(query, key, value, sinks):
    key, value = (x.repeat_interleave(HEADS // KV_HEADS, dim=2) for x in (key, value))
    logits = torch.einsum("bqhd,bkhd->bhqk", query, key) * HEAD_DIM**-0.5
    sink_logits = sinks[None, :, None, None].expand(*logits.shape[:3], 1)
    probabilities = torch.cat([logits, sink_logits], dim=-1).softmax(dim=-1)[..., :-1]
    return torch.einsum("bhqk,bkhd->bqhd", probabilities, value)


def _run(attend, inputs, cotangent):
    inputs = [x.clone().requires_grad_() for x in inputs]
    out = attend(*inputs)
    (out.to(cotangent.dtype) * cotangent).sum().backward()
    return [out.detach(), *(x.grad for x in inputs)]


@pytest.mark.parametrize("backend", ["_flash_3", "_flash_4"])
def test_sink_attention_and_its_gradients(backend):
    """flash-attn 3 alone drops part of the query and key gradients (6 % here) without an error."""
    torch.manual_seed(0)
    query = 1.5 * torch.randn(1, NUM_QUERIES, HEADS, HEAD_DIM, device="cuda")
    key, value = (torch.randn(1, NUM_KEYS, KV_HEADS, HEAD_DIM, device="cuda") for _ in range(2))
    inputs = [query.bfloat16(), (1.5 * key).bfloat16(), value.bfloat16()]
    # from sinks that take almost nothing to sinks that take almost all of the softmax
    inputs.append(torch.linspace(4, 11, HEADS, device="cuda"))
    # correlated with the output's own direction, or the sinks' part of the gradient would average out
    cotangent = torch.randn_like(query) * (1 + 0.3 * query)

    actual = _run(select_sink_attention(backend), inputs, cotangent)
    expected = _run(_attend_in_float64, [x.double() for x in inputs], cotangent.double())
    for what, a, e in zip(("output", "query", "key", "value", "sinks"), actual, expected, strict=True):
        error = ((a.double() - e).norm() / e.norm()).item()
        assert error < 0.01, f"{backend} {what}: relative error {error:.1e}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
