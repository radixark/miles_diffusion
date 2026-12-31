"""MAGI-2's SwiGLU kernel against the eager code it replaces on the GPU, forward and backward, bit for bit.

    bf16 [gate | up], past the clamps at +-7 and on them ──► swiglu7 ──────────► output, input gradient
                                                       ──► eager float32 ────► the same bits
    a layer's expert rows, past 2**31 elements ──► its last rows, where a 32-bit index would have wrapped
"""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="stage-b-3-gpu-h200", labels=["fsdp"])

import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")


def eager_swiglu(gate_and_up):
    """modeling._swiglu's code for other devices and precisions."""
    gate, up = gate_and_up.to(torch.float32).chunk(2, dim=-1)
    gate = gate.clamp(max=7.0)
    return (gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7.0, 7.0) + 1)).to(torch.bfloat16)


def output_and_gradient(swiglu, gate_and_up, grad):
    gate_and_up = gate_and_up.detach().requires_grad_()
    out = swiglu(gate_and_up)
    out.backward(grad)
    return out, gate_and_up.grad


@pytest.mark.parametrize("rows, half", [(3, 5), (1000, 2048), (257, 16384)], ids=["odd", "expert", "dense"])
def test_the_kernel_is_the_eager_code_bit_for_bit(rows, half):
    from miles.backends.fsdp_utils.models.native.magi2.swiglu import swiglu7

    generator = torch.Generator("cuda").manual_seed(rows)
    gate_and_up = (6 * torch.randn(rows, 2 * half, device="cuda", generator=generator)).bfloat16()
    gate_and_up[:, :2] = 7.0
    gate_and_up[:, half : half + 2] = torch.tensor([-7.0, 7.0])
    grad = torch.randn(rows, half, device="cuda", generator=generator).bfloat16()

    out, gradient = output_and_gradient(swiglu7, gate_and_up, grad)
    expected, expected_gradient = output_and_gradient(eager_swiglu, gate_and_up, grad)
    assert torch.equal(out, expected)
    assert torch.equal(gradient, expected_gradient)


def test_rows_past_2_31_elements():
    from miles.backends.fsdp_utils.models.native.magi2.swiglu import swiglu7

    half = 2048
    rows = 2**31 // (2 * half) + 64
    generator = torch.Generator("cuda").manual_seed(0)
    gate_and_up = 6 * torch.randn(rows, 2 * half, device="cuda", dtype=torch.bfloat16, generator=generator)
    grad = torch.randn(rows, half, device="cuda", dtype=torch.bfloat16, generator=generator)

    out, gradient = output_and_gradient(swiglu7, gate_and_up, grad)
    last = slice(rows - 64, rows)
    expected, expected_gradient = output_and_gradient(eager_swiglu, gate_and_up[last], grad[last])
    assert torch.equal(out[last], expected)
    assert torch.equal(gradient[last], expected_gradient)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
