"""Check both the cached expert output and its input gradient against the eager path."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, suite="stage-b-5-gpu-h200", labels=["fsdp"])

import sys

import pytest
import torch
from torch.utils.checkpoint import checkpoint


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA grouped GEMMs")
def test_replay_frozen_experts():
    from miles.backends.fsdp_utils.models.native.magi2.frozen_experts import checkpoint_contexts, frozen_experts
    from miles.backends.fsdp_utils.models.native.magi2.modeling import _swiglu_experts

    rng = torch.Generator(device="cuda").manual_seed(1123)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    counts = torch.tensor([0, 16, 3, 128, 37, 0, 127, 201], device="cuda")
    rows = rand(512, 512).requires_grad_()
    gate_up = rand(8, 4096, 512) / 8
    down = rand(8, 512, 2048) / 16
    dy = rand(512, 512)

    expected = _swiglu_experts(rows, counts, gate_up, down, None)
    actual = checkpoint(
        frozen_experts, rows, gate_up, down, counts, use_reentrant=False, context_fn=checkpoint_contexts
    )
    assert torch.equal(actual, expected)
    (reference_grad,) = torch.autograd.grad(expected, rows, dy)
    (grad,) = torch.autograd.grad(actual, rows, dy)
    assert torch.equal(grad, reference_grad)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
