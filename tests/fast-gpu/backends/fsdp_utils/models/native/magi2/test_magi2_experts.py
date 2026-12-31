"""All 4096 experts of a released MAGI-2 layer on one rank, against each row through its own expert."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="stage-b-3-gpu-h200", labels=["fsdp"])

import sys

import pytest
import torch

from miles.backends.fsdp_utils.models.native.magi2.modeling import Experts, _swiglu

NUM_EXPERTS, HEAD_DIM, INTERMEDIATE = 4096, 32, 64


def test_every_row_goes_through_its_own_expert():
    torch.manual_seed(0)
    experts = Experts(NUM_EXPERTS, HEAD_DIM, INTERMEDIATE).to("cuda", torch.bfloat16)
    for parameter in experts.parameters():
        torch.nn.init.normal_(parameter, std=HEAD_DIM**-0.5)
    rows_per_expert = torch.randint(0, 4, (NUM_EXPERTS,), device="cuda")
    expert_ids = torch.arange(NUM_EXPERTS, device="cuda").repeat_interleave(rows_per_expert)
    rows = torch.randn(len(expert_ids), HEAD_DIM, device="cuda", dtype=torch.bfloat16)

    out = experts(rows, rows_per_expert)
    out.float().square().sum().backward()

    hidden = _swiglu(torch.bmm(experts.W_gate_up[expert_ids], rows[..., None])[..., 0])
    expected = torch.bmm(experts.W_down[expert_ids], hidden[..., None])[..., 0]
    torch.testing.assert_close(out, expected, rtol=0, atol=0.05)
    for parameter in experts.parameters():
        assert torch.equal(parameter.grad.flatten(1).any(dim=1), rows_per_expert > 0)


def test_checkpoint_does_not_replay_retained_projection():
    from torch.utils.checkpoint import checkpoint

    from miles.backends.fsdp_utils.models.native.magi2.frozen_experts import checkpoint_contexts, retain_once

    layer = torch.nn.Linear(32, 16, device="cuda")
    x = torch.randn(24, 32, device="cuda", requires_grad=True)

    def step(x):
        return retain_once(layer, layer, x.sin()).square().sum()

    ref = step(x)
    grads = torch.autograd.grad(ref, (x, layer.weight, layer.bias))
    calls = []
    layer.register_forward_hook(lambda *_: calls.append(1))
    for _ in range(2):
        out = checkpoint(step, x, use_reentrant=False, context_fn=checkpoint_contexts)
        assert torch.equal(ref, out)
        for actual, expected in zip(torch.autograd.grad(out, (x, layer.weight, layer.bias)), grads, strict=True):
            assert torch.equal(actual, expected)
    assert len(calls) == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
