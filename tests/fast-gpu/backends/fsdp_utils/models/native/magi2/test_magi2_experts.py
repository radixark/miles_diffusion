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

    hidden = _swiglu(torch.bmm(experts.W_gate_up.weight[expert_ids], rows[..., None])[..., 0])
    expected = torch.bmm(experts.W_down.weight[expert_ids], hidden[..., None])[..., 0]
    torch.testing.assert_close(out, expected, rtol=0, atol=0.05)
    for parameter in experts.parameters():
        assert torch.equal(parameter.grad.flatten(1).any(dim=1), rows_per_expert > 0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
