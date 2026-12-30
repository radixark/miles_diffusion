"""The sum over a row's experts has one order on CUDA: ascending expert ids, one addition at a time."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, suite="stage-b-3-gpu-h200", labels=["fsdp"])

import sys

import pytest
import torch

from miles.backends.fsdp_utils.expert_parallel import StackedExperts, run_experts

NUM_ROWS, NUM_EXPERTS, TOP_K, DIM = 20000, 64, 8, 32


class _ScaleRows(StackedExperts):
    """Expert i multiplies its rows by i + 1, so that its output is known without running it."""

    def forward(self, rows, rows_per_expert):
        return rows * torch.arange(1, NUM_EXPERTS + 1, device=rows.device).repeat_interleave(rows_per_expert)[:, None]


def test_expert_sum_is_bitwise_reproducible():
    """``index_add`` gives another rounding in every run, so no other implementation could match a run bit for bit."""
    generator = torch.Generator("cuda").manual_seed(0)
    rows = torch.randn(NUM_ROWS, DIM, device="cuda", generator=generator)
    scores = torch.rand(NUM_ROWS, NUM_EXPERTS, device="cuda", generator=generator)
    weights, expert_ids = scores.topk(TOP_K)

    ascending, order = expert_ids.sort(dim=1)
    expected = torch.zeros_like(rows)
    for turn in range(TOP_K):
        expected += rows * (ascending[:, turn, None] + 1) * weights.gather(1, order)[:, turn, None]
    for _ in range(3):
        assert torch.equal(run_experts(rows, expert_ids, weights, _ScaleRows(NUM_EXPERTS)), expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
