from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="stage-b-5-gpu-h200", labels=["fsdp"])

import sys

import pytest
import torch

from miles.backends.fsdp_utils.models.h3 import modeling


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA: its bfloat16 index_add_ is what rounds")
def test_a_bf16_modulation_tables_gradient_is_the_sum_over_the_rows_that_select_it():
    generator = torch.Generator(device="cuda").manual_seed(0)
    num_rows, width = 40_000, 64
    table = torch.randn(4, width, device="cuda", generator=generator).to(torch.bfloat16).requires_grad_()
    indices = torch.randint(4, (num_rows,), device="cuda", generator=generator)
    # a shared component: the sum then outgrows its terms, which is where bfloat16 stops adding them
    row_gradients = (
        torch.randn(num_rows, width, device="cuda", generator=generator)
        + 0.3 * torch.randn(1, width, device="cuda", generator=generator)
    ).to(torch.bfloat16)

    selected = modeling._select_rows(table, indices)
    assert torch.equal(selected, table.index_select(0, indices))
    selected.backward(row_gradients)

    exact = torch.zeros(4, width, device="cuda", dtype=torch.float64).index_add_(0, indices, row_gradients.double())
    relative_error = (table.grad.double() - exact).norm() / exact.norm()
    # rounding the sum to bfloat16 costs 2e-3; summed in bfloat16, as plain index_select does, it is off by 0.77
    assert relative_error < 1e-2, relative_error


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
