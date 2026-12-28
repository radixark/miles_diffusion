"""GroupedLinear on the CUDA kernel it runs in training: bf16, an adapter, groups without rows, and the group limit.

    bf16, rank 8 or 16, empty groups first, middle, last --> the fp32 per-group linear plus update, forward and backward
    more groups than one torch._grouped_mm call takes --> split, the per-group values; the kernel refuses that many
"""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="stage-b-3-gpu-h200", labels=["fsdp"])

import sys

import pytest
import torch

from miles.backends.fsdp_utils.models.grouped_linear import MAX_GROUPS_PER_CALL, GroupedLinear
from miles.backends.fsdp_utils.models.native_lora import LoraWeight

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")


def make_module(num_groups, in_features, out_features, rank=None, seed=0):
    generator = torch.Generator("cuda").manual_seed(seed)
    module = GroupedLinear(num_groups, in_features, out_features).cuda()
    with torch.no_grad():
        module.weight.normal_(std=in_features**-0.5, generator=generator)
    if rank is not None:
        module.lora_A = LoraWeight((num_groups, rank, in_features), dtype=torch.float32, device=torch.device("cuda"))
        module.lora_B = LoraWeight((num_groups, out_features, rank), dtype=torch.float32, device=torch.device("cuda"))
        with torch.no_grad():
            module.lora_A.weight.normal_(generator=generator)
            module.lora_B.weight.normal_(generator=generator)
        module.lora_scaling = 0.25
    return module.to(torch.bfloat16)


def per_group(rows, rows_per_group, module):
    weight = module.weight.float()
    if module.lora_scaling is not None:
        weight = weight + module.lora_scaling * module.lora_B.weight.float() @ module.lora_A.weight.float()
    parts = rows.float().split(rows_per_group.tolist())
    return torch.cat([part @ group_weight.T for part, group_weight in zip(parts, weight, strict=True)])


def assert_close_in_bf16(actual, expected):
    # bf16 keeps 2**-8 of a value; over 500 random inputs these sums stayed within 1% of the largest one
    torch.testing.assert_close(actual, expected, atol=2e-2 * expected.abs().max().item(), rtol=0)


@pytest.mark.parametrize("rank", [8, 16])
def test_bf16_groups_with_an_adapter_and_empty_groups_match_the_fp32_per_group_linear(rank):
    module = make_module(5, 64, 32, rank)
    rows_per_group = torch.tensor([0, 7, 0, 9, 0], device="cuda")
    generator = torch.Generator("cuda").manual_seed(1)
    rows = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    reference_rows = rows.detach().clone().requires_grad_()
    out = module(rows, rows_per_group)
    expected = per_group(reference_rows, rows_per_group, module)
    assert_close_in_bf16(out.float(), expected)
    grad = torch.randn(expected.shape, device="cuda", generator=generator)
    out.backward(grad.to(out.dtype))
    expected.backward(grad)
    assert_close_in_bf16(rows.grad.float(), reference_rows.grad.float())
    assert module.lora_A.weight.grad is not None and module.lora_B.weight.grad is not None


def test_more_groups_than_one_kernel_call_takes_are_split():
    num_groups = 1500
    module = make_module(num_groups, 16, 8)
    generator = torch.Generator("cuda").manual_seed(1)
    rows_per_group = torch.randint(0, 3, (num_groups,), device="cuda", generator=generator)
    rows = torch.randn(int(rows_per_group.sum()), 16, device="cuda", dtype=torch.bfloat16, generator=generator)
    torch.testing.assert_close(
        module(rows, rows_per_group).float(), per_group(rows, rows_per_group, module), atol=2e-2, rtol=2e-2
    )
    with pytest.raises(RuntimeError, match="groups"):
        weights = module.weight[: MAX_GROUPS_PER_CALL + 1].transpose(1, 2)
        counts = rows_per_group[: MAX_GROUPS_PER_CALL + 1].cumsum(0).to(torch.int32)
        torch._grouped_mm(rows[: int(counts[-1])], weights, offs=counts)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
