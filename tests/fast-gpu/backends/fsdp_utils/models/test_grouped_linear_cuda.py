"""GroupedLinear on the CUDA kernel it runs in training: bf16 and the group limit.

    more groups than one torch._grouped_mm call takes --> split, the per-group values; the kernel refuses that many
"""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="stage-b-3-gpu-h200", labels=["fsdp"])

import sys

import pytest
import torch

from miles.backends.fsdp_utils.models.grouped_linear import MAX_GROUPS_PER_CALL, GroupedLinear

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")


def make_module(num_groups, in_features, out_features, seed=0):
    generator = torch.Generator("cuda").manual_seed(seed)
    module = GroupedLinear(num_groups, in_features, out_features).cuda()
    with torch.no_grad():
        module.weight.normal_(std=in_features**-0.5, generator=generator)
    return module.to(torch.bfloat16)


def per_group(rows, rows_per_group, module):
    weight = module.weight.float()
    parts = rows.float().split(rows_per_group.tolist())
    return torch.cat([part @ group_weight.T for part, group_weight in zip(parts, weight, strict=True)])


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
