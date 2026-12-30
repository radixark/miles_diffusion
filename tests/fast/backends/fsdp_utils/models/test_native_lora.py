"""Merging a native LoRA a few adapters at a time gives the weight one merge of all of them gives, bit for bit.

    weight [8 adapters x out, in] ──► merged in chunks of 3, 3, 2 adapters  ══  merged at once
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import pytest
import torch
from torch import nn

from miles.backends.fsdp_utils.models import native_lora

NUM_ADAPTERS, OUT_FEATURES, IN_FEATURES, RANK = 8, 24, 16, 4
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))]


@pytest.mark.parametrize("device", DEVICES)
def test_chunked_merge_matches_one_merge(device, monkeypatch):
    torch.manual_seed(0)
    module = native_lora.Adapted()
    module.lora_scaling = 0.5
    module.lora_A_weight = nn.Parameter(torch.randn(NUM_ADAPTERS, RANK, IN_FEATURES, device=device))
    module.lora_B_weight = nn.Parameter(torch.randn(NUM_ADAPTERS, OUT_FEATURES, RANK, device=device))
    weight = torch.randn(NUM_ADAPTERS * OUT_FEATURES, IN_FEATURES, device=device).bfloat16()
    by_adapter = weight.view(NUM_ADAPTERS, OUT_FEATURES, IN_FEATURES)
    expected = native_lora.merge(by_adapter, module.lora_A_weight, module.lora_B_weight, module.lora_scaling)

    monkeypatch.setattr(native_lora, "_MERGE_CHUNK_NBYTES", 3 * OUT_FEATURES * IN_FEATURES * 4)
    merged = module.merged("weight", weight, lambda adapter: adapter)

    assert merged.shape == weight.shape
    assert torch.equal(merged.view_as(expected), expected)
