"""GroupedLinear: each group's rows through its own weight, the groups held in one grouped matmul per kernel limit.

    rows sorted by group, a group may have none  --> the per-group linear, value for value
    more groups than one grouped matmul takes    --> split into calls, the same values
    an adapter on                                --> plus each group's own scaling * B @ A update
    the groups' rows one under the other         --> the same values as the stacked weight
    a layout name it does not know               --> ValueError
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import pytest
import torch

from miles.backends.fsdp_utils.models import grouped_linear
from miles.backends.fsdp_utils.models.grouped_linear import GroupedLinear
from miles.backends.fsdp_utils.models.native_lora import LoraWeight


def make_inputs(num_groups, *, in_features=8, out_features=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    rows_per_group = torch.randint(0, 4, (num_groups,), generator=generator)
    rows_per_group[0] = 0
    rows = torch.randn(int(rows_per_group.sum()), in_features, generator=generator)
    module = GroupedLinear(num_groups, in_features, out_features)
    with torch.no_grad():
        module.weight.normal_(generator=generator)
    return module, rows, rows_per_group


def per_group(rows, rows_per_group, weights):
    return torch.cat(
        [part @ weight.T for part, weight in zip(rows.split(rows_per_group.tolist()), weights, strict=True)]
    )


def test_each_group_goes_through_its_own_weight():
    module, rows, rows_per_group = make_inputs(5)
    torch.testing.assert_close(module(rows, rows_per_group), per_group(rows, rows_per_group, module.weight))


def test_more_groups_than_one_call_takes_split_into_calls(monkeypatch):
    module, rows, rows_per_group = make_inputs(7)
    whole = module(rows, rows_per_group)
    monkeypatch.setattr(grouped_linear, "MAX_GROUPS_PER_CALL", 3)
    assert torch.equal(module(rows, rows_per_group), whole)


def test_an_adapter_adds_each_groups_own_update(monkeypatch):
    module, rows, rows_per_group = make_inputs(5)
    generator = torch.Generator().manual_seed(1)
    module.lora_A = LoraWeight((5, 8, 8), dtype=torch.float32, device=torch.device("cpu"))
    module.lora_B = LoraWeight((5, 4, 8), dtype=torch.float32, device=torch.device("cpu"))
    with torch.no_grad():
        module.lora_A.weight.normal_(generator=generator)
        module.lora_B.weight.normal_(generator=generator)
    module.lora_scaling = 0.5
    merged = module.weight + 0.5 * module.lora_B.weight @ module.lora_A.weight
    out = module(rows, rows_per_group)
    torch.testing.assert_close(out, per_group(rows, rows_per_group, merged))
    monkeypatch.setattr(grouped_linear, "MAX_GROUPS_PER_CALL", 2)
    assert torch.equal(module(rows, rows_per_group), out)


def test_a_weight_with_the_groups_rows_one_under_the_other_computes_as_the_stacked_one():
    stacked, rows, rows_per_group = make_inputs(4)
    concatenated = GroupedLinear(4, 8, 4, layout="concatenated")
    assert concatenated.weight.shape == (16, 8)
    with torch.no_grad():
        concatenated.weight.copy_(stacked.weight.flatten(0, 1))
    assert torch.equal(concatenated(rows, rows_per_group), stacked(rows, rows_per_group))


def test_an_unknown_layout_is_refused():
    with pytest.raises(ValueError, match="unknown GroupedLinear layout 'concatentated'"):
        GroupedLinear(4, 8, 4, layout="concatentated")
