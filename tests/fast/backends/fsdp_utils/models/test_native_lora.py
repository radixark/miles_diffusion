"""Native LoRA on nn.Linear and GroupedLinear: PEFT's interface, added before sharding, valued after, unmerged forward.

    get_native_lora_model  LoraConfig targets matched as PEFT matches them --> nn.Linear becomes LoraLinear in place,
                           GroupedLinear gets stacked adapters, both named <m>.lora_A.weight as in PEFT's saved
                           adapters; a regex target too; the base freezes; the model becomes a subclass with
                           PeftModel's disable_adapter and print_trainable_parameters; a target matching nothing,
                           another module type, or a GroupedLinear rank its kernel cannot stride raises
    lora_config_from_args  --lora-init-weights as PEFT spells it, the family's targets when none are given
    init_adapters          lora_B zero, lora_A drawn from its name and the seed at PEFT's scale; an init it cannot
                           draw raises
    forward                lora_B zero --> the base output, bit for bit; else the merged weights' output, gradients
                           reaching the adapters alone; disable_adapter --> the base, and back on after
    merged forward         bf16 weights, float32 adapters, under autocast --> the output of the weights the sync sends,
                           bit for bit
    unmerged weight sync   the merge rounds once from the weight's own dtype, whatever the forward dtype
    merge                  float32, rounded once, the same in any run of groups, in the layout the weight is stored
    weight sync            each adapted weight leaves merged under its own name, the adapters themselves never
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest
import torch
from peft import LoraConfig
from torch import nn

from miles.backends.fsdp_utils import hf_weight_iterator
from miles.backends.fsdp_utils.hf_weight_iterator import FSDPHfWeightIterator
from miles.backends.fsdp_utils.model_loader import lora_config_from_args
from miles.backends.fsdp_utils.models.grouped_linear import GroupedLinear
from miles.backends.fsdp_utils.models.native_lora import (
    LoraLinear,
    LoraWeight,
    NativeLoraModel,
    adapted_modules_by_weight_name,
    get_native_lora_model,
    init_adapters,
    merge_adapter_into_weight,
)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(32, 16)
        self.experts = GroupedLinear(3, 16, 8)
        self.norm = nn.LayerNorm(8)

    def forward(self, x, rows_per_group):
        return self.norm(self.experts(self.proj(x), rows_per_group))


def make_block(seed=0):
    torch.manual_seed(seed)
    block = Block()
    with torch.no_grad():
        block.experts.weight.normal_()
    return block


def lora_config(targets=("proj", "experts"), rank=8, init_lora_weights="gaussian"):
    return LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=list(targets), init_lora_weights=init_lora_weights)


def adapt(block, seed=0, **config):
    get_native_lora_model(block, lora_config(**config), dtype=torch.float32)
    init_adapters(block, seed=seed)
    return block


def merged(module, max_bytes=1 << 30):
    return merge_adapter_into_weight(
        module.weight,
        module.lora_A.weight,
        module.lora_B.weight,
        module.lora_scaling,
        dtype=module.weight.dtype,
        max_bytes=max_bytes,
    )


def inputs():
    return torch.randn(5, 32, generator=torch.Generator().manual_seed(1)), torch.tensor([2, 0, 3])


def test_targets_get_adapters_named_lora_A_weight_and_the_base_freezes():
    block = make_block()
    proj, weight = block.proj, block.proj.weight
    assert get_native_lora_model(block, lora_config(), dtype=torch.float32) is block
    assert block.proj is proj and type(proj) is LoraLinear and proj.weight is weight
    shapes = {name: tuple(parameter.shape) for name, parameter in block.named_parameters() if parameter.requires_grad}
    assert shapes == {
        "proj.lora_A.weight": (8, 32),
        "proj.lora_B.weight": (16, 8),
        "experts.lora_A.weight": (3, 8, 16),
        "experts.lora_B.weight": (3, 8, 8),
    }
    assert proj.lora_scaling == block.experts.lora_scaling == 2.0
    assert set(adapted_modules_by_weight_name(block)) == {"proj.weight", "experts.weight"}


def test_the_model_becomes_a_subclass_with_peft_models_interface(capsys):
    block = get_native_lora_model(make_block(), lora_config(), dtype=torch.float32)
    assert isinstance(block, Block) and isinstance(block, NativeLoraModel) and block.lora_config.r == 8
    block.print_trainable_parameters()
    trainable = 8 * 32 + 16 * 8 + 3 * 8 * 16 + 3 * 8 * 8
    assert f"trainable params: {trainable:,d} ||" in capsys.readouterr().out


def test_a_target_matches_whole_name_parts_only():
    block = get_native_lora_model(make_block(), lora_config(["proj"]), dtype=torch.float32)
    assert set(adapted_modules_by_weight_name(block)) == {"proj.weight"}
    with pytest.raises(ValueError, match=r"\['oj'\] match no module"):
        get_native_lora_model(make_block(), lora_config(["proj", "oj"]), dtype=torch.float32)


def test_a_regex_target_adapts_the_modules_it_matches():
    """Adapters added during the walk are modules too; a regex matching them would raise."""
    config = LoraConfig(r=8, lora_alpha=8, target_modules=r".*(proj|experts)", init_lora_weights="gaussian")
    block = get_native_lora_model(make_block(), config, dtype=torch.float32)
    assert set(adapted_modules_by_weight_name(block)) == {"proj.weight", "experts.weight"}


@pytest.mark.parametrize("init_weights, init_lora_weights", [("gaussian", "gaussian"), ("kaiming-uniform", True)])
@pytest.mark.parametrize("targets", [None, ["proj"]])
def test_the_config_of_the_lora_flags(init_weights, init_lora_weights, targets):
    args = Namespace(lora_rank=8, lora_alpha=16, lora_target_modules=targets, lora_init_weights=init_weights)
    family = Namespace(lora_target_modules=["to_q"])
    config = lora_config_from_args(args, family)
    assert (config.r, config.lora_alpha, config.init_lora_weights) == (8, 16, init_lora_weights)
    assert config.target_modules == set(targets or ["to_q"])


def test_a_target_of_another_module_type_raises():
    with pytest.raises(TypeError, match="norm, a LayerNorm"):
        get_native_lora_model(make_block(), lora_config(["norm"]), dtype=torch.float32)


def test_a_grouped_linear_takes_a_rank_its_kernel_can_stride():
    with pytest.raises(ValueError, match="multiple of 8"):
        get_native_lora_model(make_block(), lora_config(["experts"], rank=4), dtype=torch.float32)


@pytest.mark.parametrize("init_lora_weights", ["gaussian", True])
def test_init_zeroes_lora_B_and_draws_lora_A_from_its_name_and_the_seed(init_lora_weights):
    blocks = [adapt(make_block(), seed, init_lora_weights=init_lora_weights) for seed in (0, 0, 1)]
    for block in blocks:
        assert not block.proj.lora_B.weight.any() and not block.experts.lora_B.weight.any()
    assert torch.equal(blocks[0].experts.lora_A.weight, blocks[1].experts.lora_A.weight)
    assert not torch.equal(blocks[0].experts.lora_A.weight, blocks[2].experts.lora_A.weight)


@pytest.mark.parametrize("init_lora_weights", ["gaussian", True])
def test_init_draws_lora_A_at_the_scale_peft_draws_it(init_lora_weights):
    """A swapped rank and in_features keeps every shape and moves the start of training by orders of magnitude."""
    model = nn.Sequential(nn.Linear(1024, 4))
    config = LoraConfig(r=16, lora_alpha=16, target_modules=["0"], init_lora_weights=init_lora_weights)
    get_native_lora_model(model, config, dtype=torch.float32)
    init_adapters(model, seed=0)
    lora_A = model[0].lora_A.weight
    if init_lora_weights == "gaussian":
        torch.testing.assert_close(lora_A.std().item(), 1 / 16, rtol=0.05, atol=0)
    else:
        assert 0.95 / 1024**0.5 < lora_A.abs().max() <= 1 / 1024**0.5


def test_init_rejects_what_it_cannot_draw():
    block = get_native_lora_model(make_block(), lora_config(["proj"], init_lora_weights="pissa"), dtype=torch.float32)
    with pytest.raises(ValueError, match="pissa"):
        init_adapters(block, seed=0)


def test_a_fresh_adapter_leaves_the_output_bit_for_bit():
    assert torch.equal(adapt(make_block())(*inputs()), make_block()(*inputs()))


def randomize_lora_B(block):
    with torch.no_grad():
        for name, parameter in block.named_parameters():
            if name.endswith("lora_B.weight"):
                parameter.normal_(generator=torch.Generator().manual_seed(2))


def test_the_forward_is_the_merged_weights_and_trains_the_adapters_alone():
    adapted = adapt(make_block())
    randomize_lora_B(adapted)
    merged_block = make_block()
    with torch.no_grad():
        merged_block.proj.weight.copy_(merged(adapted.proj))
        merged_block.experts.weight.copy_(merged(adapted.experts))
    out = adapted(*inputs())
    torch.testing.assert_close(out, merged_block(*inputs()))
    out.square().sum().backward()
    grads = {name for name, parameter in adapted.named_parameters() if parameter.grad is not None}
    assert grads == {"proj.lora_A.weight", "proj.lora_B.weight", "experts.lora_A.weight", "experts.lora_B.weight"}


def test_the_merged_forward_runs_on_the_weights_the_sync_sends(monkeypatch):
    """A merge in the forward that rounds otherwise than the sync's would train another model than the rollout runs."""
    monkeypatch.setattr(hf_weight_iterator, "gather_full_param", lambda param, async_op=False: param.detach())
    adapted = make_block().to(torch.bfloat16)
    get_native_lora_model(adapted, lora_config(), dtype=torch.float32, merged_forward=True)
    init_adapters(adapted, seed=0)
    randomize_lora_B(adapted)
    args = Namespace(update_weight_buffer_size=1 << 30, diffusion_forward_dtype="bf16")
    iterator = FSDPHfWeightIterator(args, adapted, diffusion_model_family=None)
    sent = dict(pair for unit in iterator._iter_hf_param_units() for pair in unit)
    synced = make_block().to(torch.bfloat16)
    synced.load_state_dict(sent)
    x, rows_per_group = inputs()
    # the trainer runs its forward under autocast
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = adapted(x.to(torch.bfloat16), rows_per_group)
    assert torch.equal(out, synced(x.to(torch.bfloat16), rows_per_group))
    out.float().square().sum().backward()
    grads = {name for name, parameter in adapted.named_parameters() if parameter.grad is not None}
    assert grads == {"proj.lora_A.weight", "proj.lora_B.weight", "experts.lora_A.weight", "experts.lora_B.weight"}


def test_disable_adapter_gives_the_base_and_turns_the_adapters_back_on():
    adapted = adapt(make_block())
    randomize_lora_B(adapted)
    out = adapted(*inputs())
    with adapted.disable_adapter():
        assert torch.equal(adapted(*inputs()), make_block()(*inputs()))
    assert torch.equal(adapted(*inputs()), out)


def test_a_merge_rounds_once_whatever_run_of_groups_it_takes():
    module = GroupedLinear(4, 8, 6).to(torch.bfloat16)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        module.weight.normal_(generator=generator)
    module.lora_A = LoraWeight((4, 8, 8), dtype=torch.float32, device=torch.device("cpu"))
    module.lora_B = LoraWeight((4, 6, 8), dtype=torch.float32, device=torch.device("cpu"))
    with torch.no_grad():
        module.lora_A.weight.normal_(generator=generator)
        module.lora_B.weight.normal_(generator=generator)
    module.lora_scaling = 0.5
    float32_merge = module.weight.float() + 0.5 * module.lora_B.weight @ module.lora_A.weight
    runs = [merged(module, max_bytes) for max_bytes in (1, 2 * 6 * 8 * 4 * 3, 1 << 30)]
    assert all(torch.equal(run, runs[0]) for run in runs)
    assert runs[0].dtype == torch.bfloat16
    torch.testing.assert_close(runs[0].float(), float32_merge, atol=0, rtol=2**-8)


def test_a_merge_keeps_the_layout_the_module_stores_its_weight_in():
    stacked, concatenated = GroupedLinear(3, 16, 8), GroupedLinear(3, 16, 8, layout="concatenated")
    with torch.no_grad():
        stacked.weight.normal_(generator=torch.Generator().manual_seed(0))
        concatenated.weight.copy_(stacked.weight.flatten(0, 1))
    for module in (stacked, concatenated):
        get_native_lora_model(nn.Sequential(module), lora_config(["0"]), dtype=torch.float32)
        assert module.lora_A.weight.shape == (3, 8, 16) and module.lora_B.weight.shape == (3, 8, 8)
        with torch.no_grad():
            module.lora_A.weight.normal_(generator=torch.Generator().manual_seed(1))
            module.lora_B.weight.normal_(generator=torch.Generator().manual_seed(2))
    assert merged(concatenated).shape == (24, 16)
    assert torch.equal(merged(concatenated), merged(stacked).flatten(0, 1))


def test_the_weight_sync_sends_each_adapted_weight_merged(monkeypatch):
    monkeypatch.setattr(hf_weight_iterator, "gather_full_param", lambda param, async_op=False: param.detach())
    block = adapt(make_block())
    randomize_lora_B(block)
    # an unmerged forward leaves the merge to the sync, from the float32 master
    args = Namespace(update_weight_buffer_size=1 << 30, diffusion_forward_dtype="bf16")
    sent = dict(
        pair
        for unit in FSDPHfWeightIterator(args, block, diffusion_model_family=None)._iter_hf_param_units()
        for pair in unit
    )
    assert set(sent) == {"proj.weight", "proj.bias", "experts.weight", "norm.weight", "norm.bias"}
    for name in ("proj", "experts"):
        module = getattr(block, name)
        assert sent[f"{name}.weight"].dtype == torch.float32
        assert torch.equal(sent[f"{name}.weight"], merged(module, max_bytes=1))
    assert torch.equal(sent["proj.bias"], block.proj.bias)
