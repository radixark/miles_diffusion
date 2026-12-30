"""MAGI-2's train->rollout weight transform, and the checkpoint's names of the experts.

    the trainer's tensors, every expert ──► sglang-diffusion's names; its alternating gate and up rows; the router rows
                                            of every head; the checkpoint's dtypes; no expert_bias

That the rollout holds exactly these tensors, and computes with them what the trainer does:
tests/fast-gpu/.../native/magi2/test_magi2_weight_sync.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import torch

from miles.backends.fsdp_utils.adaptations.weight_bridge import get_param_transform
from miles.backends.fsdp_utils.models.native.magi2 import loading, modeling, weight_bridge  # noqa: F401

CONFIG = dict(
    num_layers=2,
    hidden_size=64,
    num_attention_heads=8,
    num_query_groups=4,
    head_dim=16,
    dense_intermediate_size=48,
    mm_layers=(0,),
    moe_layers=(1,),
    split_merge_intermediate_size=32,
    moe_num_heads=4,
    moe_num_experts=4,
    moe_top_k=2,
    moe_expert_intermediate_size=12,
    moe_shared_expert_intermediate_size=16,
    moe_modality_expert_intermediate_size=16,
    text_in_channels=24,
)


def rollout_tensors(model):
    tensors = {}
    for name, tensor in model.state_dict().items():
        expand = get_param_transform(name, tensor, "magi2")
        tensors.update(expand(name, tensor, model))
    return tensors


def test_each_tensor_as_the_rollout_takes_it():
    torch.manual_seed(0)
    model = modeling.Magi2Transformer(**CONFIG)
    trained = model.state_dict()
    for tensor in trained.values():
        tensor.normal_()
    rollout = rollout_tensors(model)

    moe, rollout_moe = "block.layers.1.mlp.moe_mlp.", "blocks.1.mlp.moe_mlp."
    gate_up = trained[moe + "experts.W_gate_up.weight"]
    gate, up = gate_up.chunk(2, dim=1)
    w13 = rollout[rollout_moe + "experts.w13_weight"]
    assert w13.dtype == torch.bfloat16 and w13.shape == gate_up.shape
    assert torch.equal(w13[:, 0::2], gate.bfloat16()) and torch.equal(w13[:, 1::2], up.bfloat16())
    assert torch.equal(rollout[rollout_moe + "experts.w2"], trained[moe + "experts.W_down.weight"].bfloat16())
    router = rollout[rollout_moe + "router.gate"]
    assert router.dtype == torch.float32
    assert torch.equal(router, trained[moe + "router.weight"])

    assert not any(name.endswith("expert_bias") for name in rollout)
    renamed = {moe + "experts.W_gate_up.weight", moe + "experts.W_down.weight", moe + "router.weight"}
    renamed.add(moe + "router.expert_bias")
    for name, tensor in trained.items():
        if name in renamed:
            continue
        sent = rollout[name.replace("block.layers.", "blocks.")]
        # the checkpoint's dtype, which the rollout keeps
        assert sent.dtype == loading.tensor_dtype(name, torch.bfloat16), name
        assert torch.equal(sent, tensor.to(sent.dtype)), name
    assert len(rollout) == len(trained) - 1


def test_the_checkpoint_keeps_the_experts_next_to_their_router():
    """As the released checkpoint names them: ``...moe_mlp.W_gate_up``, not the model's ``...experts.W_gate_up.weight``."""
    names = {loading.checkpoint_name(name) for name in modeling.Magi2Transformer(**CONFIG).state_dict()}
    moe = "block.layers.1.mlp.moe_mlp."
    assert {moe + "W_gate_up", moe + "W_down", moe + "router.weight", moe + "router.expert_bias"} <= names
    assert not any(".experts." in name for name in names)
