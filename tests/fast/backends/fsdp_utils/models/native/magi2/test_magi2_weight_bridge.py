"""MAGI-2's train->rollout weight transform, on each expert-parallel rank.

    the trainer's tensors, experts as this rank's share ──► sglang-diffusion's names; its alternating gate and up rows;
                                                            the router rows of this rank's heads; the checkpoint's
                                                            dtypes; no expert_bias

That the rollout holds exactly these tensors, and computes with them what the trainer does:
tests/fast-gpu/.../native/magi2/test_magi2_weight_sync.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import pytest
import torch

from miles.backends.fsdp_utils.adaptations.weight_bridge import get_param_transform
from miles.backends.fsdp_utils.models.native.magi2 import loading, modeling, weight_bridge

CONFIG = dict(
    num_layers=2,
    hidden_size=64,
    num_heads=8,
    num_kv_heads=4,
    head_dim=16,
    intermediate_size=48,
    modality_layers=(0,),
    moe_layers=(1,),
    moe_dim=32,
    num_moe_heads=4,
    experts_per_head=4,
    top_k=2,
    expert_intermediate_size=12,
    shared_expert_intermediate_size=16,
    modality_expert_intermediate_size=16,
    text_channels=24,
)
EP_SIZE = 2


def rollout_tensors(model, ep_rank, monkeypatch):
    monkeypatch.setattr(weight_bridge, "_expert_parallel_rank", lambda model: (ep_rank, EP_SIZE))
    tensors = {}
    for name, tensor in model.state_dict().items():
        if ".moe_mlp.experts." in name:
            tensor = tensor.chunk(EP_SIZE)[ep_rank]
        expand = get_param_transform(name, tensor, "magi2")
        tensors.update(expand(name, tensor, model))
    return tensors


@pytest.mark.parametrize("ep_rank", range(EP_SIZE))
def test_each_tensor_as_the_rollout_holds_it(ep_rank, monkeypatch):
    torch.manual_seed(0)
    model = modeling.Magi2Transformer(**CONFIG)
    trained = model.state_dict()
    for tensor in trained.values():
        tensor.normal_()
    rollout = rollout_tensors(model, ep_rank, monkeypatch)

    moe, rollout_moe = "block.layers.1.mlp.moe_mlp.", "blocks.1.mlp.moe_mlp."
    gate_up = trained[moe + "experts.W_gate_up"].chunk(EP_SIZE)[ep_rank]
    gate, up = gate_up.chunk(2, dim=1)
    w13 = rollout[rollout_moe + "experts.w13_weight"]
    assert w13.dtype == torch.bfloat16 and w13.shape == gate_up.shape
    assert torch.equal(w13[:, 0::2], gate.bfloat16()) and torch.equal(w13[:, 1::2], up.bfloat16())
    down = trained[moe + "experts.W_down"].chunk(EP_SIZE)[ep_rank]
    assert torch.equal(rollout[rollout_moe + "experts.w2"], down.bfloat16())
    router = rollout[rollout_moe + "router.gate"]
    assert router.dtype == torch.float32
    assert torch.equal(router, trained[moe + "router.weight"].chunk(EP_SIZE)[ep_rank])

    assert not any(name.endswith("expert_bias") for name in rollout)
    renamed = {moe + "experts.W_gate_up", moe + "experts.W_down", moe + "router.weight", moe + "router.expert_bias"}
    for name, tensor in trained.items():
        if name in renamed:
            continue
        sent = rollout[name.replace("block.layers.", "blocks.")]
        # the checkpoint's dtype, which the rollout keeps
        assert sent.dtype == loading.tensor_dtype(name, torch.bfloat16), name
        assert torch.equal(sent, tensor.to(sent.dtype)), name
    assert len(rollout) == len(trained) - 1
