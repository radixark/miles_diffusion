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

    hidden = _swiglu(torch.bmm(experts.W_gate_up[expert_ids], rows[..., None])[..., 0])
    expected = torch.bmm(experts.W_down[expert_ids], hidden[..., None])[..., 0]
    torch.testing.assert_close(out, expected, rtol=0, atol=0.05)
    for parameter in experts.parameters():
        assert torch.equal(parameter.grad.flatten(1).any(dim=1), rows_per_expert > 0)


def test_ep8_weighted_sum_preserves_choice_order_and_both_gradients():
    from miles.backends.fsdp_utils.models.native.magi2.head_parallel import _WeightedSum

    torch.manual_seed(124)
    scores = torch.randn(314, 8, device="cuda", requires_grad=True)
    values = torch.randn(scores.numel(), 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    by_expert = torch.randperm(scores.numel(), device="cuda")
    by_choice = by_expert.argsort()
    ordered = (values.float() * scores.flatten()[by_expert, None])[by_choice].view(len(scores), 8, 512)
    ref = sum(ordered.unbind(1)).bfloat16()
    out = _WeightedSum.apply(values, scores, by_expert, by_choice)
    dy = torch.randn_like(out)
    assert torch.equal(out, ref)
    expected = torch.autograd.grad(ref, (values, scores), dy)
    actual = torch.autograd.grad(out, (values, scores), dy)
    for a, b in zip(expected, actual, strict=True):
        assert torch.equal(a, b)


def test_checkpoint_does_not_replay_retained_projection():
    from torch.utils.checkpoint import checkpoint

    from miles.backends.fsdp_utils.models.native.magi2.frozen_experts import checkpoint_contexts, retain_once

    layer = torch.nn.Linear(32, 16, device="cuda")
    x = torch.randn(24, 32, device="cuda", requires_grad=True)

    def step(x):
        return retain_once(layer, layer, x.sin()).square().sum()

    ref = step(x)
    grads = torch.autograd.grad(ref, (x, layer.weight, layer.bias))
    calls = []
    layer.register_forward_hook(lambda *_: calls.append(1))
    for _ in range(2):
        out = checkpoint(step, x, use_reentrant=False, context_fn=checkpoint_contexts)
        assert torch.equal(ref, out)
        for actual, expected in zip(torch.autograd.grad(out, (x, layer.weight, layer.bias)), grads, strict=True):
            assert torch.equal(actual, expected)
    assert len(calls) == 2


def test_fast_hyper_connection_matches_eager():
    from miles.backends.fsdp_utils.models.native.magi2.modeling import HyperConnection

    torch.manual_seed(2184)
    layer = HyperConnection(4, 6144, 1).cuda().requires_grad_(False)
    for param in layer.parameters():
        param.normal_(0, 0.005)
    x = torch.randn(107, 4, 6144, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)

    from torch.utils.checkpoint import checkpoint

    from miles.backends.fsdp_utils.models.native.magi2.frozen_experts import checkpoint_contexts

    def run(enabled):
        layer.fast_replay = enabled
        out = checkpoint(
            layer, x, [len(x)], lambda branch: branch.sin(), use_reentrant=False, context_fn=checkpoint_contexts
        )
        (dx,) = torch.autograd.grad(out, x, grad)
        return out.detach(), dx

    ref = run(False)
    for _ in range(2):
        for expected, actual in zip(ref, run(True), strict=True):
            assert torch.equal(expected, actual)


@pytest.mark.parametrize("heads,counts", [(64, [192, 0, 9]), (8, [0, 113, 11])])
def test_qk_normalization_preserves_rotation_and_input_gradient(heads, counts):
    from miles.backends.fsdp_utils.models.native.magi2.modeling import ModalityRMSNorm, RowOrder, _rotate
    from miles.backends.fsdp_utils.models.native.magi2.normalization import rotate

    torch.manual_seed(47)
    n = sum(counts)
    ids = torch.arange(3).repeat_interleave(torch.tensor(counts))
    order = RowOrder.of(ids[torch.randperm(n)].cuda())
    layer = ModalityRMSNorm(128, 3).cuda().requires_grad_(False)
    layer.weight.normal_()
    angles = torch.randn(n, 48, device="cuda")
    rope = (angles.cos(), angles.sin())
    qkv = torch.randn(n, 80, 128, device="cuda", dtype=torch.bfloat16)
    x = (qkv[:, :64] if heads == 64 else qkv[:, 64:72]).requires_grad_(True)
    ref = _rotate(layer(x, counts)[order.to_sequence], rope)
    fast = rotate(x, layer, rope, order)
    dy = torch.randn_like(ref)
    assert torch.equal(fast, ref)
    assert torch.equal(torch.autograd.grad(ref, x, dy)[0], torch.autograd.grad(fast, x, dy)[0])


@pytest.mark.parametrize("groups", [1, 3])
def test_branch_rms_keeps_bf16_rounding(groups):
    from miles.backends.fsdp_utils.models.native.magi2.modeling import ModalityRMSNorm

    torch.manual_seed(153)
    counts = [4460, 0, 43]
    x = torch.randn(sum(counts), 6144, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    norm = ModalityRMSNorm(6144, groups).cuda().requires_grad_(False)
    norm.weight.normal_()
    ref = norm.branch_input(x, counts)
    norm.fast_replay = True
    fast = norm.branch_input(x, counts)
    dy = torch.randn_like(ref)
    assert torch.equal(fast, ref)
    assert torch.equal(torch.autograd.grad(ref, x, dy)[0], torch.autograd.grad(fast, x, dy)[0])


def test_backward_sums_in_expert_id_order():
    from miles.backends.fsdp_utils.models.native.magi2.head_parallel import reduce_choices

    torch.manual_seed(834)
    n = 896
    ids = torch.randint(0, 512, (n, 8), device="cuda").sort(dim=1).values
    by_choice = ids.flatten().argsort(stable=True).argsort()
    grad = torch.randn(n * 8, 512, device="cuda", dtype=torch.bfloat16)
    by_id = grad[by_choice].view(n, 8, 512)
    assert torch.equal(reduce_choices(grad, by_choice), sum(by_id.unbind(1)))


@pytest.mark.parametrize("size", [2048, 16384])
def test_frozen_shared_activation(size):
    torch.manual_seed(316)
    x = (torch.randn(185, 2 * size, device="cuda", dtype=torch.bfloat16) * 5).requires_grad_(True)
    ref = _swiglu(x)
    fast = _swiglu(x, fused=True)
    dy = torch.randn_like(ref)
    assert torch.equal(ref, fast)
    assert torch.equal(torch.autograd.grad(ref, x, dy)[0], torch.autograd.grad(fast, x, dy)[0])


@pytest.mark.parametrize("heads", [8, 64])
def test_attention_head_scale_matches_eager(heads):
    from miles.backends.fsdp_utils.models.native.magi2.head_scale import ScaleHeads

    torch.manual_seed(187)
    x = torch.randn(1, 897, heads, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weights = torch.rand(1, heads, 897, device="cuda").transpose(1, 2).requires_grad_(True)
    ref = (x.float() * weights[..., None]).bfloat16()
    fast = ScaleHeads.apply(x, weights)
    dy = torch.randn_like(ref)
    assert torch.equal(ref, fast)
    grads = torch.autograd.grad(ref, (x, weights), dy)
    actual = torch.autograd.grad(fast, (x, weights), dy)
    for a, b in zip(actual, grads, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize(("n", "scale"), [(4503, 1.0), (4504, 0.2), (5076, 8.0)])
def test_magi2_sinkhorn_preserves_both_sum_orders(n, scale):
    from miles.backends.fsdp_utils.models.native.magi2.sinkhorn import NormalizeMix

    torch.manual_seed(303)
    x = ((torch.randn(n, 4, 4, device="cuda") * scale).softmax(-1) + 1e-12).requires_grad_()
    dy = torch.randn_like(x)
    ref = x
    for _ in range(20):
        ref = ref / (ref.sum(-2, keepdim=True) + 1e-12)
        ref = ref / (ref.sum(-1, keepdim=True) + 1e-12)
    actual = NormalizeMix.apply(x)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(actual, x, dy), torch.autograd.grad(ref, x, dy), atol=0, rtol=0)


@pytest.mark.parametrize("n", [107, 4096, 4503, 4504, 5076])
def test_stream_mix_matches_reference_and_all_gradients(n):
    from miles.backends.fsdp_utils.models.native.magi2.residual import run_branch

    torch.manual_seed(8)

    def sample(*shape):
        return torch.randn(n, *shape, device="cuda", dtype=torch.bfloat16)

    x = sample(4, 6144).requires_grad_()
    branch = sample(6144).requires_grad_()
    pre, post, mix = (v.float().requires_grad_() for v in (sample(4), sample(4), sample(4, 4)))
    dy = torch.randn_like(x)
    wide = x.float()
    projected = torch.bmm(pre[:, None], wide)[:, 0].bfloat16()
    ref = (torch.bmm(mix, wide) + post[..., None] * (branch + projected).float()[:, None]).bfloat16()
    output = run_branch(x, pre, post, mix, lambda h: branch + h)
    assert torch.equal(ref, output)
    inputs = [x, pre, post, mix, branch]
    for a, b in zip(torch.autograd.grad(ref, inputs, dy), torch.autograd.grad(output, inputs, dy), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("train_input", [True, False])
@pytest.mark.parametrize("n", [257, 4503])
def test_four_stream_skip_across_checkpoint(train_input, n):
    from torch.utils.checkpoint import checkpoint

    from miles.backends.fsdp_utils.models.native.magi2.residual import run_branch

    torch.manual_seed(133)

    def sample(*shape):
        return torch.randn(n, *shape, device="cuda", dtype=torch.bfloat16)

    x = sample(4, 6144).requires_grad_(train_input)
    pre, post, mix = (v.float().requires_grad_(train_input) for v in (sample(4), sample(4), sample(4, 4)))
    # First adapted layer has a trainable branch but no gradients through its input and mixing weights.
    w = sample(6144).requires_grad_()
    inputs = [x, pre, post, mix, w] if train_input else [w]

    def op(h):
        return h * w

    wide = x.float()
    hidden = torch.bmm(pre[:, None], wide)[:, 0].bfloat16()
    ref = (torch.bmm(mix, wide) + post[..., None] * op(hidden)[:, None].float()).bfloat16()
    out = checkpoint(run_branch, x, pre, post, mix, op, use_reentrant=False)
    assert torch.equal(out, ref)
    dy = sample(6144, 4).transpose(1, 2)
    assert not dy.is_contiguous()
    for a, b in zip(torch.autograd.grad(ref, inputs, dy), torch.autograd.grad(out, inputs, dy), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("modes", [1, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dims", [(6144, 10240), (8192, 6144)])
def test_attention_weight_merge_matches_forward_and_gradients(modes, dtype, dims):
    in_dim, out_dim = dims
    from miles.backends.fsdp_utils.models.native.magi2.modeling import ModalityLinear

    torch.manual_seed(303)
    layer = ModalityLinear(in_dim, out_dim, modes).cuda().bfloat16().requires_grad_(False)
    layer.weight.normal_(0, 0.02)
    a = torch.nn.Parameter(torch.randn(modes, 16, in_dim, device="cuda", dtype=dtype) * 0.01)
    b = torch.nn.Parameter(torch.randn(modes, out_dim, 16, device="cuda", dtype=dtype) * 0.001)
    layer.lora_A_weight = a
    layer.lora_B_weight = b
    layer.lora_scaling = 2
    x = torch.randn(45, in_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    counts = [45] if modes == 1 else [30, 9, 6]
    ref = layer(x, counts)
    layer.fast_replay = True
    result = layer(x, counts)
    assert torch.equal(ref, result)
    dy = torch.randn_like(ref)
    for left, right in zip(
        torch.autograd.grad(ref, [x, a, b], dy), torch.autograd.grad(result, [x, a, b], dy), strict=True
    ):
        assert torch.equal(left, right)


@pytest.mark.parametrize("counts", [(4504,), (0, 127, 0), (4312, 135, 56)])
@pytest.mark.parametrize("dims", [(6144, 10240), (8192, 6144)])
def test_split_lora_gradient_with_fp32_adapters(counts, dims):
    from miles.backends.fsdp_utils.models.native.magi2.modeling import ModalityLinear

    torch.manual_seed(229)
    n, m = dims
    layer = ModalityLinear(n, m, len(counts)).cuda().bfloat16().requires_grad_(False)
    layer.weight.normal_(0, 0.02)
    a = torch.nn.Parameter(torch.randn(len(counts), 16, n, device="cuda") * 0.01)
    b = torch.nn.Parameter(torch.randn(len(counts), m, 16, device="cuda") * 0.001)
    layer.lora_A_weight = a
    layer.lora_B_weight = b
    layer.lora_scaling = 2
    x = torch.randn(sum(counts), n, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer.fast_replay = True
    ref = layer(x, counts)
    dy = torch.randn_like(ref)
    dx, da, db = torch.autograd.grad(ref, (x, a, b), dy)
    layer.split_lora_grad = True
    out = layer(x, counts)
    assert torch.equal(out, ref)
    gx, ga, gb = torch.autograd.grad(out, (x, a, b), dy)
    assert torch.equal(gx, dx)
    for got, expected in ((ga, da), (gb, db)):
        assert got.dtype == torch.float32
        for actual, target, rows in zip(got, expected, counts, strict=True):
            if rows:
                assert (actual - target).norm() < 5e-5 * target.norm()
            else:
                assert torch.count_nonzero(actual) == 0


@pytest.mark.parametrize("counts", [(17,), (9, 5, 3), (0, 17, 0)])
@pytest.mark.parametrize("needs_dx", [False, True])
@pytest.mark.parametrize("scale", [1, 2])
def test_unmerged_attention_matches_double_without_building_a_weight(monkeypatch, counts, needs_dx, scale):
    from miles.backends.fsdp_utils.models.native.magi2 import adapter_merge, modeling

    def reject_merge(*args):
        pytest.fail("Unmerged attention must never build a dense LoRA weight")

    monkeypatch.setattr(adapter_merge, "merge_attention", reject_merge)
    monkeypatch.setattr(modeling, "merge", reject_merge)
    torch.manual_seed(713)

    # Powers of two keep the intermediates exact in FP32. BF16 rounding the weight early changes the answer.
    def draw(*shape):
        return torch.randint(-3, 4, shape, device="cuda").float()

    layer = modeling.ModalityLinear(64, 80, len(counts)).cuda().bfloat16().requires_grad_(False)
    layer.weight.copy_(draw(*layer.weight.shape))
    layer.fast_replay = layer.factored_lora_grad = layer.unmerged_lora = True
    layer.lora_scaling = scale
    layer.lora_A_weight = a = torch.nn.Parameter(draw(len(counts), 16, 64) / 64)
    layer.lora_B_weight = b = torch.nn.Parameter(draw(len(counts), 80, 16) / 64)
    inputs = draw(sum(counts), 64).bfloat16().requires_grad_(needs_dx)
    grad = draw(sum(counts), 80).bfloat16()
    outputs = layer(inputs, counts)
    params = (a, b, inputs) if needs_dx else (a, b)
    gradients = torch.autograd.grad(outputs, params, grad)
    weights = layer.weight.view(len(counts), 80, 64).double() + scale * (b.double() @ a.double())
    reference = torch.cat([rows @ w.T for rows, w in zip(inputs.double().split(counts), weights, strict=True)])
    assert outputs.dtype == torch.bfloat16 and torch.equal(outputs, reference.bfloat16())
    expected = torch.autograd.grad(reference, params, grad.double())
    for actual, target in zip(gradients, expected, strict=True):
        assert actual.dtype == target.dtype and torch.equal(actual, target)


@pytest.mark.parametrize("counts", [(127,), (56, 42, 29), (0, 127, 0)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rank16_adapter_gradients(counts, dtype):
    from miles.backends.fsdp_utils.models.native.magi2.adapter_gradient import project

    torch.manual_seed(303)
    x = torch.randn(sum(counts), 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    base = torch.randn(len(counts), 256, 512, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(len(counts), 16, 512, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn(len(counts), 256, 16, device="cuda", dtype=dtype, requires_grad=True)
    out = project(x, base, a, b, counts)
    dy = torch.randn_like(out)
    dx, da, db = torch.autograd.grad(out, (x, a, b), dy)
    with torch.no_grad():
        merged = base.float().baddbmm_(b.float(), a.float(), alpha=2).bfloat16()
        rows = x.split(counts)
        grads = dy.split(counts)
        assert torch.equal(out, torch.cat([u @ w.T for u, w in zip(rows, merged, strict=True)]))
        assert torch.equal(dx, torch.cat([g @ w for g, w in zip(grads, merged, strict=True)]))
        dw = torch.stack([g.double().T @ u.double() for g, u in zip(grads, rows, strict=True)])
        expected = [2 * b.double().mT @ dw, 2 * dw @ a.double().mT]
        for grad, ref in zip((da, db), expected, strict=True):
            err = (grad.float() - ref.to(dtype).float()).flatten(1).norm(dim=1)
            rel = err / ref.flatten(1).norm(dim=1).clamp_min(1e-20)
            assert (rel < (0.0015 if dtype == torch.bfloat16 else 0.0001)).all(), rel


@pytest.mark.parametrize("rows", [4503, 4504])
def test_top8_keeps_source_order_at_the_cutoff(rows):
    from miles.backends.fsdp_utils.models.native.magi2.select_experts import select_experts

    torch.manual_seed(728)
    scores = torch.randn(16, rows, 256, device="cuda").sigmoid()
    bias = torch.randn(16, 256, device="cuda") * 0.1
    scores[:4] = (scores[:4] * 8).round() - 4
    bias[:4].zero_()
    scores[0].fill_(-0.0)
    scores[0, :, 1::2] = 0.0
    bias[0].fill_(-0.0)
    scores[1, :, 7:9] = float("nan")
    scores[1, :, 3:7] = float("inf")
    expected = (scores + bias[:, None]).topk(8, dim=-1).indices
    assert torch.equal(select_experts(scores, bias.flatten()), expected)


def test_router_choices_leave_normalized_weights_and_input_gradient_unchanged():
    from miles.backends.fsdp_utils.models.native.magi2.modeling import Router

    torch.manual_seed(363)
    router = Router(16, 256, 512, 8, 5.16).cuda().requires_grad_(False)
    router.weight.normal_(0, 0.04)
    router.expert_bias.normal_(0, 0.2)
    x = torch.randn(153, 16, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx, weights = router(x)
    fast_idx, fast_weights = router(x, fast=True)
    assert torch.equal(idx, fast_idx)
    assert torch.equal(weights, fast_weights)
    grad = torch.randn_like(weights)
    assert torch.equal(torch.autograd.grad(weights, x, grad)[0], torch.autograd.grad(fast_weights, x, grad)[0])


def test_retained_gate_up_skips_projection_without_changing_input_gradient(monkeypatch):
    from miles.backends.fsdp_utils.models.native.magi2.frozen_experts import frozen_experts

    torch.manual_seed(470)

    def sample(*dims):
        return torch.randn(*dims, device="cuda", dtype=torch.bfloat16) * 0.02

    x = sample(512, 512).requires_grad_()
    gate, down = sample(8, 4096, 512), sample(8, 512, 2048)
    counts = torch.full((8,), 512, device="cuda")
    source = torch.arange(512, device="cuda").repeat(8)
    order = torch.arange(4096, device="cuda").view(8, 512).T.contiguous().view(-1)
    dy = sample(4096, 512)
    op = torch._grouped_mm
    calls = []

    def count(*args, **kw):
        calls.append(args[0].shape)
        return op(*args, **kw)

    monkeypatch.setattr(torch, "_grouped_mm", count)

    def run(keep):
        calls.clear()
        out = frozen_experts(x, gate, down, counts, routing=(source, order), retain_gate_up=keep)
        (dx,) = torch.autograd.grad(out, x, dy)
        assert len(calls) == (4 if keep else 5)
        return out, dx

    for ref, actual in zip(run(False), run(True), strict=True):
        assert torch.equal(ref, actual)


def test_quack_experts_match_grouped_mm_with_unequal_expert_counts():
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100/SM103 only")
    pytest.importorskip("quack.gemm_interface")
    from miles.backends.fsdp_utils.models.native.magi2.frozen_experts import frozen_experts

    torch.manual_seed(3937)

    def sample(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.25

    x = sample(513, 512).requires_grad_()
    gate, down = sample(10, 4096, 512), sample(10, 512, 2048)
    # Keep one expert empty, and assign each row to eight of the other nine.
    ids = torch.rand(513, 9, device="cuda").argsort(1)[:, :8].sort(1).values
    perm = ids.flatten().argsort(stable=True)
    counts = torch.bincount(ids.flatten(), minlength=10)
    routing = (perm // 8, perm.argsort())
    dy = sample(len(perm), 512)

    def run(use_quack, keep):
        y = frozen_experts(x, gate, down, counts, routing=routing, retain_gate_up=keep, quack=use_quack)
        return y.detach(), torch.autograd.grad(y, x, dy)[0]

    ref = run(False, False)
    for retain in (False, True):
        for expected, actual in zip(ref, run(True, retain), strict=True):
            assert torch.isfinite(actual).all()
            assert torch.equal(expected, actual)


@pytest.mark.parametrize("retain", [True, False])
def test_quack_saved_pairs_match_raw_bf16_projection(retain):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100/SM103 only")
    pytest.importorskip("quack.gemm_interface")
    from miles.backends.fsdp_utils.models.native.magi2.frozen_experts import _activation
    from miles.backends.fsdp_utils.models.native.magi2.quack_experts import activated, gate_table

    torch.manual_seed(2903)
    offsets = torch.tensor([0, 1, 1, 256, 769], dtype=torch.int32, device="cuda")
    x = torch.randn(769, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4, 4096, 512, device="cuda", dtype=torch.bfloat16) * 0.25
    z = torch._grouped_mm(x, w.mT, offs=offsets[1:])
    h, pairs = activated(x, w, offsets, retain=retain)
    ref = torch.empty_like(h)
    opts = dict(num_warps=2, enable_fp_fusion=False, enable_reflect_ftz=False)
    _activation[(len(x),)](z, ref, None, None, 2048, 2048, False, **opts)
    assert torch.equal(h, ref)
    if not retain:
        assert pairs is None
        return

    assert pairs.dtype == torch.bfloat16 and pairs.is_contiguous()
    assert torch.equal(pairs.view(len(x), 2048, 2).transpose(1, 2), z.view(len(x), 2, 2048))
    dh = torch.randn_like(h)
    dz, expected = torch.empty_like(z), torch.empty_like(z)
    lut = gate_table(z, False)
    _activation[(dh.numel() // 1024,)](z, None, dh, expected, 2048, 1024, True, lut, **opts)
    _activation[(dh.numel() // 512,)](pairs, None, dh, dz, 2048, 512, True, lut, True, **opts)
    assert torch.equal(dz, expected)


@pytest.mark.parametrize("rows", [1, 49, 57, 135, 4312, 4319, 4503, 4504])
@pytest.mark.parametrize("dims", [(6144, 10240), (8192, 6144)])
def test_attention_factor_gradients(rows, dims):
    from miles.backends.fsdp_utils.models.native.magi2.rank16 import factor_gradients

    torch.manual_seed(238)
    n, m = dims
    x = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(rows, m, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(16, n, device="cuda") * 0.01
    b = torch.randn(m, 16, device="cuda") * 0.001
    expected = (2 * (g.float() @ b).T @ x.float(), 2 * g.float().T @ (x.float() @ a.T))
    actual = factor_gradients(x, g, a, b)
    repeat = factor_gradients(x, g, a, b)
    for result, other, ref in zip(actual, repeat, expected, strict=True):
        assert result.dtype == torch.float32
        assert torch.equal(result, other)
        assert (result - ref).norm() < 5e-5 * ref.norm()


@pytest.mark.parametrize("rows", [4312, 4319, 4503, 4504])
def test_stream_projection_matches_full_precision_reductions(rows):
    import os

    from miles.backends.fsdp_utils.models.native.magi2.normalization import _rms_backward, _row_dot
    from miles.backends.fsdp_utils.models.native.magi2.stream_projection import _SPLITS, _Project

    if torch.cuda.get_device_capability() != (10, 3) or os.getenv("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        pytest.skip("Projection split matches the SM103 deterministic workspace")
    torch.manual_seed(521)
    x = torch.randn(rows, 24576, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    weight = torch.randn(24, 24576, device="cuda") * 0.01
    g = torch.randn(rows, 24, device="cuda")
    with torch.no_grad():
        r = torch.rsqrt(_row_dot(x) * (1.0 / 24576) + 1e-6)
        logits = (x.float() * r) @ weight.T
        dx = _rms_backward(x, g @ weight, None, r, 0, 0)
    actual = _Project.apply(x, weight, _SPLITS[rows])
    assert torch.equal(actual, logits)
    assert torch.equal(torch.autograd.grad(actual, x, g)[0], dx)


@pytest.mark.parametrize("n", [4096, 4503, 4504])
def test_four_stream_joint_derivatives_match_separate_kernels(n):
    from miles.backends.fsdp_utils.models.native.magi2.branch_gradients import input_grads, output_grads
    from miles.backends.fsdp_utils.models.native.magi2.normalization import _row_dot
    from miles.backends.fsdp_utils.models.native.magi2.residual import _combine, _joined, _reduce
    from miles.backends.fsdp_utils.models.native.magi2.stream_gradients import stream_weight_grads

    torch.manual_seed(815)
    g = torch.randn(n, 4, 6144, device="cuda", dtype=torch.bfloat16)
    if not _joined(g):
        pytest.skip("Joint derivatives require SM103")
    assert not _joined(g[:4095])
    x = torch.randn_like(g)
    h = torch.randn_like(g[:, 0].contiguous())
    w = torch.randn(n, 4, device="cuda")
    mix = torch.randn(n, 4, 4, device="cuda")
    dx, dp, dm = input_grads(x, g, h, w, mix)
    assert torch.equal(dx, _combine(g, w, mix, h, True))
    expected_pre, expected_mix = stream_weight_grads(x, h, g)
    assert torch.equal(dp, expected_pre)
    assert torch.equal(dm, expected_mix)
    db, dpost = output_grads(g, h, w)
    assert torch.equal(db, _reduce(g, w))
    assert torch.equal(dpost, _row_dot(g, h, group=4).view_as(w))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
