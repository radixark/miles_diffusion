"""Four-rank gloo worker for test_expert_parallel; run under torch.distributed.run."""

import copy
from argparse import Namespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh

from miles.backends.fsdp_utils import mixed_precision
from miles.backends.fsdp_utils.expert_parallel import StackedExperts, run_experts, split_experts
from miles.backends.fsdp_utils.gradients import average_expert_grads
from miles.backends.fsdp_utils.model_backend import FSDPParallelPlan
from miles.backends.fsdp_utils.model_loader import apply_fsdp2
from miles.backends.fsdp_utils.parallel import build_fsdp_meshes

NUM_EXPERTS, DIM, HIDDEN = 8, 6, 4


class ToyExperts(StackedExperts):
    def __init__(self):
        super().__init__(NUM_EXPERTS)
        self.up = nn.Parameter(torch.randn(NUM_EXPERTS, DIM, HIDDEN))
        self.down = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN, DIM))

    def forward(self, rows, rows_per_expert):
        by_expert = zip(rows.split(rows_per_expert.tolist()), self.held(self.up), self.held(self.down), strict=True)
        return torch.cat([(expert_rows @ up).tanh() @ down for expert_rows, up, down in by_expert])


class ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(DIM, NUM_EXPERTS)
        self.experts = ToyExperts()

    def forward(self, rows):
        weights, expert_ids = self.router(rows).softmax(dim=-1).topk(2)
        return rows + run_experts(rows, expert_ids, weights, self.experts)


def run_without_routing(rows, expert_ids, weights, experts):
    """The same sum with every row carrying a copy of its experts' weights."""
    hidden = torch.einsum("nd,nkdh->nkh", rows, experts.up[expert_ids]).tanh()
    outputs = torch.einsum("nkh,nkhd->nkd", hidden, experts.down[expert_ids])
    return (outputs * weights[..., None]).sum(dim=1)


def make_rank_inputs(case, rank):
    generator = torch.Generator().manual_seed(rank)
    num_rows = {"uneven": 5 + 3 * rank, "one_rank_empty": 0 if rank == 1 else 4, "one_expert": 6}[case]
    rows = torch.randn(num_rows, DIM, generator=generator)
    scores = torch.rand(num_rows, NUM_EXPERTS, generator=generator)
    expert_ids = torch.full((num_rows, 1), 5) if case == "one_expert" else scores.topk(3).indices
    weights = torch.rand(expert_ids.shape, generator=generator)
    return rows.requires_grad_(), expert_ids, weights.requires_grad_()


def check_matches_unrouted(world, ep_size, case):
    ep_mesh = world._unflatten(0, (world.size() // ep_size, ep_size), ("group", "ep"))["ep"]
    torch.manual_seed(0)
    whole = ToyExperts()
    split = ToyExperts()
    split.load_state_dict(whole.state_dict())
    split_experts(split, ep_mesh)

    # One process stands in for the whole EP group: it runs every member's rows through all the experts.
    for rank in dist.get_process_group_ranks(ep_mesh.get_group()):
        expected_inputs = make_rank_inputs(case, rank)
        expected = run_without_routing(*expected_inputs, whole)
        expected.square().sum().backward()
        if rank == dist.get_rank():
            inputs = make_rank_inputs(case, rank)
            output = run_experts(*inputs, split)
            torch.testing.assert_close(output, expected)
            output.square().sum().backward()
            for tensor, expected_tensor in zip(inputs, expected_inputs, strict=True):
                if tensor.requires_grad:
                    torch.testing.assert_close(tensor.grad, expected_tensor.grad)
    for name, parameter in split.named_parameters():
        assert parameter.to_local().shape[0] == NUM_EXPERTS // ep_size
        torch.testing.assert_close(parameter.grad.full_tensor(), whole.get_parameter(name).grad)


def check_whole_experts_need_no_group():
    whole = ToyExperts()
    inputs = make_rank_inputs("uneven", 0)
    torch.testing.assert_close(run_experts(*inputs, whole), run_without_routing(*inputs, whole))


def check_low_precision_outputs_travel_and_sum_in_float32(world):
    class ReturnRows(StackedExperts):
        def forward(self, rows, rows_per_expert):
            return rows

    experts = ReturnRows(NUM_EXPERTS)
    split_experts(experts, world)
    # bf16 holds 1 + 2**-7 but not 1 + 2**-8, the part of the sum that comes from the rank of experts 0 and 1.
    weights = torch.tensor([[1, 2**-8, 2**-8]], dtype=torch.bfloat16)
    rows = torch.ones(1, DIM, dtype=torch.bfloat16)
    output = run_experts(rows, torch.tensor([[0, 1, 2]]), weights, experts)
    assert output.dtype == torch.bfloat16
    assert torch.equal(output, torch.full_like(rows, 1 + 2**-7))


def check_split_rejects_what_it_cannot_split(world):
    shared = ToyExperts()
    shared.scale = nn.Parameter(torch.ones(DIM))
    with pytest.raises(ValueError, match="scale .* is not .8 experts, D"):
        split_experts(shared, world)
    buffered = ToyExperts()
    buffered.register_buffer("scale", torch.ones(NUM_EXPERTS))
    with pytest.raises(ValueError, match="has buffers"):
        split_experts(buffered, world)
    with pytest.raises(ValueError, match="6 experts do not split over 4"):
        split_experts(StackedExperts(num_experts=6), world)


def check_split_keeps_meta_and_frozen(world):
    with torch.device("meta"):
        experts = ToyExperts()
    experts.down.requires_grad_(False)
    split_experts(experts, world)
    assert experts.up.requires_grad and not experts.down.requires_grad
    assert experts.up.is_meta and experts.up.shape == (NUM_EXPERTS, DIM, HIDDEN)


def check_loaded_model_gradients(ep_size, no_split_modules, reduce_dtype):
    """However the plan lists the experts, each gradient comes out as the mean over all ranks."""
    torch.manual_seed(0)
    whole = nn.Sequential(ToyLayer(), ToyLayer())
    model = copy.deepcopy(whole)
    world_size = dist.get_world_size()
    meshes = build_fsdp_meshes(
        "cpu", world_size, dp_replicate=1, sp_size=1, ep_size=ep_size, expert_fsdp_size=world_size // ep_size
    )
    args = Namespace(diffusion_forward_dtype="fp64", fsdp_reduce_dtype=reduce_dtype)
    plan = FSDPParallelPlan(no_split_modules=no_split_modules)
    apply_fsdp2(model, plan, mesh=meshes["fsdp"], expert_mesh=meshes["experts"], args=args)

    for rank in range(dist.get_world_size()):
        rows = make_rank_inputs("uneven", rank)[0].detach()
        (whole(rows).square().sum() / dist.get_world_size()).backward()
        if rank == dist.get_rank():
            model(rows).square().sum().backward()
    average_expert_grads(model)
    tolerance = 1e-9 if reduce_dtype == "fp64" else 1e-5
    for (name, parameter), expected in zip(model.named_parameters(), whole.parameters(), strict=True):
        label = f"ep={ep_size} {no_split_modules} {reduce_dtype} {name}"
        scale = expected.grad.abs().max()
        assert (parameter.grad.full_tensor() - expected.grad).abs().max() < tolerance * scale, label


def check_frozen_ep_weights(ep_size):
    from torch.distributed.fsdp import FSDPModule

    torch.manual_seed(512)
    reference = nn.Sequential(ToyLayer())
    reference[0].experts.requires_grad_(False)
    model = copy.deepcopy(reference)
    size = dist.get_world_size()
    meshes = build_fsdp_meshes(
        "cpu", size, dp_replicate=1, sp_size=1, ep_size=ep_size, expert_fsdp_size=size // ep_size
    )
    args = Namespace(
        diffusion_forward_dtype="fp64",
        fsdp_reduce_dtype="fp64",
        magi2_replicate_frozen=True,
        diffusion_model_family="magi2",
    )
    plan = FSDPParallelPlan(no_split_modules=("ToyLayer",))
    apply_fsdp2(model, plan, mesh=meshes["fsdp"], expert_mesh=meshes["experts"], args=args)
    assert isinstance(model[0].experts, FSDPModule) == (size != ep_size)
    for step in range(2):
        # All ranks use the same input so their average equals the reference gradient.
        x = make_rank_inputs("uneven", step)[0]
        y = x.detach().clone().requires_grad_()
        a = reference(x)
        b = model(y)
        torch.testing.assert_close(a, b)
        a.square().sum().backward()
        b.square().sum().backward()
        torch.testing.assert_close(x.grad, y.grad)
        for (name, p), q in zip(model.named_parameters(), reference.parameters(), strict=True):
            if "experts" in name:
                assert p.grad is None
                torch.testing.assert_close(p.full_tensor(), q)
            else:
                torch.testing.assert_close(p.grad.full_tensor(), q.grad)
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)


def main():
    dist.init_process_group("gloo")
    torch.set_default_dtype(torch.float64)
    mixed_precision._SUPPORTED_DTYPES["fp64"] = torch.float64
    world = init_device_mesh("cpu", (dist.get_world_size(),), mesh_dim_names=("world",))
    for ep_size in (1, 2, 4):
        for case in ("uneven", "one_rank_empty", "one_expert"):
            check_matches_unrouted(world, ep_size, case)
    check_whole_experts_need_no_group()
    check_low_precision_outputs_travel_and_sum_in_float32(world)
    check_split_rejects_what_it_cannot_split(world)
    check_split_keeps_meta_and_frozen(world)
    for ep_size in (2, 4):
        check_frozen_ep_weights(ep_size)
        for no_split_modules in (("ToyLayer",), ("ToyLayer", "ToyExperts"), ("ToyExperts",)):
            for reduce_dtype in ("fp64", "fp32"):
                check_loaded_model_gradients(ep_size, no_split_modules, reduce_dtype)
    dist.barrier()
    if dist.get_rank() == 0:
        print("OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
