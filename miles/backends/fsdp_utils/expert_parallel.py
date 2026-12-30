"""Expert parallelism (EP): each rank of an EP group holds a share of a layer's experts, and tokens travel to them.

A row is one token's vector:

    rows [N, D] --route--> one copy per rank holding any of the row's experts
                               --> that rank's experts run on the copies they were chosen for
                               --> weighted and summed into one row per copy
    rows [N, D] <--sum---- the copies' results, back on the row's own rank
"""

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from .dtensor import to_local


class StackedExperts(nn.Module):
    """Base of a layer's experts, each parameter stacked over all of them: ``[num_experts, D, ...]``.

    A subclass implements ``forward(rows, rows_per_expert)``: ``rows`` are grouped by expert, in the order of the
    experts this rank holds, ``rows_per_expert`` is a tensor of their counts, and ``held`` gives this rank's weights.
    It returns one output per row, in order. An expert with no rows runs on its empty share all the same: weights
    without a gradient skip a reduction that other ranks wait for. What the experts share belongs outside the module.
    """

    def __init__(self, num_experts: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.ep_group: dist.ProcessGroup | None = None

    @staticmethod
    def held(parameter: torch.Tensor) -> torch.Tensor:
        """This rank's share of a stacked parameter."""
        return to_local(parameter)


_DEDICATED_EP_GROUPS: dict[tuple[int, ...], dist.ProcessGroup] = {}


def _dedicated_ep_group(ep_mesh: DeviceMesh) -> dist.ProcessGroup:
    """Return a dedicated ProcessGroup for EP all-to-all so it never shares default_pg with FSDP/broadcast."""
    my_ranks = tuple(dist.get_process_group_ranks(ep_mesh.get_group()))
    group = _DEDICATED_EP_GROUPS.get(my_ranks)
    if group is not None:
        return group
    ep_size = len(my_ranks)
    world_size = dist.get_world_size()
    # Every rank must call dist.new_group in the same order for all EP groups.
    for start in range(0, world_size, ep_size):
        ranks = tuple(range(start, start + ep_size))
        pg = dist.new_group(ranks=list(ranks))
        if ranks == my_ranks:
            group = pg
    assert group is not None
    _DEDICATED_EP_GROUPS[my_ranks] = group
    return group


def split_experts(experts: StackedExperts, ep_mesh: DeviceMesh) -> None:
    """Keep this rank's share of the experts: every parameter becomes a DTensor sharded over ``ep_mesh``."""
    if experts.num_experts % ep_mesh.size():
        raise ValueError(f"{experts.num_experts} experts do not split over {ep_mesh.size()} expert-parallel ranks")
    if buffers := [name for name, _ in experts.named_buffers()]:
        raise ValueError(f"{type(experts).__name__} has buffers {buffers}, which are not split; keep them outside")
    for module in experts.modules():
        for name, parameter in list(module.named_parameters(recurse=False)):
            if parameter.ndim < 2 or parameter.shape[0] != experts.num_experts:
                raise ValueError(
                    f"{type(module).__name__}.{name} {tuple(parameter.shape)} is not "
                    f"[{experts.num_experts} experts, D, ...]; keep a parameter they share outside the module"
                )
            share = parameter.detach().chunk(ep_mesh.size())[ep_mesh.get_local_rank()].clone()
            share = DTensor.from_local(share, ep_mesh, [Shard(0)])
            setattr(module, name, nn.Parameter(share, requires_grad=parameter.requires_grad))
    experts.ep_group = _dedicated_ep_group(ep_mesh)


def run_experts(
    rows: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor, experts: StackedExperts
) -> torch.Tensor:
    """Run every row through its chosen experts and sum their outputs, weighted.

    Args:
        rows: ``[N, D]``; N may differ between ranks and may be 0.
        expert_ids: ``[N, k]`` ids over all experts of the layer.
        weights: ``[N, k]`` factors of the experts' outputs.
        experts: the layer's experts, split by ``split_experts`` or whole.

    Returns:
        ``[N, D]`` in the dtype of ``rows``, summed in at least float32: a rank adds up a row's experts in the order of
        their ids, then the ranks' sums add up in rank order.
    """
    group = experts.ep_group
    ep_size = 1 if group is None else dist.get_world_size(group)
    experts_per_rank = experts.num_experts // ep_size

    owner = expert_ids // experts_per_rank
    is_sent = torch.zeros(ep_size, rows.shape[0], dtype=torch.bool, device=rows.device)
    is_sent[owner, torch.arange(rows.shape[0], device=rows.device)[:, None]] = True
    destination, source_row = is_sent.nonzero(as_tuple=True)  # one per copy, grouped by destination
    chosen_there = owner[source_row] == destination[:, None]
    held_ids = torch.where(chosen_there, expert_ids[source_row] % experts_per_rank, -1)

    send_counts = is_sent.sum(dim=1)
    receive_counts = _exchange(send_counts, [1] * ep_size, [1] * ep_size, group)
    send_counts, receive_counts = torch.stack([send_counts, receive_counts]).tolist()

    merged = _run_held_experts(
        _exchange(rows.index_select(0, source_row), send_counts, receive_counts, group),
        _exchange(held_ids, send_counts, receive_counts, group),
        _exchange(weights.index_select(0, source_row), send_counts, receive_counts, group),
        experts,
        experts_per_rank,
    )
    results = _exchange(merged, receive_counts, send_counts, group)
    return _SumByTurn.apply(results, source_row, destination, rows.shape[0]).to(rows.dtype)


def _run_held_experts(rows, held_ids, weights, experts, experts_per_rank):
    """``run_experts`` on one rank: ``held_ids`` [R, k] index its own experts, -1 for a choice held elsewhere."""
    # A row's experts add up in the order of their ids, not in the router's.
    held_ids, order = held_ids.sort(dim=1)
    weights = weights.gather(1, order)
    row, choice = (held_ids >= 0).nonzero(as_tuple=True)
    expert = held_ids[row, choice]
    by_expert = expert.argsort(stable=True)
    row, choice, expert = row[by_expert], choice[by_expert], expert[by_expert]
    outputs = experts(rows.index_select(0, row), torch.bincount(expert, minlength=experts_per_rank))
    sum_dtype = torch.promote_types(outputs.dtype, torch.float32)
    weighted = outputs.to(sum_dtype) * weights[row, choice, None]
    return _SumByTurn.apply(weighted, row, choice, rows.shape[0])


class _SumByTurn(torch.autograd.Function):
    """``values.new_zeros(num_rows, D).index_add(0, row, values)`` with one order: a row's values add up by ``turn``.

    ``index_add`` adds the values of one row in any order on CUDA, so its rounding differs from run to run.
    """

    @staticmethod
    def forward(ctx, values, row, turn, num_rows):
        ctx.save_for_backward(row)
        total = values.new_zeros(num_rows, *values.shape[1:])
        for same_turn in turn.argsort(stable=True).split(torch.bincount(turn).tolist()):
            total.index_add_(0, row[same_turn], values[same_turn])  # no row twice
        return total

    @staticmethod
    def backward(ctx, grad):
        (row,) = ctx.saved_tensors
        return grad.index_select(0, row), None, None, None


class _AllToAllByCounts(torch.autograd.Function):
    """All-to-all of rows with a count per rank; backward sends each row's gradient back to where it came from."""

    @staticmethod
    def forward(ctx, rows, send_counts, receive_counts, group):
        ctx.send_counts, ctx.receive_counts, ctx.group = send_counts, receive_counts, group
        received = rows.new_empty(sum(receive_counts), *rows.shape[1:])
        dist.all_to_all_single(received, rows.contiguous(), receive_counts, send_counts, group=group)
        return received

    @staticmethod
    def backward(ctx, grad):
        return _AllToAllByCounts.apply(grad, ctx.receive_counts, ctx.send_counts, ctx.group), None, None, None


def _exchange(rows, send_counts, receive_counts, group):
    return rows if group is None else _AllToAllByCounts.apply(rows, send_counts, receive_counts, group)
