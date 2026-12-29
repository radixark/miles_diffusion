"""Four-rank gloo worker for test_gradients; run under torch.distributed.run."""

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from miles.backends.fsdp_utils.gradients import clip_grad_norm

MAX_NORM = 0.5


def sharded_parameter(value, gradient, mesh, placements):
    parameter = torch.nn.Parameter(distribute_tensor(value, mesh, placements))
    parameter.grad = distribute_tensor(gradient, mesh, placements)
    return parameter


def check_one_mesh_is_bitwise_torch(world):
    values = [(torch.randn(8, 6), torch.randn(8, 6)) for _ in range(3)]
    ours, torchs = ([sharded_parameter(v, g, world, [Shard(0)]) for v, g in values] for _ in range(2))
    norm = clip_grad_norm(ours, MAX_NORM)
    expected = torch.nn.utils.clip_grad_norm_(torchs, MAX_NORM).full_tensor()
    assert not isinstance(norm, DTensor) and torch.equal(norm, expected)
    for parameter, expected_parameter in zip(ours, torchs, strict=True):
        assert torch.equal(parameter.grad.to_local(), expected_parameter.grad.to_local())


def check_two_meshes_match_one_process(world):
    grid = world._unflatten(0, (2, 2), ("outer", "inner"))
    values = [(torch.randn(8, 6), torch.randn(8, 6)) for _ in range(3)]
    parameters = [
        sharded_parameter(*values[0], world, [Shard(0)]),
        sharded_parameter(*values[1], grid, [Shard(1), Shard(0)]),
        torch.nn.Parameter(values[2][0]),
        torch.nn.Parameter(torch.zeros(3)),  # no gradient
    ]
    parameters[2].grad = values[2][1].clone()

    whole = [torch.nn.Parameter(value) for value, _ in values]
    for parameter, (_, gradient) in zip(whole, values, strict=True):
        parameter.grad = gradient.clone()

    expected = torch.nn.utils.clip_grad_norm_(whole, MAX_NORM)
    torch.testing.assert_close(clip_grad_norm(parameters, MAX_NORM), expected)
    for parameter, expected_parameter in zip(parameters, whole, strict=False):
        gradient = parameter.grad.full_tensor() if isinstance(parameter.grad, DTensor) else parameter.grad
        torch.testing.assert_close(gradient, expected_parameter.grad)


def main():
    dist.init_process_group("gloo")
    world = init_device_mesh("cpu", (dist.get_world_size(),), mesh_dim_names=("world",))
    torch.manual_seed(0)
    check_one_mesh_is_bitwise_torch(world)
    check_two_meshes_match_one_process(world)
    dist.barrier()
    if dist.get_rank() == 0:
        print("OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
