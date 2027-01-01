"""Two-rank FSDP: OffloadedAdamW against torch.optim.AdamW on the same gradients, bit for bit.

    AdamW           steps 1, 2 --> save ==> OffloadedAdamW load --> step 3
         ||                                                           ||
    OffloadedAdamW  steps 1, 2 --> save ==> AdamW load -----------> step 3
         |
         +-- a step adds one chunk and AdamW's temporaries to the GPU, a load never the whole state
         +-- after a step, and after sleep / wake, the moments are in pinned host memory
         +-- a step that raises leaves the optimizer all its parameters

Two parameter groups; ``one_row`` leaves rank 1 an empty shard and ``unused`` never gets a gradient.
"""

import os
import shutil
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from miles.backends.fsdp_utils import offloaded_adamw
from miles.backends.fsdp_utils.actor import FSDPTrainRayActor
from miles.backends.fsdp_utils.checkpoint import OptimizerState
from miles.utils.distributed_utils import init_gloo_group

MIB = 2**20
# Each local 1 MiB weight has 2 MiB of moments, so a chunk holds two weights.
CHUNK_BYTES = 4 * MIB


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(512, 1024, bias=False) for _ in range(16))
        self.one_row = torch.nn.Linear(512, 1, bias=False)
        self.unused = torch.nn.Linear(512, 4)


def make_trainer(mesh, optimizer_class):
    torch.manual_seed(7)
    model = Model().cuda()
    fully_shard(model, mesh=mesh)
    optimizer = optimizer_class(
        [
            {"params": model.layers.parameters(), "weight_decay": 0.1},
            {"params": [*model.one_row.parameters(), *model.unused.parameters()], "lr": 0.05},
        ],
        lr=0.01,
    )
    return model, optimizer


def set_gradients(model, seed):
    generator = torch.Generator("cuda").manual_seed(seed)
    for name, parameter in model.named_parameters():
        if not name.startswith("unused"):
            parameter.grad = torch.empty_like(parameter)
            parameter.grad.to_local().normal_(generator=generator)


def step_and_measure(model, optimizer, seed):
    """Peak GPU memory the update adds, what it leaves behind, and whether it waited for its copies to the host."""
    set_gradients(model, seed)
    # Keeps the GPU busy past the return of a step that does not wait.
    matrix = torch.ones(8192, 8192, device="cuda")
    for _ in range(20):
        matrix @ matrix
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    optimizer.step()
    waited = torch.cuda.current_stream().query()
    peak, left_behind = torch.cuda.max_memory_allocated() - before, torch.cuda.memory_allocated() - before
    optimizer.zero_grad(set_to_none=True)
    return peak, left_behind, waited


def resume_and_measure(mesh, optimizer_class, weights, checkpoint_path):
    """A trainer that loads the optimizer checkpoint, and the peak GPU memory the load adds."""
    model, optimizer = make_trainer(mesh, optimizer_class)
    model.load_state_dict(weights)
    for group in optimizer.param_groups:
        group["lr"] = 1.0
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    state = OptimizerState(model, optimizer, allowed_missing=["unused"])
    dcp.load({"optim": state}, checkpoint_id=checkpoint_path)
    return (model, optimizer), torch.cuda.max_memory_allocated() - before


def check_failed_step_keeps_every_parameter(mesh):
    """Otherwise every later step would silently train one chunk."""
    model, optimizer = make_trainer(mesh, offloaded_adamw.OffloadedAdamW)
    param_groups = optimizer.param_groups

    def fail(chunk):
        raise torch.OutOfMemoryError

    optimizer._step_chunk = fail
    set_gradients(model, seed=1)
    with pytest.raises(torch.OutOfMemoryError):
        optimizer.step()
    assert optimizer.param_groups is param_groups


def check_same_weights_and_state(plain, offloaded):
    (plain_model, plain_optimizer), (model, optimizer) = plain, offloaded
    for (name, expected), actual in zip(plain_model.named_parameters(), model.parameters(), strict=True):
        assert torch.equal(actual.to_local(), expected.to_local()), name
        expected_state, state = plain_optimizer.state.get(expected, {}), optimizer.state.get(actual, {})
        assert state.keys() == expected_state.keys(), name
        for key, value in state.items():
            if key == "step":
                assert value == expected_state[key], name
                continue
            local_value = value.to_local()
            assert torch.equal(local_value, expected_state[key].to_local().cpu()), (name, key)
            assert local_value.device.type == "cpu", (name, key)
            assert local_value.is_pinned() or not local_value.numel(), (name, key)


def sleep_and_wake(model, optimizer):
    actor = SimpleNamespace(
        args=SimpleNamespace(offload_train=True, fsdp_cpu_offload=False, optimizer_offload="between-steps"),
        optimizer=optimizer,
        ema_optimizer=None,
        actor_models_to_sleep=[model],
        frozen_models_to_sleep=[],
    )
    FSDPTrainRayActor.sleep(actor)
    FSDPTrainRayActor.wake_up(actor)


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    init_gloo_group()
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    offloaded_adamw._CHUNK_BYTES = CHUNK_BYTES

    check_failed_step_keeps_every_parameter(mesh)
    plain = make_trainer(mesh, torch.optim.AdamW)
    offloaded = make_trainer(mesh, offloaded_adamw.OffloadedAdamW)
    for seed in (1, 2):
        step_and_measure(*plain, seed)
        peak, left_behind, waited = step_and_measure(*offloaded, seed)
        # AdamW itself needs half a chunk more, for the square root of the second moment.
        assert peak <= 1.5 * CHUNK_BYTES + MIB, f"step {seed} added {peak / MIB:.1f} MiB"
        assert left_behind == 0, f"step {seed} left {left_behind / MIB:.1f} MiB"
        assert waited, "a checkpoint load could write the host copies before the step's own copies land"
        sleep_and_wake(*offloaded)
        check_same_weights_and_state(plain, offloaded)

    folder = [tempfile.mkdtemp(prefix="offloaded_adamw_") if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(folder, src=0)
    try:
        for name, trainer in (("plain", plain), ("offloaded", offloaded)):
            dcp.save({"optim": OptimizerState(*trainer)}, checkpoint_id=f"{folder[0]}/{name}")
        weights = plain[0].state_dict()
        resumed_plain, _ = resume_and_measure(mesh, torch.optim.AdamW, weights, f"{folder[0]}/offloaded")
        resumed_offloaded, peak = resume_and_measure(
            mesh, offloaded_adamw.OffloadedAdamW, weights, f"{folder[0]}/plain"
        )
        # torch creates the state to read into with one step on zero gradients, 16 MiB here; the state is 32 MiB.
        assert peak <= 16 * MIB + 1.5 * CHUNK_BYTES + MIB, f"the load added {peak / MIB:.1f} MiB"
    finally:
        dist.barrier()
        if dist.get_rank() == 0:
            shutil.rmtree(folder[0])

    for trainer in (plain, resumed_plain, resumed_offloaded):
        step_and_measure(*trainer, seed=3)
    check_same_weights_and_state(plain, resumed_offloaded)
    check_same_weights_and_state(resumed_plain, resumed_offloaded)

    dist.barrier()
    if dist.get_rank() == 0:
        print("OK")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
