"""Four-rank worker for test_expert_parallel_training: the trainer's own loader and step against one process.

    TinyMoE in one process, all samples --------------------> outputs, gradients, norms, updated weights
                                                                    ==
    load_fsdp_models at (replicas, sp, ep, expert_fsdp),
    each dp rank its sample ---------------------------------> the same, for every SP layout x expert layout

    one step --> save at one (replicas, sp, ep, expert_fsdp) --> load at another --> sleep, wake --> the same next step

    weight sync at (replicas, sp, ep) --> each rank's share of the experts, every other weight whole

fp64, except the rotating ring, whose flash kernel runs in bf16: there only the first step is compared, before its
update, loosely.
"""

import functools
import itertools
import os
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from diffusers.models._modeling_parallel import ContextParallelInput, ContextParallelOutput
from safetensors.torch import save_file
from torch import nn
from torch.utils.checkpoint import checkpoint

from miles.backends.fsdp_utils import mixed_precision
from miles.backends.fsdp_utils.actor import FSDPTrainRayActor
from miles.backends.fsdp_utils.checkpoint import ModelState, OptimizerState
from miles.backends.fsdp_utils.device_move import move_model, move_optimizer
from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.fsdp_utils.expert_parallel import StackedExperts, run_experts
from miles.backends.fsdp_utils.hf_weight_iterator import FSDPHfWeightIterator
from miles.backends.fsdp_utils.model_backend import FSDPParallelPlan
from miles.backends.fsdp_utils.model_loader import load_fsdp_models
from miles.backends.fsdp_utils.parallel import create_fsdp_parallel_state
from miles.backends.fsdp_utils.sequence_parallel.attention import usp_attention
from miles.backends.fsdp_utils.sequence_parallel.plan import SequenceParallelPlan
from miles.utils.distributed_utils import init_gloo_group

# The process groups of every layout stay alive until the worker exits. With NVLS they would take all multicast slots
# of the NVSwitch, which the CI jobs on the host's other GPUs share. NCCL reads this at its first communicator.
os.environ["NCCL_NVLS_ENABLE"] = "0"

NUM_EXPERTS, TOP_K, DIM, HIDDEN, HEADS = 8, 2, 32, 12, 4
MAX_NORM = 0.1
STEPS = 3
# (sp, ulysses, ring algorithm)
SP_LAYOUTS = [
    (1, 1, "gather"),
    (2, 2, "gather"),
    (2, 1, "gather"),
    (4, 4, "gather"),
    (4, 1, "gather"),
    (4, 2, "gather"),
    (2, 1, "rotate"),
    (4, 1, "rotate"),
    (4, 2, "rotate"),
]
# (ep, expert_fsdp) on four ranks: none split; two copies of the experts; one copy sharded; one copy split four ways
EXPERT_LAYOUTS = [(1, 1), (2, 1), (2, 2), (4, 1)]
# (replicas, SP layout, ep, expert_fsdp): an SP group stays inside one replica of the dense parameters, while the
# experts take their own layout: with two replicas, one copy of the experts spans both, or an EP group does.
LAYOUTS = [(1, sp_layout, *experts) for sp_layout in SP_LAYOUTS for experts in EXPERT_LAYOUTS]
LAYOUTS += [
    (2, sp_layout, *experts) for sp_layout in SP_LAYOUTS if sp_layout[0] <= 2 for experts in EXPERT_LAYOUTS[1:]
]


class TinyExperts(StackedExperts):
    def __init__(self):
        super().__init__(NUM_EXPERTS)
        self.up = nn.Parameter(torch.randn(NUM_EXPERTS, DIM, HIDDEN) / DIM**0.5)
        self.down = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN, DIM) / HIDDEN**0.5)

    def forward(self, rows, rows_per_expert):
        by_expert = zip(rows.split(rows_per_expert.tolist()), self.held(self.up), self.held(self.down), strict=True)
        return torch.cat([(expert_rows @ up).tanh() @ down for expert_rows, up, down in by_expert])


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.router = nn.Linear(DIM, NUM_EXPERTS)
        self.experts = TinyExperts()
        self.attention = usp_attention
        self.attention_dtype = torch.float64

    def forward(self, x):
        qkv = self.qkv(x).unflatten(-1, (3, HEADS, DIM // HEADS)).to(self.attention_dtype)
        x = x + self.attention(*qkv.unbind(2)).flatten(2).to(x.dtype)
        rows = x.flatten(0, 1)
        weights, expert_ids = self.router(rows).softmax(dim=-1).topk(TOP_K)
        return x + run_experts(rows, expert_ids, weights, self.experts).view_as(x)


class TinyMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(DIM, DIM)
        self.blocks = nn.ModuleList(TinyBlock() for _ in range(2))
        self.output = nn.Linear(DIM, DIM)
        self.gradient_checkpointing = False

    def forward(self, x):
        x = self.input(x)
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False) if self.gradient_checkpointing else block(x)
        return self.output(x)


class TinyBackend:
    """Builds the model from a seed on rank 0, or from ``files`` on every rank."""

    def __init__(self, attention_dtype, files=None):
        self.attention_dtype = attention_dtype
        self.files = files

    def load_component(self, component, *, checkpoint_path, master_dtype, materialize_weights):
        torch.manual_seed(0)
        model = TinyMoE().to(master_dtype)
        for block in model.blocks:
            block.attention_dtype = self.attention_dtype
        return model

    def safetensors_files(self, component, *, checkpoint_path):
        return self.files

    def enable_gradient_checkpointing(self, model):
        model.gradient_checkpointing = True

    def fsdp_parallel_plan(self, model):
        return FSDPParallelPlan(no_split_modules=("TinyBlock",))

    def sequence_parallel_plan(self, model):
        boundaries = {
            "blocks.0": {"x": ContextParallelInput(split_dim=1, expected_dims=3)},
            "blocks.1": ContextParallelOutput(gather_dim=1, expected_dims=3),
        }
        return SequenceParallelPlan(boundaries=boundaries, num_attention_heads=HEADS)

    def install_sequence_parallel_attention(self, model, parallel_state):
        groups = dict(ulysses_group=parallel_state.ulysses_group, ring_group=parallel_state.ring_group)
        for block in model.blocks:
            block.attention = functools.partial(usp_attention, ring_algorithm=parallel_state.ring_algorithm, **groups)


def make_args(dp_replicate, sp_layout, ep_size, expert_fsdp_size):
    sp_size, ulysses_degree, ring_algorithm = sp_layout
    return Namespace(
        sequence_parallel_size=sp_size,
        ulysses_degree=ulysses_degree,
        ring_algorithm=ring_algorithm,
        dp_replicate_size=dp_replicate,
        expert_parallel_size=ep_size,
        expert_fsdp_size=expert_fsdp_size,
        update_weight_target_modules=["transformer"],
        hf_checkpoint_components={"transformer": "transformer"},
        use_lora=False,
        fsdp_master_dtype="fp64",
        fsdp_reduce_dtype="fp64",
        diffusion_forward_dtype="fp64",
        fsdp_attention_backend=None,
        gradient_checkpointing=True,
        gradient_checkpointing_attention_output_cache_gib=0,
        offload_train=False,
        fsdp_frozen_params_in_forward_dtype=False,
        clip_grad=MAX_NORM,
    )


@functools.cache
def make_parallel_state(dp_replicate, sp_layout, ep_size, expert_fsdp_size):
    """One per layout: its process groups keep their GPU memory until the worker exits."""
    return create_fsdp_parallel_state(make_args(dp_replicate, sp_layout, ep_size, expert_fsdp_size))


def make_trainer(dp_replicate, sp_layout, ep_size, expert_fsdp_size, attention_dtype=torch.float64, files=None):
    """What ``FSDPTrainRayActor._apply_step`` reads of the actor, and the parallel state."""
    args = make_args(dp_replicate, sp_layout, ep_size, expert_fsdp_size)
    parallel_state = make_parallel_state(dp_replicate, sp_layout, ep_size, expert_fsdp_size)
    pipeline_config = SimpleNamespace(postprocess_model_after_build=lambda model: None)
    models = load_fsdp_models(
        args, TinyBackend(attention_dtype, files), pipeline_config, parallel_state, checkpoint_path="", trainable=True
    )
    model = nn.ModuleDict(models)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    return SimpleNamespace(
        args=args,
        parallel_state=parallel_state,
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        lr_scheduler=torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0),
    )


def make_micro_batches(sample, step, lengths):
    generator = torch.Generator("cuda").manual_seed(1000 * step + sample)
    return [torch.randn(1, length, DIM, device="cuda", generator=generator) for length in lengths]


def backward_samples(model, samples, step, lengths):
    """Accumulate the mean loss over ``samples``; returns their outputs."""
    outputs = []
    for sample in samples:
        for x in make_micro_batches(sample, step, lengths):
            outputs.append(model(x))
            (outputs[-1].square().mean() / len(lengths) / len(samples)).backward()
    return outputs


def full(tensor):
    return gather_full_param(tensor.detach())


def assert_same(actual, expected, tolerance, what):
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance, msg=lambda diff: f"{what}: {diff}")


def check_training_matches_one_process(dp_replicate, sp_layout, ep_size, expert_fsdp_size, files):
    sp_size, _, ring_algorithm = sp_layout
    rotates = ring_algorithm == "rotate"
    attention_dtype = torch.bfloat16 if rotates else torch.float64
    lengths = (16, 32) if rotates else (10, 7)  # a rotating ring needs shards of one length
    tolerance = 3e-2 if rotates else 1e-9
    label = f"replicas={dp_replicate} sp={sp_layout} ep={ep_size} expert_fsdp={expert_fsdp_size}"

    whole = TinyBackend(attention_dtype).load_component(
        "", checkpoint_path="", master_dtype=torch.float64, materialize_weights=True
    )
    whole.cuda()
    whole_optimizer = torch.optim.AdamW(whole.parameters(), lr=1e-2)
    trainer = make_trainer(dp_replicate, sp_layout, ep_size, expert_fsdp_size, attention_dtype, files)
    model = trainer.model["transformer"]
    dp_rank, dp_size = trainer.parallel_state.dp_rank, trainer.parallel_state.dp_size
    # A model that is not split gives the same numbers.
    for block in model.blocks:
        assert (block.experts.ep_group is not None) == (ep_size > 1), label
        assert (block.attention is not usp_attention) == (sp_size > 1), label

    for step in range(1 if rotates else STEPS):
        expected_outputs = backward_samples(whole, range(dp_size), step, lengths)
        outputs = backward_samples(model, [dp_rank], step, lengths)
        for output, expected in zip(outputs, expected_outputs[dp_rank * len(lengths) :], strict=False):
            assert_same(output, expected, tolerance, f"{label} step {step} output")

        norm = FSDPTrainRayActor._apply_step(trainer)
        expected_norm = torch.nn.utils.clip_grad_norm_(whole.parameters(), MAX_NORM)
        assert expected_norm > MAX_NORM
        assert_same(norm, expected_norm, tolerance, f"{label} step {step} gradient norm")
        for (name, parameter), expected in zip(model.named_parameters(), whole.parameters(), strict=True):
            scale = expected.grad.abs().max()
            assert_same(full(parameter.grad) / scale, expected.grad / scale, tolerance, f"{label} {name} gradient")
        whole_optimizer.step()
        for optimizer in (trainer.optimizer, whole_optimizer):
            optimizer.zero_grad()

    if not rotates:
        for (name, parameter), expected in zip(model.named_parameters(), whole.parameters(), strict=True):
            assert_same(full(parameter), expected, tolerance, f"{label} {name}")


def step_once(trainer, step):
    backward_samples(trainer.model["transformer"], [0], step, lengths=(8,))
    FSDPTrainRayActor._apply_step(trainer)
    trainer.optimizer.zero_grad()
    return {name: full(parameter) for name, parameter in trainer.model.named_parameters()}


def check_checkpoint_loads_at_another_layout(folder):
    """Save after a step at one (replicas, sp, ep); a trainer at another takes the same next step, also after a sleep."""
    layouts = [
        (1, (1, 1, "gather"), 4, 1),
        (1, (4, 2, "gather"), 2, 2),
        (1, (2, 2, "gather"), 1, 1),
        (1, (2, 2, "gather"), 2, 1),
        (2, (2, 2, "gather"), 4, 1),
    ]
    for index, (saved_at, loaded_at) in enumerate(itertools.permutations(layouts, 2)):
        trainer = make_trainer(*saved_at)
        step_once(trainer, step=0)
        path = folder / str(index)
        dcp.save({"model": ModelState(trainer.model)}, checkpoint_id=path / "model")
        dcp.save({"optim": OptimizerState(trainer.model, trainer.optimizer)}, checkpoint_id=path / "optim")
        expected = step_once(trainer, step=1)

        resumed = make_trainer(*loaded_at)
        dcp.load({"model": ModelState(resumed.model)}, checkpoint_id=path / "model")
        dcp.load({"optim": OptimizerState(resumed.model, resumed.optimizer)}, checkpoint_id=path / "optim")
        for device in ("cpu", "cuda"):
            move_model(resumed.model["transformer"], device)
            move_optimizer(resumed.optimizer, device)
        for name, parameter in step_once(resumed, step=1).items():
            assert_same(parameter, expected[name], 1e-9, f"{saved_at} -> {loaded_at} {name}")


def check_weight_sync_sends_each_rank_its_experts():
    for layout in [(1, (4, 2, "gather"), 4, 1), (1, (2, 1, "gather"), 2, 2), (2, (2, 2, "gather"), 2, 1)]:
        trainer = make_trainer(*layout)
        step_once(trainer, step=0)
        model = trainer.model["transformer"]
        trainer.args.update_weight_buffer_size = 4096  # several buckets, gathered ahead
        iterator = FSDPHfWeightIterator(trainer.args, model, diffusion_model_family=None)
        sent = {name: tensor for bucket in iterator.iter_hf_weights() for name, tensor in bucket}
        ep_group = model.blocks[0].experts.ep_group
        for name, parameter in model.state_dict().items():
            expected = full(parameter)
            if ".experts." in name:
                expected = expected.chunk(dist.get_world_size(ep_group))[dist.get_rank(ep_group)]
            assert torch.equal(sent.pop(name), expected), f"{layout} {name}"
        assert not sent, f"{layout}: {list(sent)}"


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    init_gloo_group()
    torch.set_default_dtype(torch.float64)
    mixed_precision._SUPPORTED_DTYPES["fp64"] = torch.float64

    folder = Path(sys.argv[1])
    if rank == 0:
        torch.manual_seed(0)
        save_file(TinyMoE().state_dict(), folder / "model.safetensors")
    dist.barrier()

    for index, layout in enumerate(LAYOUTS):
        # Alternate the two ways the loader fills a model.
        files = [folder / "model.safetensors"] if index % 2 else None
        check_training_matches_one_process(*layout, files)
    check_checkpoint_loads_at_another_layout(folder)
    check_weight_sync_sends_each_rank_its_experts()

    dist.barrier()
    if rank == 0:
        print("OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
