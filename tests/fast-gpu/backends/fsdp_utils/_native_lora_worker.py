"""Four-rank worker for test_native_lora: native LoRA on nn.Linear and on split GroupedLinear experts, against one process.

    TinyMoE + native LoRA in one process, all samples ---------> adapters, outputs, gradients, updated adapters,
                                                                  merged weights, the base with adapters off
                                                                        ==
    load_fsdp_models at (ep, expert_fsdp), every rank reading
    the files or rank 0 broadcasting, each dp rank its sample --> the same, at every layout
    the same with --lora-forward merged, at two layouts -------> the same

    one step --> save the adapters alone at one (ep, expert_fsdp) --> load at another --> the trained adapters
    adapters valued on CPU shards (CPU offload) --> the values GPU shards get

fp32, which torch._grouped_mm takes on CUDA.
"""

import functools
import os
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from peft import LoraConfig
from safetensors.torch import save_file
from torch import nn

from miles.backends.fsdp_utils.actor import FSDPTrainRayActor
from miles.backends.fsdp_utils.checkpoint import ModelState
from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.fsdp_utils.expert_parallel import StackedExperts, run_experts
from miles.backends.fsdp_utils.hf_weight_iterator import FSDPHfWeightIterator
from miles.backends.fsdp_utils.model_backend import FSDPParallelPlan
from miles.backends.fsdp_utils.model_loader import load_fsdp_models
from miles.backends.fsdp_utils.models.grouped_linear import GroupedLinear
from miles.backends.fsdp_utils.models.native_lora import (
    adapted_modules_by_weight_name,
    get_native_lora_model,
    init_adapters,
    merge_adapter_into_weight,
)
from miles.backends.fsdp_utils.parallel import create_fsdp_parallel_state
from miles.utils.distributed_utils import init_gloo_group

NUM_EXPERTS, TOP_K, DIM, HIDDEN, RANK, ALPHA = 8, 2, 32, 16, 8, 16
TARGETS = ["proj", "up", "down"]
LORA_CONFIG = LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=TARGETS, init_lora_weights=True)
STEPS = 2
TOLERANCE = 1e-5
# (ep, expert_fsdp) on four ranks: none split; two copies of the experts; one copy sharded; one copy split four ways
EXPERT_LAYOUTS = [(1, 1), (2, 1), (2, 2), (4, 1)]


class TinyExperts(StackedExperts):
    def __init__(self):
        super().__init__(NUM_EXPERTS)
        self.up = GroupedLinear(NUM_EXPERTS, DIM, HIDDEN)
        self.down = GroupedLinear(NUM_EXPERTS, HIDDEN, DIM)

    def forward(self, rows, rows_per_expert):
        return self.down(self.up(rows, rows_per_expert).tanh(), rows_per_expert)


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(DIM, DIM)
        self.router = nn.Linear(DIM, NUM_EXPERTS)
        self.experts = TinyExperts()

    def forward(self, x):
        rows = self.proj(x).flatten(0, 1)
        weights, expert_ids = self.router(rows).softmax(dim=-1).topk(TOP_K)
        return x + run_experts(rows, expert_ids, weights, self.experts).view_as(x)


class TinyMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(TinyBlock() for _ in range(2))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def build_model():
    torch.manual_seed(0)
    model = TinyMoE()
    for module in model.modules():
        if isinstance(module, GroupedLinear):
            nn.init.normal_(module.weight, std=module.weight.shape[-1] ** -0.5)
    return model


class TinyBackend:
    """Builds the model from a seed on rank 0, or from ``files`` on every rank."""

    def __init__(self, files=None):
        self.files = files

    def load_component(self, component, *, checkpoint_path, master_dtype, materialize_weights):
        return build_model().to(master_dtype)

    def safetensors_files(self, component, *, checkpoint_path):
        return self.files

    def checkpoint_name(self, name):
        return name

    def fsdp_parallel_plan(self, model):
        return FSDPParallelPlan(no_split_modules=("TinyBlock",))


def make_args(ep_size, expert_fsdp_size, lora_forward="unmerged"):
    return Namespace(
        sequence_parallel_size=1,
        ulysses_degree=1,
        ring_algorithm="gather",
        dp_replicate_size=1,
        expert_parallel_size=ep_size,
        expert_fsdp_size=expert_fsdp_size,
        update_weight_target_modules=["transformer"],
        hf_checkpoint_components={"transformer": "transformer"},
        use_lora=True,
        lora_implementation="native",
        lora_rank=RANK,
        lora_alpha=ALPHA,
        lora_target_modules=TARGETS,
        lora_init_weights="kaiming-uniform",
        lora_forward=lora_forward,
        seed=0,
        fsdp_master_dtype="fp32",
        fsdp_reduce_dtype="fp32",
        diffusion_forward_dtype="fp32",
        fsdp_attention_backend=None,
        gradient_checkpointing=False,
        gradient_checkpointing_attention_output_cache_gib=0,
        offload_train=False,
        fsdp_frozen_params_in_forward_dtype=False,
        clip_grad=1e9,
        # small enough that the experts' merge takes several runs of experts
        update_weight_buffer_size=2 * HIDDEN * DIM * 4 * 3,
    )


@functools.cache
def make_parallel_state(ep_size, expert_fsdp_size):
    """One per layout: its process groups keep their GPU memory until the worker exits."""
    return create_fsdp_parallel_state(make_args(ep_size, expert_fsdp_size))


def make_trainer(ep_size, expert_fsdp_size, files, lora_forward="unmerged"):
    """What ``FSDPTrainRayActor._apply_step`` reads of the actor, and the parallel state."""
    args = make_args(ep_size, expert_fsdp_size, lora_forward)
    parallel_state = make_parallel_state(ep_size, expert_fsdp_size)
    pipeline_config = SimpleNamespace(postprocess_model_after_build=lambda model: None)
    models = load_fsdp_models(
        args, TinyBackend(files), pipeline_config, parallel_state, checkpoint_path="", trainable=True
    )
    model = nn.ModuleDict(models)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-2)
    return SimpleNamespace(
        args=args,
        parallel_state=parallel_state,
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        lr_scheduler=torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0),
    )


def make_sample(sample, step):
    generator = torch.Generator("cuda").manual_seed(1000 * step + sample)
    return torch.randn(1, 12, DIM, device="cuda", generator=generator)


def full(tensor):
    return gather_full_param(tensor.detach())


def assert_same(actual, expected, what):
    torch.testing.assert_close(actual, expected, atol=TOLERANCE, rtol=TOLERANCE, msg=lambda diff: f"{what}: {diff}")


def trainable(model):
    return [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]


def check_native_lora_matches_one_process(ep_size, expert_fsdp_size, files, lora_forward="unmerged"):
    label = f"ep={ep_size} expert_fsdp={expert_fsdp_size} {'files' if files else 'broadcast'} {lora_forward}"
    whole = build_model().cuda()
    get_native_lora_model(whole, LORA_CONFIG, dtype=torch.float32, merged_forward=lora_forward == "merged")
    init_adapters(whole, seed=0)
    whole_optimizer = torch.optim.AdamW([parameter for _, parameter in trainable(whole)], lr=1e-2)
    trainer = make_trainer(ep_size, expert_fsdp_size, files, lora_forward)
    model = trainer.model["transformer"]
    dp_rank, dp_size = trainer.parallel_state.dp_rank, trainer.parallel_state.dp_size

    assert [name for name, _ in trainable(model)] == [name for name, _ in trainable(whole)], label
    for (name, parameter), (_, expected) in zip(model.named_parameters(), whole.named_parameters(), strict=True):
        # the adapters start alike at every layout, and the base is the checkpoint
        assert torch.equal(full(parameter), expected.detach()), f"{label} {name} at load"

    for step in range(STEPS):
        expected_outputs = []
        for sample in range(dp_size):
            expected_outputs.append(whole(make_sample(sample, step)))
            (expected_outputs[-1].square().mean() / dp_size).backward()
        output = model(make_sample(dp_rank, step))
        output.square().mean().backward()
        assert_same(output, expected_outputs[dp_rank], f"{label} step {step} output")
        FSDPTrainRayActor._apply_step(trainer)
        for (name, parameter), (_, expected) in zip(trainable(model), trainable(whole), strict=True):
            scale = expected.grad.abs().max().clamp(min=1e-12)
            assert_same(full(parameter.grad) / scale, expected.grad / scale, f"{label} step {step} {name} gradient")
        whole_optimizer.step()
        for optimizer in (trainer.optimizer, whole_optimizer):
            optimizer.zero_grad()
    for (name, parameter), (_, expected) in zip(trainable(model), trainable(whole), strict=True):
        assert_same(full(parameter), expected.detach(), f"{label} {name} after {STEPS} steps")

    with torch.no_grad(), model.disable_adapter(), whole.disable_adapter():
        assert_same(model(make_sample(dp_rank, STEPS)), whole(make_sample(dp_rank, STEPS)), f"{label} adapters off")

    iterator = FSDPHfWeightIterator(trainer.args, model, diffusion_model_family=None)
    sent = dict(pair for unit in iterator._iter_hf_param_units() for pair in unit)
    adapted = adapted_modules_by_weight_name(whole)
    expected_sent = {
        name: (
            merge_adapter_into_weight(
                tensor,
                adapted[name].lora_A.weight,
                adapted[name].lora_B.weight,
                adapted[name].lora_scaling,
                dtype=tensor.dtype,
                max_bytes=1 << 30,
            )
            if name in adapted
            else tensor
        ).detach()
        for name, tensor in whole.state_dict().items()
        if "lora_" not in name
    }
    assert set(sent) == set(expected_sent), f"{label}: {sorted(set(sent) ^ set(expected_sent))}"
    for name, tensor in sent.items():
        assert_same(tensor, expected_sent[name], f"{label} {name} as synced")


def check_cpu_shards_start_like_gpu_shards():
    """A draw on the shard's own device would start a CPU-offloaded run from other adapters than the same seed on GPU."""
    starts = []
    for device in ("cpu", "cuda"):
        model = build_model().to(device)
        get_native_lora_model(model, LORA_CONFIG, dtype=torch.float32)
        init_adapters(model, seed=0)
        starts.append({name: tensor.cpu() for name, tensor in model.state_dict().items() if "lora_" in name})
    assert all(torch.equal(starts[0][name], starts[1][name]) for name in starts[0])


def check_adapters_load_at_another_layout(folder):
    """Adapters saved alone at one layout come back at another; a dropped or renamed adapter would restart from init."""
    for index, (saved_at, loaded_at) in enumerate([((2, 2), (4, 1)), ((4, 1), (1, 1))]):
        trainer = make_trainer(*saved_at, files=None)
        trainer.model["transformer"](make_sample(trainer.parallel_state.dp_rank, 0)).square().mean().backward()
        FSDPTrainRayActor._apply_step(trainer)
        saved = ModelState(trainer.model, lora_only=True)
        assert all(name.endswith((".lora_A.weight", ".lora_B.weight")) for name in saved.state_dict()["model"])
        dcp.save({"model": saved}, checkpoint_id=folder / f"adapters_{index}")
        expected = {name: full(parameter) for name, parameter in trainable(trainer.model)}
        assert any(name.endswith(".lora_B.weight") and tensor.any() for name, tensor in expected.items())

        resumed = make_trainer(*loaded_at, files=None)
        dcp.load({"model": ModelState(resumed.model, lora_only=True)}, checkpoint_id=folder / f"adapters_{index}")
        for name, parameter in trainable(resumed.model):
            assert torch.equal(full(parameter), expected[name]), f"{saved_at} -> {loaded_at} {name}"


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    init_gloo_group()

    folder = Path(sys.argv[1])
    if rank == 0:
        save_file(build_model().state_dict(), folder / "model.safetensors")
    dist.barrier()

    for index, layout in enumerate(EXPERT_LAYOUTS * 2):
        # Both ways the loader fills a model, at every layout.
        files = [folder / "model.safetensors"] if index >= len(EXPERT_LAYOUTS) else None
        check_native_lora_matches_one_process(*layout, files)
    for layout in [(2, 2), (4, 1)]:
        check_native_lora_matches_one_process(*layout, None, lora_forward="merged")
    check_adapters_load_at_another_layout(folder)
    check_cpu_shards_start_like_gpu_shards()

    dist.barrier()
    if rank == 0:
        print("OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
