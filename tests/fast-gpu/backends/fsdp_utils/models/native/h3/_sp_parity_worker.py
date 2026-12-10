"""Worker for the native H3 DiT under sequence parallelism against the same model without it.

Launched by ``test_h3_sequence_parallel.py``, one process per sequence-parallel rank. Every rank builds the same
tiny model and the same packed batch, as the SP ranks of one DP rank do in the trainer, runs it once whole and once
through its SP plan, and compares the gathered outputs and the parameter gradients.
"""

import argparse
import copy
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from miles.backends.fsdp_utils.models.native.h3 import modeling, parallel_plan
from miles.backends.fsdp_utils.parallel import build_sp_groups
from miles.backends.fsdp_utils.sequence_parallel.plan import apply_sequence_parallel

# 8 heads, so every Ulysses degree up to 8 divides them; the release has 56.
TINY = dict(
    num_attention_heads=8,
    attention_head_dim=16,
    hidden_size=48,
    num_layers=3,
    num_refiner_layers=1,
    ffn_dim=64,
    in_channels=24,
    audio_in_channels=32,
    patch_size=(1, 2, 2),
    text_dim=8,
    freq_dim=8,
    time_embed_hidden_dim=40,
    time_embed_dim=24,
    rope_freq_dim=2,
)
FP32_MODULES = ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out")
# Largest difference allowed, as a share of the tensor's largest value. A shard's rows go through the same layers in
# smaller matrix products, whose rounding can differ in the last float32 bit; the gradients are also sums over ranks,
# in the production dtype (one bf16 step of the largest term is 2^-8).
FORWARD_BOUND = {"fp32": 1e-5, "bf16": 2e-2}
GRAD_BOUND = {"fp32": 1e-4, "bf16": 2e-2}


def _model(dtype, device):
    torch.manual_seed(7)
    model = modeling.H3Transformer(**TINY)
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    for name, parameter in model.named_parameters():
        parameter.data = parameter.data.to(torch.float32 if name.startswith(FP32_MODULES) else dtype)
    modeling.enable_gradient_checkpointing(model)
    return model.to(device)


def _inputs(rows, dtype, device):
    """A packed sequence of ``rows`` rows: about half video, a quarter audio, the rest text, interleaved."""
    generator = torch.Generator().manual_seed(11)
    order = torch.randperm(rows, generator=generator)
    num_video, num_audio = rows // 2, rows // 4
    video_indices, audio_indices, text_indices = (
        order[:num_video],
        order[num_video : num_video + num_audio],
        order[num_video + num_audio :],
    )
    token_tags = torch.empty(rows, dtype=torch.long)
    token_tags[video_indices], token_tags[text_indices], token_tags[audio_indices] = 0, 1, 2
    inputs = dict(
        hidden_states=torch.randn(1, num_video, 96, generator=generator).to(dtype),
        audio_hidden_states=torch.randn(1, num_audio, 32, generator=generator).to(dtype),
        encoder_hidden_states=torch.randn(1, len(text_indices), 8, generator=generator).to(dtype),
        timestep=torch.tensor([0.3, 0.7]).to(dtype),
        timestep_indices=torch.randint(2, (rows,), generator=generator),
        token_tags=token_tags,
        position_ids=torch.randint(6, (rows, 3), generator=generator).float(),
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
    )
    return {name: tensor.to(device) for name, tensor in inputs.items()}


def _forward_backward(model, inputs):
    outputs = model(**inputs)
    sum(output.float().square().sum() for output in outputs).backward()
    return [output.detach() for output in outputs], {name: p.grad.detach() for name, p in model.named_parameters()}


def _largest_difference(actual, expected):
    """The largest absolute difference, over every rank."""
    difference = (actual.float() - expected.float()).abs().max()
    dist.all_reduce(difference, op=dist.ReduceOp.MAX)
    return difference.item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ulysses-degree", type=int, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    sp_size = dist.get_world_size()
    sp_mesh = init_device_mesh("cuda", (sp_size,), mesh_dim_names=("sp",))
    ulysses_group, ring_group = build_sp_groups(sp_mesh, sp_size // args.ulysses_degree, args.ulysses_degree)
    state = SimpleNamespace(
        get_mesh=lambda name: sp_mesh,
        ulysses_degree=args.ulysses_degree,
        ulysses_group=ulysses_group,
        ring_group=ring_group,
        ring_algorithm="gather",
    )

    whole = _model(dtype, device)
    sharded = copy.deepcopy(whole)
    apply_sequence_parallel(
        sharded,
        state,
        parallel_plan.sequence_parallel_plan(sharded),
        parallel_plan.install_sequence_parallel_attention,
    )
    inputs = _inputs(args.rows, dtype, device)
    topology = f"sp{sp_size}-u{args.ulysses_degree}r{sp_size // args.ulysses_degree} rows={args.rows} {args.dtype}"

    expected_outputs, expected_grads = _forward_backward(whole, inputs)
    outputs, grads = _forward_backward(sharded, inputs)

    # Every rank holds the whole gathered output.
    for name, actual, expected in zip(("video", "audio"), outputs, expected_outputs, strict=True):
        assert actual.shape == expected.shape, name
        share = _largest_difference(actual, expected) / expected.float().abs().max().item()
        if dist.get_rank() == 0:
            print(f"{topology} forward {name}: off by {share:.2e} of the largest", flush=True)
        assert share <= FORWARD_BOUND[args.dtype], f"{topology} forward {name} is off by {share:.2e} of its largest"

    # A rank's gradient is its shard's share times sp (the gather's backward sums over the group), so the mean over
    # the group, which is what FSDP's reduce over the dp x sp mesh takes, is the unsharded gradient.
    worst = 0.0
    for name, expected in expected_grads.items():
        mean = grads[name].float()
        dist.all_reduce(mean)
        mean = mean / sp_size
        largest = expected.float().abs().max().item()
        assert largest > 0, name
        share = (mean - expected.float()).abs().max().item() / largest
        worst = max(worst, share)
        assert share <= GRAD_BOUND[args.dtype], f"{topology} gradient of {name} is off by {share:.2e} of its largest"
    if dist.get_rank() == 0:
        print(
            f"{topology} gradients: worst={worst:.2e} of the largest (bound {GRAD_BOUND[args.dtype]:.0e})", flush=True
        )
        print(f"{topology}: PASS", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
