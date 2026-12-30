"""Four-rank worker for test_magi2_training: MAGI-2 through the trainer's own loader and step, against one process.

    load_component in one process, the first sample ------------> VELOCITY_NORM
    load_component in one process, all samples -----------------> outputs, gradients, norms, updated weights
                                                                       ==
    load_fsdp_models at (replicas, sp, ep, expert_fsdp), each dp rank its sample --> the same, for every layout
    the same with native LoRA, merged or not, one adapter per expert --> outputs, norms, adapters; the base stays

Everything runs in float64, with the attention and the expert GEMMs written out, whose kernels stop at float32. The
kernels' own values and gradients have their tests: test_magi2_matches_sglang and test_sink_attention.
"""

import dataclasses
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from peft import LoraConfig

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[3])]
import _dummy
from _expert_parallel_training_worker import EXPERT_LAYOUTS, MAX_NORM, SP_LAYOUTS, make_args, make_parallel_state

from miles.backends.fsdp_utils import mixed_precision
from miles.backends.fsdp_utils.actor import FSDPTrainRayActor
from miles.backends.fsdp_utils.configs.magi2 import Magi2TrainPipelineConfig
from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.fsdp_utils.model_backend import MilesModelBackend
from miles.backends.fsdp_utils.model_loader import load_fsdp_models
from miles.backends.fsdp_utils.models import native_lora
from miles.backends.fsdp_utils.models.native.magi2 import attention, loading, modeling, parallel_plan
from miles.utils.distributed_utils import init_gloo_group

CONFIG = dict(
    num_layers=3,
    hidden_size=64,
    num_attention_heads=8,
    num_query_groups=4,
    head_dim=16,
    dense_intermediate_size=48,
    mm_layers=(0, 2),
    moe_layers=(1, 2),
    split_merge_intermediate_size=32,
    moe_num_heads=4,
    moe_num_experts=4,
    moe_top_k=2,
    moe_expert_intermediate_size=12,
    moe_shared_expert_intermediate_size=16,
    moe_modality_expert_intermediate_size=16,
    text_in_channels=24,
)
STEPS = 2
# of the first sample, from the code that gives sglang's velocity bit for bit on the real kernels
VELOCITY_NORM = 63.18601599977578
GATHER_LAYOUTS = [sp_layout for sp_layout in SP_LAYOUTS if sp_layout[2] == "gather"]
# (replicas, SP layout, ep, expert_fsdp)
LAYOUTS = [(1, sp_layout, *experts) for sp_layout in GATHER_LAYOUTS for experts in EXPERT_LAYOUTS]
LAYOUTS += [
    (2, sp_layout, *experts) for sp_layout in GATHER_LAYOUTS if sp_layout[0] <= 2 for experts in EXPERT_LAYOUTS
]


def attend_in_float64(query, key, value, sinks):
    """The kernels' contract (sink_attention), as an explicit softmax."""
    key, value = (x.repeat_interleave(query.shape[2] // x.shape[2], dim=2) for x in (key, value))
    logits = torch.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
    sink_logits = sinks[None, :, None, None].expand(*logits.shape[:3], 1)
    probabilities = torch.cat([logits, sink_logits], dim=-1).softmax(dim=-1)[..., :-1]
    return torch.einsum("bhqk,bkhd->bqhd", probabilities, value)


def grouped_linear_in_float64(rows, weights, rows_per_expert):
    by_expert = zip(rows.split(rows_per_expert.tolist()), weights, strict=True)
    return torch.cat([expert_rows @ weight.T for expert_rows, weight in by_expert])


def run_everything_in_float64():
    mixed_precision._SUPPORTED_DTYPES["fp64"] = torch.float64
    modeling.HIDDEN_DTYPE = modeling.WIDE_DTYPE = torch.float64
    modeling._grouped_linear = grouped_linear_in_float64
    attention.select_sink_attention = lambda backend: attend_in_float64
    plan = dataclasses.replace(parallel_plan.FSDP_PARALLEL_PLAN, param_dtype_patterns={})
    parallel_plan.FSDP_PARALLEL_PLAN = loading.FSDP_PARALLEL_PLAN = plan
    MilesModelBackend.fsdp_parallel_plan = lambda self, model: plan
    native_lora.adapter_param_dtype_patterns = lambda model: {}  # the adapters too


def make_trainer(checkpoint_path, *layout, lora_forward=None):
    """What ``FSDPTrainRayActor._apply_step`` reads of the actor, and the parallel state; LoRA unless
    ``lora_forward`` is None."""
    args, parallel_state = make_args(*layout), make_parallel_state(*layout)
    args.fsdp_attention_backend = _dummy.ATTENTION_BACKEND
    args.use_lora, args.lora_implementation = lora_forward is not None, "native"
    args.lora_forward, args.lora_rank, args.lora_alpha = lora_forward, LORA.r, LORA.lora_alpha
    args.lora_target_modules, args.seed, args.lora_init_weights = sorted(LORA.target_modules), 0, "gaussian"
    config = SimpleNamespace(
        model_package="miles.backends.fsdp_utils.models.native.magi2",
        postprocess_model_after_build=lambda model: None,
    )
    models = load_fsdp_models(
        args, MilesModelBackend(config), config, parallel_state, checkpoint_path=str(checkpoint_path), trainable=True
    )
    model = torch.nn.ModuleDict(models)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    return SimpleNamespace(
        args=args,
        parallel_state=parallel_state,
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        lr_scheduler=torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0),
    )


def sample_inputs(sample, step):
    """Samples differ in length and content; sample 1 has neither reference rows nor padding. Each is a multiple of 4."""
    references, padding = (0, 0) if sample == 1 else (9, 3)
    return _dummy.packed_inputs(
        num_video=61 + 8 * sample,
        num_audio=9,
        num_text=10,
        num_reference=references,
        num_padding=padding,
        text_channels=CONFIG["text_in_channels"],
        seed=100 * step + sample,
    )


def loss_of(velocity):
    return velocity.square().mean()


def assert_same(actual, expected, what):
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9, msg=lambda diff: f"{what}: {diff}")


def load_whole(checkpoint_path):
    model = loading.load_component(
        "transformer", checkpoint_path=str(checkpoint_path), master_dtype=torch.float64, materialize_weights=True
    ).cuda()
    attention.set_attention_backend(model, _dummy.ATTENTION_BACKEND)
    return model


def check_velocity(checkpoint_path):
    velocity = load_whole(checkpoint_path)(**sample_inputs(sample=0, step=0))
    torch.testing.assert_close(velocity.norm().item(), VELOCITY_NORM, rtol=1e-11, atol=0)


def check_training_matches_one_process(checkpoint_path, *layout):
    whole = load_whole(checkpoint_path)
    whole_optimizer = torch.optim.AdamW(whole.parameters(), lr=1e-2)
    trainer = make_trainer(checkpoint_path, *layout)
    model = trainer.model["transformer"]
    dp_rank, dp_size = trainer.parallel_state.dp_rank, trainer.parallel_state.dp_size

    for step in range(STEPS):
        for sample in range(dp_size):
            expected = whole(**sample_inputs(sample, step))
            (loss_of(expected) / dp_size).backward()
            if sample == dp_rank:
                output = model(**sample_inputs(sample, step))
                assert_same(output, expected, f"{layout} step {step} output")
                loss_of(output).backward()

        norm = FSDPTrainRayActor._apply_step(trainer)
        expected_norm = torch.nn.utils.clip_grad_norm_(whole.parameters(), MAX_NORM)
        assert expected_norm > MAX_NORM
        assert_same(norm, expected_norm, f"{layout} step {step} gradient norm")
        for (name, parameter), expected in zip(model.named_parameters(), whole.parameters(), strict=True):
            assert expected.grad.any(), f"{name} gets no gradient"
            scale = expected.grad.abs().max()
            gradient = gather_full_param(parameter.grad.detach())
            assert_same(gradient / scale, expected.grad / scale, f"{layout} step {step} {name} gradient")
        whole_optimizer.step()
        for optimizer in (trainer.optimizer, whole_optimizer):
            optimizer.zero_grad()

    for (name, parameter), expected in zip(model.named_parameters(), whole.parameters(), strict=True):
        assert_same(gather_full_param(parameter.detach()), expected, f"{layout} {name}")


# a GroupedLinear's rank is a multiple of 8
LORA = LoraConfig(
    r=8, lora_alpha=24, target_modules=Magi2TrainPipelineConfig.lora_target_modules, init_lora_weights="gaussian"
)
# (--lora-forward, replicas, SP layout, ep, expert_fsdp)
LORA_LAYOUTS = [
    ("merged", 1, (1, 1, "gather"), 4, 1),
    ("merged", 1, (4, 2, "gather"), 2, 2),
    ("merged", 2, (2, 2, "gather"), 4, 1),
    ("merged", 1, (2, 1, "gather"), 1, 1),
    ("unmerged", 1, (4, 2, "gather"), 2, 2),
    ("unmerged", 1, (2, 1, "gather"), 1, 1),
]


def check_lora_training_matches_one_process(checkpoint_path, lora_forward, *layout):
    """The adapters alone train, one per expert; ``lora_A`` moves from the second step on, once ``lora_B`` is not zero."""
    whole = native_lora.get_native_lora_model(
        load_whole(checkpoint_path), LORA, dtype=torch.float64, merged_forward=lora_forward == "merged"
    )
    native_lora.init_adapters(whole, seed=0)
    trained = {name: p for name, p in whole.named_parameters() if p.requires_grad}
    assert all("lora_" in name for name in trained) and any("experts.W_down.lora_A" in name for name in trained)
    whole_optimizer = torch.optim.AdamW(trained.values(), lr=1e-2)
    trainer = make_trainer(checkpoint_path, *layout, lora_forward=lora_forward)
    model = trainer.model["transformer"]
    base = {name: gather_full_param(p.detach()).clone() for name, p in model.named_parameters() if not p.requires_grad}
    dp_rank, dp_size = trainer.parallel_state.dp_rank, trainer.parallel_state.dp_size

    for step in range(STEPS + 1):
        for sample in range(dp_size):
            expected = whole(**sample_inputs(sample, step))
            (loss_of(expected) / dp_size).backward()
            if sample == dp_rank:
                output = model(**sample_inputs(sample, step))
                assert_same(output, expected, f"LoRA {lora_forward} {layout} step {step} output")
                loss_of(output).backward()
        norm = FSDPTrainRayActor._apply_step(trainer)
        assert_same(
            norm,
            torch.nn.utils.clip_grad_norm_(trained.values(), MAX_NORM),
            f"LoRA {lora_forward} {layout} step {step} norm",
        )
        whole_optimizer.step()
        for optimizer in (trainer.optimizer, whole_optimizer):
            optimizer.zero_grad()

    for name, parameter in model.named_parameters():
        full = gather_full_param(parameter.detach())
        if name in trained:
            assert full.any(), f"{name} did not move"
            assert_same(full, trained[name], f"LoRA {lora_forward} {layout} {name}")
        else:
            assert torch.equal(full, base[name]), f"{name} is frozen and moved"
    with torch.no_grad(), model.disable_adapter():
        assert_same(
            model(**sample_inputs(dp_rank, 0)), load_whole(checkpoint_path)(**sample_inputs(dp_rank, 0)), "base"
        )


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    init_gloo_group()
    run_everything_in_float64()

    checkpoint_path = Path(sys.argv[1])
    if rank == 0:
        _dummy.save_checkpoint(checkpoint_path, CONFIG)
    dist.barrier()
    check_velocity(checkpoint_path)
    for layout in LAYOUTS:
        check_training_matches_one_process(checkpoint_path, *layout)
    for layout in LORA_LAYOUTS:
        check_lora_training_matches_one_process(checkpoint_path, *layout)

    dist.barrier()
    if rank == 0:
        print("OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
