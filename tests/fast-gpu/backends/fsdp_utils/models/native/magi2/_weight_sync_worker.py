"""Four-rank worker for test_magi2_weight_sync: the trainer's weights synced into sglang-diffusion's MAGI-2 on the
same GPUs, as a colocated update does.

    checkpoint ──► trainer at sp = ep = 4 ──► a step ──► its weight sync ──► sglang-diffusion at sp = ep = 4
                                                                                        │
                   the trainer's velocity  ==  sglang-diffusion's, bit for bit  ◄──────┘
                   another step, synced without one tensor  ──►  the velocities differ
    a LoRA trainer, two steps ──► its merged weights ──► sglang-diffusion, bit for bit again
    trainers at ep = 2 x expert_fsdp = 2 and at ep = 1 ──► every expert ──► each engine rank keeps its heads' rows;
                                                                         velocities bit for bit again
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from sglang.multimodal_gen.runtime.distributed import parallel_state
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import load_magi2_base_dit
from sglang.multimodal_gen.runtime.post_training import weights_updater

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[3])]
import _dummy
from _expert_parallel_training_worker import make_args, make_parallel_state

from miles.backends.fsdp_utils.actor import FSDPTrainRayActor
from miles.backends.fsdp_utils.configs.magi2 import Magi2TrainPipelineConfig
from miles.backends.fsdp_utils.hf_weight_iterator import FSDPHfWeightIterator
from miles.backends.fsdp_utils.model_backend import MilesModelBackend
from miles.backends.fsdp_utils.model_loader import load_fsdp_models
from miles.utils.distributed_utils import init_gloo_group

LAYOUT = (1, (4, 4, "gather"), 4, 1)  # (replicas, SP layout, ep, expert_fsdp)
SKIPPED = "blocks.1.mlp.moe_mlp.experts.w2"
ROW_SPLIT_PARAM_SUFFIXES = (".moe_mlp.experts.w13_weight", ".moe_mlp.experts.w2", ".moe_mlp.router.gate")


def packed_inputs(seed):
    """12752 rows, a multiple of sglang-diffusion's SP size. At SP 4 with 8372 rows or fewer the two already differ before
    any training, by rounding in the MoE layers; no video is that short."""
    return _dummy.packed_inputs(num_video=12480, num_padding=2, seed=seed)


def make_trainer(checkpoint_path, use_lora=False, layout=LAYOUT):
    """What ``FSDPTrainRayActor._apply_step`` reads of the actor, in the mixed precision sglang-diffusion matches."""
    args = make_args(*layout)
    args.fsdp_master_dtype = args.fsdp_reduce_dtype = "fp32"
    args.diffusion_forward_dtype = "bf16"
    args.fsdp_attention_backend = _dummy.ATTENTION_BACKEND
    args.update_weight_buffer_size = 256 << 20
    args.use_lora, args.lora_rank, args.lora_alpha, args.seed = use_lora, 8, 16, 0
    args.lora_implementation, args.lora_forward, args.lora_init_weights = "native", "merged", "gaussian"
    args.lora_target_modules = Magi2TrainPipelineConfig.lora_target_modules
    args.fsdp_frozen_params_in_forward_dtype = use_lora
    config = SimpleNamespace(
        model_package="miles.backends.fsdp_utils.models.native.magi2",
        postprocess_model_after_build=lambda model: None,
    )
    models = load_fsdp_models(
        args,
        MilesModelBackend(config),
        config,
        make_parallel_state(*layout),
        checkpoint_path=str(checkpoint_path),
        trainable=True,
    )
    model = torch.nn.ModuleDict(models)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    return SimpleNamespace(
        args=args,
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        lr_scheduler=torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0),
    )


def step(trainer, inputs):
    trainer.model["transformer"](**inputs).square().mean().backward()
    FSDPTrainRayActor._apply_step(trainer)
    trainer.optimizer.zero_grad()


def slice_engine_rank_rows(name, tensor):
    """What this engine rank keeps of a sent tensor: of an expert one, the rows of its own heads."""
    if not name.endswith(ROW_SPLIT_PARAM_SUFFIXES):
        return tensor
    group = parallel_state.get_sp_group().ulysses_group
    return tensor.chunk(dist.get_world_size(group))[dist.get_rank(group)]


def sync(trainer, engine, skip=None):
    """The trainer's buckets through sglang-diffusion's update of a module, one update each; returns what this engine
    rank keeps of what was sent."""
    iterator = FSDPHfWeightIterator(trainer.args, trainer.model["transformer"], diffusion_model_family="magi2")
    kept = {}
    for bucket in iterator.iter_hf_weights():
        bucket = [(name, tensor) for name, tensor in bucket if name != skip]
        kept.update({name: slice_engine_rank_rows(name, tensor).clone() for name, tensor in bucket})
        weights_updater._load_weights_into_module(engine, iter(bucket))
    engine.refresh_weight_derived_caches(weights_path=None)
    return kept


def shapes_and_dtypes(tensors):
    return {name: (tensor.shape, tensor.dtype) for name, tensor in tensors.items()}


def velocities(trainer, engine, inputs):
    with torch.no_grad():
        trained = trainer.model["transformer"](**inputs)
    names = {"latents": "x", "num_valid": "valid"}
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        rollout = engine(**{names.get(name, name): x for name, x in inputs.items() if name != "text_index"})
    torch.use_deterministic_algorithms(False)
    return trained, rollout


def equal_on_every_rank(trained, rollout):
    equal = torch.tensor(float(torch.equal(trained, rollout)), device="cuda")
    dist.all_reduce(equal, op=dist.ReduceOp.MIN)
    return bool(equal)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    parallel_state.init_distributed_environment(
        world_size=world_size, rank=rank, local_rank=rank, device_id=torch.device("cuda", rank)
    )
    parallel_state.initialize_model_parallel(sequence_parallel_degree=world_size, ulysses_degree=world_size)
    init_gloo_group()
    # sglang adds up a row's experts with ``index_add_``, which has one order on CUDA in this mode only
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    checkpoint_path = Path(sys.argv[1])
    if rank == 0:
        _dummy.save_checkpoint(checkpoint_path)
    dist.barrier()
    engine = load_magi2_base_dit(
        component_path=str(checkpoint_path / "transformer"),
        config=_dummy.sglang_config(),
        device=torch.device("cuda", rank),
        ep_group=parallel_state.get_sp_group().ulysses_group,
    )
    trainer = make_trainer(checkpoint_path)
    inputs = packed_inputs(seed=1)
    assert equal_on_every_rank(*velocities(trainer, engine, inputs)), "not equal before training"

    step(trainer, packed_inputs(seed=2))
    before = velocities(trainer, engine, inputs)
    assert not equal_on_every_rank(*before), "a step does not change the velocity"
    kept = sync(trainer, engine)
    assert shapes_and_dtypes(kept) == shapes_and_dtypes(dict(engine.named_parameters()))
    trained, rollout = velocities(trainer, engine, inputs)
    assert equal_on_every_rank(trained, rollout), "not equal after the sync"

    step(trainer, packed_inputs(seed=3))
    sync(trainer, engine, skip=SKIPPED)
    assert not equal_on_every_rank(*velocities(trainer, engine, inputs)), f"equal without {SKIPPED}"

    # LoRA, one adapter per expert over the base in bf16: the sync sends the weights the forward merged.
    trainer = make_trainer(checkpoint_path, use_lora=True)
    for seed in (2, 3):
        step(trainer, packed_inputs(seed))
    assert not equal_on_every_rank(*velocities(trainer, engine, inputs)), "the adapters do not change the velocity"
    assert shapes_and_dtypes(sync(trainer, engine)) == shapes_and_dtypes(kept)
    assert equal_on_every_rank(*velocities(trainer, engine, inputs)), "not equal after the LoRA sync"

    # A row's experts are one head's, which every rank holds whole at both splits.
    for seed, layout in [(4, (1, (4, 4, "gather"), 2, 2)), (5, (1, (4, 4, "gather"), 1, 1))]:
        trainer = make_trainer(checkpoint_path, layout=layout)
        step(trainer, packed_inputs(seed))
        assert not equal_on_every_rank(*velocities(trainer, engine, inputs)), f"{layout}: equal before the sync"
        kept = sync(trainer, engine)
        for name, parameter in engine.named_parameters():
            assert torch.equal(parameter, kept[name]), f"{layout} {name}"
        assert equal_on_every_rank(*velocities(trainer, engine, inputs)), f"{layout}: not equal after the sync"

    dist.barrier()
    if rank == 0:
        print("OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
