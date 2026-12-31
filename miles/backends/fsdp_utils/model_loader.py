from __future__ import annotations

import logging
import warnings
from argparse import Namespace
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard

from . import checkpoint
from .device_move import move_model
from .expert_parallel import StackedExperts, split_experts
from .mixed_precision import compile_param_dtype_maps, parse_dtype_from_str, store_frozen_params_in_forward_dtype
from .sequence_parallel.plan import apply_sequence_parallel

logger = logging.getLogger(__name__)


def load_fsdp_models(
    args: Namespace,
    model_backend,
    train_pipeline_config,
    parallel_state,
    *,
    checkpoint_path: str,
    lora_adapter_paths: list[str] | None = None,
    trainable: bool = False,
    cpu_offload: bool = False,
) -> dict[str, torch.nn.Module]:
    models = {}
    for module_index, module_name in enumerate(args.update_weight_target_modules):
        component = args.hf_checkpoint_components[module_name]
        # Without LoRA every rank reads its own shards from the safetensors files; else rank 0 loads and broadcasts.
        use_lora = lora_adapter_paths is not None or (trainable and args.use_lora)
        # A family's own LoRA has no values until the model is sharded, so the base is read as without LoRA.
        native_lora = model_backend.native_lora if use_lora else None
        reads_files = native_lora is not None or not use_lora
        safetensors_files = (
            model_backend.safetensors_files(component, checkpoint_path=checkpoint_path) if reads_files else None
        )
        # Decided before building, on every rank alike: ranks that see the files while others do not raise together.
        if reads_files and not checkpoint.holds_on_every_rank(
            safetensors_files is not None,
            what=f"the safetensors files of {component} under {checkpoint_path} are seen",
        ):
            safetensors_files = None
        materialize_weights = safetensors_files is None and dist.get_rank() == 0
        master_dtype = parse_dtype_from_str(args.fsdp_master_dtype)

        with model_init_context(materialize_weights=materialize_weights):
            model = model_backend.load_component(
                component,
                checkpoint_path=checkpoint_path,
                master_dtype=master_dtype,
                materialize_weights=materialize_weights,
            )
        train_pipeline_config.postprocess_model_after_build(model)
        if args.fsdp_attention_backend is not None:
            model_backend.set_attention_backend(model, args.fsdp_attention_backend)
        if trainable and args.gradient_checkpointing:
            model_backend.enable_gradient_checkpointing(model)
            if args.gradient_checkpointing_attention_output_cache_gib > 0:
                model_backend.enable_attention_output_cache(
                    model, max_nbytes=int(args.gradient_checkpointing_attention_output_cache_gib * 2**30)
                )
        if native_lora is not None:
            if lora_adapter_paths is not None:
                raise ValueError(
                    f"{module_name} has its own LoRA, which does not read PEFT adapters: --lora-adapter-path"
                )
            if safetensors_files is None:
                raise FileNotFoundError(f"LoRA on {module_name} reads its base from safetensors files on every rank")
            native_lora.add_lora(
                model,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                targets=tuple(args.lora_target_modules),
                dtype=master_dtype,
            )
        elif lora_adapter_paths is not None:
            model = load_lora_adapter(model, lora_adapter_paths[module_index], trainable=trainable)
        elif trainable and args.use_lora:
            model = apply_lora(model, args, train_pipeline_config)
        model.train(trainable)
        if not trainable:
            model.requires_grad_(False)

        if not materialize_weights and any(not parameter.is_meta for parameter in model.parameters()):
            raise RuntimeError(f"{module_name} did not honor meta initialization")
        if dist.get_rank() == 0:
            source = "rank 0 loads and broadcasts"
            if safetensors_files is not None:
                source = (
                    f"every rank reads {len(safetensors_files)} safetensors files of {safetensors_files[0].parent}"
                )
            logger.info(f"FSDP: {component} weights of {checkpoint_path}: {source}")
        parallel_plan = model_backend.fsdp_parallel_plan(model)
        # A full-parameter trained model is left alone: its checkpoints and weight sync read every parameter.
        if args.fsdp_frozen_params_in_forward_dtype and (use_lora or not trainable):
            store_frozen_params_in_forward_dtype(
                model, parallel_plan.param_dtype_patterns, parse_dtype_from_str(args.diffusion_forward_dtype)
            )
        checkpoint.sync_model_dtypes(model)
        full_state = model.state_dict() if materialize_weights else {}
        model = apply_fsdp2(
            model,
            parallel_plan,
            mesh=parallel_state.get_mesh("fsdp"),
            expert_mesh=parallel_state.get_optional_mesh("experts"),
            cpu_offload=cpu_offload,
            args=args,
        )
        if safetensors_files is not None:
            checkpoint.load_safetensors_to_fsdp(
                model, safetensors_files, cpu_offload=cpu_offload, checkpoint_name=model_backend.checkpoint_name
            )
            if native_lora is not None:
                native_lora.init_lora(model, seed=args.seed, init_weights=args.lora_init_weights)
        else:
            checkpoint.broadcast_full_state_to_fsdp(model, full_state, cpu_offload=cpu_offload)
        del full_state
        if parallel_state.get_optional_mesh("sp") is not None:
            apply_sequence_parallel(
                model,
                parallel_state,
                model_backend.sequence_parallel_plan(model),
                model_backend.install_sequence_parallel_attention,
            )
        finish_fsdp_lazy_init(model)
        # A natively CPU-offloaded model never sleeps, so its buffers stay on the GPU.
        if args.offload_train and not cpu_offload:
            move_model(model, "cpu")
        models[module_name] = model
    return models


@contextmanager
def eval_mode_context(model: torch.nn.Module):
    """Run a trained model in the mode ``load_fsdp_models`` gives a frozen one."""
    training_by_module = {module: module.training for module in model.modules()}
    model.eval()
    try:
        yield
    finally:
        # per module: a family may keep some of them in eval mode while it trains
        for module, training in training_by_module.items():
            module.training = training


def finish_fsdp_lazy_init(model: torch.nn.Module) -> None:
    """Run FSDP's one-time lazy init now instead of at the first forward.

    It fixes each group's gradient dtype from the parameters that require grad at that moment;
    a first forward with PEFT adapters disabled would see nothing trainable and leave it unset.
    """
    model._get_fsdp_state()._lazy_init()


@contextmanager
def model_init_context(*, materialize_weights: bool):
    if materialize_weights:
        with torch.device("cpu"):
            yield
        return
    from accelerate import init_empty_weights

    # Some constructors compute buffer values and cannot initialize them on meta.
    with init_empty_weights(include_buffers=False), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"for .*: copying from a non-meta parameter in the checkpoint to a meta parameter.*",
        )
        yield


def load_lora_adapter(model, adapter_path: str, *, trainable: bool):
    from peft import PeftConfig, PeftModel, get_peft_model

    if dist.get_rank() == 0:
        return PeftModel.from_pretrained(model, adapter_path, is_trainable=trainable, autocast_adapter_dtype=False)
    config = PeftConfig.from_pretrained(adapter_path)
    config.inference_mode = not trainable
    return get_peft_model(model, config, low_cpu_mem_usage=True, autocast_adapter_dtype=False)


def apply_lora(model: torch.nn.Module, args: Namespace, train_pipeline_config) -> torch.nn.Module:
    """Apply PEFT LoRA, leaving non-rank0 adapters uninitialized on meta."""
    from peft import LoraConfig, get_peft_model

    on_meta = dist.get_rank() != 0
    # Per-model fallback when --lora-target-modules is unset (runtime inference: depends on loaded pipeline).
    targets = args.lora_target_modules or train_pipeline_config.lora_target_modules
    init_lora_weight = args.lora_init_weights
    if init_lora_weight == "kaiming-uniform":
        init_lora_weight = True  # namely kaiming-uniform
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=targets,
            init_lora_weights=False if on_meta else init_lora_weight,
        ),
        low_cpu_mem_usage=on_meta,
    )
    if dist.get_rank() == 0:
        model.print_trainable_parameters()
    return model


def apply_fsdp2(
    model,
    parallel_plan,
    mesh=None,
    expert_mesh=None,
    cpu_offload=False,
    args=None,
):
    """Apply FSDP2 per the model's FSDPParallelPlan.

    ``parallel_plan.param_dtype_patterns`` is matched against FQNs from ``model``. Each child
    ``fully_shard`` call receives exact FQNs relative to that child module, while
    parameters managed by the root call retain their root-relative FQNs.

    ``expert_mesh`` ([expert_replicate,] expert_fsdp, ep) splits every StackedExperts over ``ep``, then shards it over
    ``expert_fsdp`` as ``mesh`` shards the rest.
    """
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

    offload_policy = CPUOffloadPolicy() if cpu_offload else None

    layer_cls_to_wrap = parallel_plan.no_split_modules
    assert layer_cls_to_wrap is not None and len(layer_cls_to_wrap) > 0 and layer_cls_to_wrap[0] is not None

    modules = [module for name, module in model.named_modules() if module.__class__.__name__ in layer_cls_to_wrap]

    experts = []
    if expert_mesh is not None:
        experts = [module for module in model.modules() if isinstance(module, StackedExperts)]
        if not experts:
            raise ValueError(f"--expert-parallel-size > 1, but {model.__class__.__name__} has no StackedExperts")
    # Innermost first: fully_shard leaves out the modules an earlier call wrapped.
    wraps = experts + [module for module in modules if module not in experts]

    param_dtype = parse_dtype_from_str(args.diffusion_forward_dtype)
    reduce_dtype = parse_dtype_from_str(args.fsdp_reduce_dtype)
    # A wrap entry may also be a module LIST — fully_shard can group several modules into one wrap
    # (one shared all-gather); today every wrap holds a single module.
    param_dtype_maps = compile_param_dtype_maps(
        model,
        wraps,
        parallel_plan.param_dtype_patterns,
        param_dtype,
    )
    has_param_dtype_overrides = bool(any(param_dtype_maps.wrap_maps) or param_dtype_maps.root_map)
    param_dtype_policy_cls = None
    if has_param_dtype_overrides:
        from .monkey_patches.fsdp_param_dtype_patch import ParamDtypeMixedPrecisionPolicy, apply_param_dtype_map_patch

        apply_param_dtype_map_patch()
        param_dtype_policy_cls = ParamDtypeMixedPrecisionPolicy
    logger.info(
        f"FSDP: wrapping {len(modules)} modules of type {layer_cls_to_wrap} and {len(experts)} split experts modules, "
        f"param_dtype={param_dtype}, reduce_dtype={reduce_dtype}, "
        f"param_dtype_overrides={param_dtype_maps.override_count} "
        f"({param_dtype_maps.override_numel:,} parameters)"
    )

    fsdp_kwargs = {
        "offload_policy": offload_policy,
        "mesh": mesh,
    }

    # input_dtype_policy owns boundary casts; autocast owns compute and keeps grad-ckpt recompute consistent.
    def make_mp_policy(param_dtype_map):
        if param_dtype_map:
            assert param_dtype_policy_cls is not None
            return param_dtype_policy_cls(
                param_dtype=param_dtype,
                reduce_dtype=reduce_dtype,
                cast_forward_inputs=False,
                param_dtype_map=param_dtype_map,
            )
        return MixedPrecisionPolicy(
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            cast_forward_inputs=False,
        )

    replicate_frozen = getattr(args, "magi2_replicate_frozen", False)
    if replicate_frozen and (cpu_offload or getattr(args, "diffusion_model_family", None) != "magi2" or not experts):
        raise ValueError("Replicating frozen block weights requires MAGI-2 EP without CPU offload")
    unwrapped_experts = set()
    for module, wrap_map in zip(wraps, param_dtype_maps.wrap_maps, strict=True):
        wrap_kwargs = fsdp_kwargs
        if module in experts:
            # Split right before the wrap: rank 0 may hold real weights, and a split puts its share on the GPU.
            split_experts(module, expert_mesh["ep"])
            shard_mesh = expert_mesh[expert_mesh.mesh_dim_names[:-1]]
            if replicate_frozen and shard_mesh.size() == 1 and not any(p.requires_grad for p in module.parameters()):
                # EP already owns the full local slice. A one-rank FSDP wrapper would
                # copy that slice to a temporary all-gather buffer on every unshard.
                unwrapped_experts.update(module.parameters())
                continue
            # ep has split dim 0, so FSDP shards dim 1, whose size the ranks of expert_fsdp must divide.
            wrap_kwargs = fsdp_kwargs | {
                "mesh": shard_mesh,
                "shard_placement_fn": lambda parameter: Shard(1),
            }
        elif replicate_frozen:
            # Keep EP-only DTensors as well as ordinary local frozen weights out of FSDP.
            local_frozen = {
                p
                for p in module.parameters()
                if p in unwrapped_experts
                or (not p.requires_grad and not isinstance(p, torch.distributed.tensor.DTensor))
            }
            wrap_kwargs = fsdp_kwargs | {"ignored_params": local_frozen}
            wrap_map = {
                name: dtype for name, dtype in wrap_map.items() if module.get_parameter(name) not in local_frozen
            }
        fully_shard(module, mp_policy=make_mp_policy(wrap_map), **wrap_kwargs)

    if unwrapped_experts:
        fsdp_kwargs["ignored_params"] = unwrapped_experts
    fully_shard(
        model,
        mp_policy=make_mp_policy(param_dtype_maps.root_map),
        **fsdp_kwargs,
    )

    return model
