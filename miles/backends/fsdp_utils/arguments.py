import argparse
import dataclasses
import math
from dataclasses import dataclass

import yaml


@dataclass
class FSDPArgs:
    # Optim
    optimizer: str = "adam"  # Optimizer type: "adam" (AdamW)
    lr: float = 2e-5
    lr_warmup_init: float = 0.0
    min_lr: float = 0.0
    lr_decay_style: str = "constant"
    lr_decay_iters: int | None = None
    lr_warmup_iters: int = 0
    lr_warmup_fraction: float | None = None
    lr_wsd_decay_iters: int | None = None
    lr_wsd_decay_style: str | None = None
    # No effect in this backend: a saved LR-scheduler state is always restored on --load.
    use_checkpoint_lr_scheduler: bool = True
    override_lr_scheduler: bool = False
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    # Aligned with flow_grpo (config/base.py:80) and PyTorch's Adam paper default.
    # Old miles default was 0.95 (LLM-pretraining convention) — switched here so
    # users who forget --adam-beta2 don't silently fall out of sync with flow_grpo
    # diffusion comparisons.
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8

    # A diffusers set_attention_backend value; None keeps the default. On the diffusers backend _flash_3 and _flash_4
    # are md's own names (see models/diffusers/installed_flash_attn.py). A rotating ring stage accepts the RING_KERNELS subset.
    fsdp_attention_backend: str | None = None

    # Logging
    wandb_project: str = "miles-fsdp"

    # Precision
    gradient_checkpointing: bool = False
    # GiB of attention outputs a training forward keeps from its first pass, so that the recomputation of a
    # checkpointed block runs no attention kernel: same gradients, memory for time. 0 keeps none.
    gradient_checkpointing_attention_output_cache_gib: float = 0.0

    # FSDP configuration
    fsdp_cpu_offload: bool = (
        False  # If True, offload parameters, gradients, and optimizer states to CPU (optimizer runs on CPU)
    )
    fsdp_cpu_backend: str | None = (
        "gloo"  # CPU backend for FSDP CPU offload (e.g., "gloo"). Set to None to disable hybrid backend.
    )
    # Hybrid sharding: parameter replica count; dp_shard uses the ranks left by this and SP.
    dp_replicate_size: int = 1

    # Ranks over which each MoE layer's experts are split; a model needs StackedExperts for it.
    expert_parallel_size: int = 1
    # Reuse the frozen MAGI-2 MoE results during gradient checkpoint replay.
    magi2_cache_frozen_experts: bool = False
    # Cache full attention and use direct EP8 head exchange during MAGI-2 Base LoRA SFT.
    magi2_fast_replay: bool = False
    # On large-memory EP8 hosts keep frozen non-expert block weights on every GPU.
    magi2_replicate_frozen: bool = False
    # Keep gate/up outputs of the last N routed layers for backward. Zero recomputes every projection.
    magi2_retain_expert_layers: int = 0
    # Fuse the frozen expert gate projection and activation via Quack on Blackwell.
    magi2_quack_experts: bool = False
    # Use one more CUDA stream for the shared and per-modality paths in MAGI-2 MoE layers.
    magi2_overlap_shared: bool = False
    # Compute attention LoRA gradients via the rank dimension. Changes adapter-gradient reduction order.
    magi2_factored_lora_grad: bool = False
    # Apply the two attention LoRA projections separately in forward and input backward during SFT.
    magi2_unmerged_lora: bool = False
    # Keep full BF16 weight gradients and use two BF16 components per FP32 factor for adapter gradients.
    magi2_split_lora_grad: bool = False
    # Ranks over which each expert-parallel rank's experts are sharded. The ranks left over by this and
    # expert_parallel_size hold whole copies of the experts, whatever dp_replicate_size is.
    expert_fsdp_size: int = 1

    # Train-actor deterministic mode; see validate_attention_args for the backend
    # support matrix. Name kept identical to Megatron's.
    deterministic_mode: bool = False

    # Sequence Parallelism (USP = Ulysses x Ring)
    sequence_parallel_size: int = 1
    # 0=auto: ulysses fills sp; ring = sp // ulysses.
    ulysses_degree: int = 0
    # How a ring stage attends, in every call of the run. rotate: torch's experimental (private)
    # ring-attention implementation, which requires torch >= 2.11 (the CI image's pin), a RING_KERNELS
    # backend and ring members of equal length. gather: each member gathers the others' keys and
    # values and attends once on the model's own backend, whatever the lengths.
    ring_algorithm: str = "rotate"

    # YAML bookkeeping
    config: str | None = None


def parse_fsdp_cli(extra_args_provider=None):
    parser = argparse.ArgumentParser("FSDP SFT Training (miles)")
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    for f in dataclasses.fields(FSDPArgs):
        if f.name == "config":
            continue

        # Handle union types like int | None, str | None, etc.
        if hasattr(f.type, "__args__"):  # Check if it's a Union type
            # For T | None, use T as the type
            non_none_types = [t for t in f.type.__args__ if t is not type(None)]
            arg_type = non_none_types[0] if non_none_types else str
        else:
            arg_type = f.type

        if arg_type is bool:
            parser.add_argument(f"--{f.name.replace('_', '-')}", action="store_true")
        else:
            parser.add_argument(f"--{f.name.replace('_', '-')}", type=arg_type, default=f.default)

    if extra_args_provider is not None:
        parser = extra_args_provider(parser)
    args = parser.parse_args()
    return args


# Deterministic-mode attention support matrix — KEEP IN SYNC. torch's flag only
# governs torch-native ops, so an unlisted custom kernel runs nondeterministic
# silently under deterministic mode.
#   native / _native_*  (SDPA)      : torch's flag (needs warn_only=False)
#   _flash_3 / _flash_4  (installed flash-attn): deterministic= passed by models/diffusers/installed_flash_attn.py
#       (Diffusers classes) or models/deterministic_attention.py (model packages)
#   anything else: no hook -> reject (validate)


def validate_attention_args(args):
    """Fail fast (driver-side, before any actor launches) on deterministic-mode misconfig.

    Enforces the support matrix documented above.
    """
    if not args.deterministic_mode:
        return
    backend = args.fsdp_attention_backend
    name = "" if backend is None else backend.lower()
    if backend is None or "native" in name or "math" in name:
        return
    from .models.diffusers.installed_flash_attn import INSTALLED_FLASH_ATTN, installed_flash_attn_takes_deterministic

    if backend in INSTALLED_FLASH_ATTN:
        if not installed_flash_attn_takes_deterministic(backend):
            module_name, _ = INSTALLED_FLASH_ATTN[backend]
            raise RuntimeError(
                f"deterministic_mode with attention backend '{backend}', but {module_name} "
                "is not installed or its flash_attn_func has no deterministic argument."
            )
        return
    raise ValueError(
        f"deterministic_mode cannot guarantee a deterministic backward for attention "
        f"backend '{backend}': it is a custom kernel opaque to "
        f"torch.use_deterministic_algorithms with no deterministic hook here. Use a "
        f"native (SDPA) backend or one of {sorted(INSTALLED_FLASH_ATTN)}."
    )


def validate_attention_output_cache_args(args, train_pipeline_config_cls) -> None:
    """Fail fast on a --gradient-checkpointing-attention-output-cache-gib that no training forward would use."""
    cache_gib = args.gradient_checkpointing_attention_output_cache_gib
    if cache_gib == 0:
        return
    flag = "--gradient-checkpointing-attention-output-cache-gib"
    if not math.isfinite(cache_gib) or cache_gib < 0:
        raise ValueError(f"{flag} takes a finite number of GiB, 0 or more, got {cache_gib}")
    if not args.gradient_checkpointing:
        raise ValueError(f"{flag} keeps attention outputs for gradient checkpointing: add --gradient-checkpointing")
    # Each forward would hold its cache until the next one ends, for a backward that never runs.
    if args.debug_skip_optimizer_step:
        raise ValueError(f"{flag} keeps attention outputs for the backward, which --debug-skip-optimizer-step skips")
    family, backends = train_pipeline_config_cls.__name__, train_pipeline_config_cls.attention_output_cache_backends
    if not backends:
        raise ValueError(f"{family} has no attention output cache (attention_output_cache_backends is empty)")
    if args.model_backend_path != train_pipeline_config_cls.model_backend_path:
        raise ValueError(
            f"{family} keeps attention outputs on its own model backend, "
            f"{train_pipeline_config_cls.model_backend_path}, not on --model-backend-path {args.model_backend_path}"
        )
    if args.fsdp_attention_backend not in backends:
        raise ValueError(
            f"{family} keeps attention outputs on --fsdp-attention-backend {' / '.join(backends)} only, "
            f"got {args.fsdp_attention_backend!r}"
        )
    if args.sequence_parallel_size > 1:
        raise ValueError(f"{flag} has not run under sequence parallelism: drop it or --sequence-parallel-size")


def validate_sp_config(world_size, sequence_parallel_size, ulysses_degree=0):
    if sequence_parallel_size < 1:
        raise ValueError(f"sequence_parallel_size must be positive, got {sequence_parallel_size}")
    if ulysses_degree < 0:
        raise ValueError(f"ulysses_degree must be non-negative, got {ulysses_degree}")
    resolved_ulysses_degree = ulysses_degree or sequence_parallel_size
    if sequence_parallel_size % resolved_ulysses_degree:
        raise ValueError(
            f"sequence_parallel_size({sequence_parallel_size}) is not divisible by "
            f"ulysses_degree({resolved_ulysses_degree})"
        )
    if world_size % sequence_parallel_size:
        raise ValueError(
            f"world_size({world_size}) is not divisible by sequence_parallel_size({sequence_parallel_size})"
        )


def validate_hybrid_shard_args(args) -> None:
    """Fail fast on a dp_replicate_size the world size or SP degree cannot honor."""
    world_size = args.actor_num_gpus_per_node * args.actor_num_nodes
    validate_sp_config(world_size, args.sequence_parallel_size, args.ulysses_degree)
    if args.dp_replicate_size < 1:
        raise ValueError(f"dp_replicate_size must be at least 1, got {args.dp_replicate_size}")
    if world_size % (args.dp_replicate_size * args.sequence_parallel_size):
        raise ValueError(
            f"world_size({world_size}) is not divisible by dp_replicate_size({args.dp_replicate_size}) "
            f"* sequence_parallel_size({args.sequence_parallel_size})"
        )


def validate_expert_parallel_args(args, train_pipeline_config_cls=None) -> None:
    world_size = args.actor_num_gpus_per_node * args.actor_num_nodes
    ep_size, expert_fsdp_size = args.expert_parallel_size, args.expert_fsdp_size
    if ep_size < 1 or expert_fsdp_size < 1 or world_size % (ep_size * expert_fsdp_size):
        raise ValueError(
            f"--expert-parallel-size {ep_size} x --expert-fsdp-size {expert_fsdp_size} does not divide the "
            f"{world_size} ranks"
        )
    if expert_fsdp_size > 1 and ep_size == 1:
        raise ValueError(
            "--expert-fsdp-size shards the experts of each expert-parallel rank: add --expert-parallel-size"
        )
    if args.train_only or args.debug_rollout_only:
        return
    # Each rank sends the engine rank on its GPU the experts it holds itself.
    if ep_size > 1 and (not args.colocate or args.rollout_num_gpus_per_engine != ep_size):
        raise ValueError(
            f"--expert-parallel-size {ep_size} with rollout engines needs --colocate and "
            f"--rollout-num-gpus-per-engine {ep_size}, so that every GPU's engine rank holds the "
            "experts of its training rank"
        )
    # An engine that splits the experts over all its GPUs does so also when the trainer keeps them whole.
    if (
        getattr(train_pipeline_config_cls, "engine_splits_experts", False)
        and args.rollout_num_gpus_per_engine != ep_size
    ):
        raise ValueError(
            f"--expert-parallel-size {ep_size} must equal --rollout-num-gpus-per-engine "
            f"{args.rollout_num_gpus_per_engine}: the engine splits the experts over its GPUs, each holding those of "
            "the training rank on it"
        )


def validate_sp_args(args) -> None:
    """Validate finalized SP topology and ring-kernel arguments on the driver.

    Model-instance constraints such as ``_cp_plan`` availability and attention
    dispatch compatibility are checked later, after the model is loaded.
    """
    from .sequence_parallel.attention import RING_ALGORITHMS, RING_KERNELS

    validate_sp_config(
        args.actor_num_gpus_per_node * args.actor_num_nodes,
        args.sequence_parallel_size,
        args.ulysses_degree,
    )
    if args.ring_algorithm not in RING_ALGORITHMS:
        raise ValueError(f"--ring-algorithm must be one of {RING_ALGORITHMS}, got {args.ring_algorithm!r}")
    if args.sequence_parallel_size == 1:
        return
    # ulysses SP by default
    ulysses_degree = args.ulysses_degree or args.sequence_parallel_size
    ring_degree = args.sequence_parallel_size // ulysses_degree
    if ring_degree > 1 and args.ring_algorithm == "rotate" and args.fsdp_attention_backend not in RING_KERNELS:
        raise ValueError(
            f"--fsdp-attention-backend {args.fsdp_attention_backend!r} cannot drive a rotating ring stage; "
            f"supported: {sorted(k for k in RING_KERNELS if k is not None)}, or --ring-algorithm gather"
        )


def load_fsdp_args(extra_args_provider=None):
    args = parse_fsdp_cli(extra_args_provider)
    if args.config:
        with open(args.config) as f:
            data = yaml.safe_load(f) or {}
        for k, v in data.items():
            if not hasattr(args, k):
                setattr(args, k, v)
    validate_attention_args(args)
    return args
