"""Training-side pipeline config for diffusion models.

Model-specific logic for the GRPO training forward (after rollout has built
train-pair dicts):
  - prepare_cond_kwargs / collate / expand for DenoisingEnv
  - CFG combine
  - FSDP preprocess hooks

Trajectory unpacking for train-pair construction lives in
``miles.ray.data_conversion_hub.flow_grpo.expand_samples_to_train_pairs``.
"""

from __future__ import annotations

import abc
import os
from typing import Literal

import torch
from miles.utils.types import CondKwargs


_REGISTRY: dict[str, type[TrainPipelineConfig]] = {}


def register_train_pipeline_config(family: str):
    """Decorator: register a TrainPipelineConfig subclass under a family key (``sd3``, ``wan``, ...)."""

    def wrapper(cls):
        model_family = family.lower()
        cls.model_family = model_family
        _REGISTRY[model_family] = cls
        return cls

    return wrapper


def _populate_registry() -> None:
    # Import every config module here (lazily — they import this module back);
    # registration is an import side effect.
    import importlib
    import pkgutil

    package = importlib.import_module("miles.backends.fsdp_utils.configs")
    for module_info in pkgutil.iter_modules(package.__path__):
        importlib.import_module(f"{package.__name__}.{module_info.name}")


def resolve_diffusion_model_family(model_ref: str) -> str:
    """Map a model reference to a family key. The longest matching name pattern wins."""
    override = os.environ.get("MILES_DIFFUSION_MODEL_FAMILY")
    if override:
        return override.strip().lower()

    _populate_registry()
    ref = str(model_ref).lower()
    best_family = None
    best_len = -1
    for family, config_cls in _REGISTRY.items():
        for pattern in config_cls.hf_ckpt_name_patterns:
            if pattern and pattern in ref and len(pattern) > best_len:
                best_family = family
                best_len = len(pattern)
    if best_family is not None:
        return best_family
    raise ValueError(
        f"Cannot resolve diffusion model family for '{model_ref}' "
        f"(known families: {list(_REGISTRY)}). "
        "Name it with --diffusion-model-family, or point --train-pipeline-config-path at your own "
        "TrainPipelineConfig if the family is not one of these."
    )


def get_train_pipeline_config_cls(family: str) -> type[TrainPipelineConfig]:
    """The TrainPipelineConfig class registered for a resolved family key."""
    _populate_registry()
    cls = _REGISTRY.get(family.lower())
    if cls is None:
        raise ValueError(
            f"No TrainPipelineConfig registered for family '{family}'. " f"Known families: {list(_REGISTRY.keys())}"
        )
    return cls


class TrainPipelineConfig(abc.ABC):
    """Base class. Subclass per model family."""

    model_family: str | None = None
    # --diffusion-task values this config trains: SGLang ModelTaskType terms (t2i, t2v) or the family's request task.
    tasks: tuple[str, ...] = ()
    # The name this family's forward gives the latent stream at the top level of a rollout response.
    primary_stream: str = "visual"
    # The streams the trained forward reads besides the primary one; the engine rolls them out next to it.
    forward_extra_streams: tuple[str, ...] = ()
    lora_target_modules: list[str] = ["to_q", "to_k", "to_v", "to_out.0"]
    # "peft" wraps the model with PEFT; "native" adapts its nn.Linear and GroupedLinear modules (models/native_lora.py).
    lora_implementation: Literal["peft", "native"] = "peft"
    optimizer_state_allowed_missing: list[str] = []
    # Case-insensitive substrings matched against the checkpoint name (--hf-checkpoint).
    hf_ckpt_name_patterns: tuple[str, ...] = ()
    supports_cfg_training: bool = True
    # False for families whose forward accepts only a single sample per call (e.g. packed-sequence H3 or unmasked FLUX.3).
    supports_batched_forward: bool = True
    # Opt-in: train forward must take each sample's grid from rollout cond rather than global height/width.
    supports_mixed_resolution: bool = False
    # Required height/width pixel multiple for mixed-resolution rollouts (e.g. 16 for 8x VAE x 2x2 patch).
    resolution_granularity: int | None = None
    # Opt-in: train forward must take each sample's frame count from its rollout, not --diffusion-output-num-frames.
    supports_mixed_num_frames: bool = False
    # The fps the engine renders a video at when the request names none (its sampling params' default), not
    # necessarily whole (MAGI-2 previews at 12.5); None for a family without video. --video-fps overrides it.
    default_video_fps: float | None = None
    # Opt-in: the --fsdp-attention-backend values on which model_backend_path implements enable_attention_output_cache.
    attention_output_cache_backends: tuple[str, ...] = ()
    # Mirrors serial sgl-d serving; not valid when the rollout engine runs --enable-cfg-parallel (branches split per rank, different combine formula).
    cfg_batching: bool = False
    # Model-boundary input dtypes (see input_dtype_policy); families opt into casts explicitly.
    input_dtype_policy: dict = {"latents": None, "cond": None, "timestep": None}
    enable_autocast: bool = True
    # Default component paths (miles custom-function style); CLI args override.
    model_backend_path: str = "miles.backends.fsdp_utils.model_backend.DiffusersModelBackend"
    # Native model package import path; required when model_backend_path is MilesModelBackend.
    model_package: str | None = None
    # Flow-matching timestep range: timestep = sigma * num_train_timesteps.
    num_train_timesteps: int = 1000

    @classmethod  # noqa: B027 — optional hook, deliberately non-abstract
    def validate_args(cls, args) -> None:
        """Family-specific arg validation/defaults; runs once at arg validation."""

    @classmethod
    def rollout_encode_uses_vae(cls, args) -> bool:
        """Whether SGLang's encode-only stage needs a VAE loaded (reference-media / image-conditioned tasks)."""
        if args.diffusion_task is None:
            raise ValueError(
                f"--rollout-denoise-backend trainer requires --diffusion-task to determine whether SGLang "
                f"0-step encoding needs a VAE ({cls.__name__} declares no tasks)"
            )
        return args.diffusion_task not in ("t2i", "t2v", "t2va")

    @classmethod  # noqa: B027 — optional hook, deliberately non-abstract
    def apply_rollout_sampling_params(
        cls,
        args,
        sampling_params: dict,
        extra_sampling_params: dict,
    ) -> None:
        """Adjust the ``POST /rollout/generate`` body for this family; default adjusts nothing.

        Both dicts are mutated in place: ``sampling_params`` is the request body the
        generic builder has already filled in, ``extra_sampling_params`` the
        family-specific passthrough. Families whose sgl-d request schema rejects some
        of the generic fields drop them here.
        """

    @classmethod
    def rollout_sample_params(cls, args, sample) -> dict:
        """This family's ``extra_sampling_params`` fields that come from one dataset sample, e.g. its reference
        media; default none. Called by the built-in generate path only."""
        return {}

    @classmethod
    def check_rollout_resolution(cls, height: int, width: int, *, source: str) -> None:
        """Reject a canvas a shape strategy asks for that this family's engine would not render as asked.

        Default: each side a positive multiple of ``resolution_granularity``, which sgl-d would otherwise floor
        silently. A family whose request names its canvas some other way overrides this with apply_rollout_resolution.
        """
        from miles.rollout.shape_strategy_hub import check_resolution

        check_resolution(height, width, granularity=cls.resolution_granularity, source=source)

    @classmethod
    def apply_rollout_resolution(cls, sampling_params: dict, height: int, width: int) -> None:
        """Put the (height, width) drawn for one prompt group on that group's request; default sets its height and
        width.

        ``sampling_params`` is the group's own shallow copy, so the dicts nested in it are shared with every other
        group: replace them, never mutate them.
        """
        sampling_params["height"] = height
        sampling_params["width"] = width

    @classmethod
    def check_rollout_num_frames(cls, num_frames: int, *, source: str) -> None:
        """Reject a frame count drawn for a rollout that this family's engine would not render as asked; default
        accepts any positive count."""
        if num_frames <= 0:
            raise ValueError(f"{source} gives {num_frames} frames; a rollout renders a positive frame count")

    @classmethod
    def apply_rollout_num_frames(cls, sampling_params: dict, num_frames: int) -> None:
        """Put the frame count drawn for one prompt group on that group's request; default sets its num_frames.

        Same contract as apply_rollout_resolution: replace nested dicts, never mutate them.
        """
        sampling_params["num_frames"] = num_frames

    @classmethod
    def rendered_num_frames(cls, num_frames: int) -> int:
        """The frame count the engine returns for a request of ``num_frames``; default the same."""
        return num_frames

    @classmethod
    def train_sequence_length(cls, cond: CondKwargs) -> int:
        """The rows one train forward attends over for a sample of rollout cond ``cond``, which
        --train-balance-microbatches-by-length sorts by. Default: the family does not provide it."""
        raise NotImplementedError(
            f"{cls.__name__} does not report a sample's train sequence length, which "
            "--train-balance-microbatches-by-length needs"
        )

    def configure(self, args) -> None:  # noqa: B027  optional no-op hook, not abstract
        """Bind the request constants a family needs at train time; default binds none."""

    def process_timestep_as_input(self, timesteps: torch.Tensor) -> torch.Tensor:
        """The trajectory timestep as this family's DiT takes it, rescaled the way its own
        sglang-d DiT rescales it -- the arithmetic has to match, not just the value."""
        return timesteps

    def process_sigma_as_timesteps_input(self, sigmas: torch.Tensor) -> torch.Tensor:
        """NFT's sigma as this family's DiT takes its timesteps input. Separate from
        ``process_timestep_as_input`` rather than pre-multiplying into it: for a family that
        divides there, the composition is a multiply and a divide that do not cancel in fp32."""
        return sigmas * float(self.num_train_timesteps)

    def compute_noise_pred(
        self,
        *,
        model: torch.nn.Module,
        latents_input: dict[str, torch.Tensor],
        timesteps_input: dict[str, torch.Tensor],
        pos_cond: dict | None,
        neg_cond: dict | None,
        joint_cond: dict | None,
        use_cfg: bool,
        cfg_batching: bool,
        guidance_scale: float,
        true_cfg_scale: float | None,
    ) -> dict[str, torch.Tensor]:
        """Default diffusers forward with CFG over the visual stream; families with a different forward override."""
        latents = latents_input["visual"]
        timesteps = timesteps_input["visual"]

        def _forward(cond: dict) -> torch.Tensor:
            return model(
                hidden_states=latents,
                timestep=timesteps,
                return_dict=False,
                **cond,
            )[0]

        if not use_cfg:
            return {"visual": _forward(pos_cond)}
        if cfg_batching:
            # forward pos+neg as one joint batch to align with sglang-d
            joint_out = model(
                hidden_states=torch.cat([latents, latents], dim=0),
                timestep=torch.cat([timesteps, timesteps], dim=0),
                return_dict=False,
                **joint_cond,
            )[0]
            noise_pred_pos, noise_pred_neg = joint_out.chunk(2, dim=0)
        else:
            noise_pred_pos = _forward(pos_cond)
            noise_pred_neg = _forward(neg_cond)
        return {
            "visual": self.cfg_combine(
                noise_pred_pos,
                noise_pred_neg,
                guidance_scale,
                true_cfg_scale=true_cfg_scale,
            )
        }

    @abc.abstractmethod
    def prepare_cond_kwargs(
        self,
        cond: CondKwargs | None,
        device: torch.device,
    ) -> dict:
        """Convert CondKwargs to model-specific forward() kwargs."""

    def collate_cond_for_sample_batch(
        self,
        per_sample_cond_kwargs: list[dict],
        device: torch.device,
        pad_to_len: int | None = None,
    ) -> dict:
        """Stack a list of per-sample cond_kwargs (output of prepare_cond_kwargs)
        into a single batched dict suitable for one DiT forward over M samples.

        Model-specific because variable-length text embeds need padding + mask.
        Default: naive concat along batch dim, only valid when shapes match.

        ``pad_to_len`` is part of the contract so the trainer can uniformly ask
        every config to pad text to a shared width (the legacy window-wide
        seq_len) for bitwise grouping parity. Configs that do variable-length
        padding (e.g. Qwen-Image) must honor it; configs that concat
        fixed-length embeds (SD3, Wan2.2, LTX) accept and ignore it.
        """
        raise NotImplementedError(
            "Must implement collate_cond_for_sample_batch to enable micro-batch-size > 1 in fsdp training"
        )

    def maybe_legacy_window_pad_len(self, conds: list) -> int | None:
        """LEGACY 2D parity: seq_len to pad text embeds to (whole-window max), or None for
        fixed-length-cond models. Qwen-Image overrides. TODO: remove with the legacy 2D path."""
        return None

    @abc.abstractmethod
    def cfg_combine(
        self,
        noise_pred_pos: torch.Tensor,
        noise_pred_neg: torch.Tensor,
        guidance_scale: float,
        true_cfg_scale: float | None = None,
    ) -> torch.Tensor:
        """Apply classifier-free guidance. Model-specific (e.g. rescale or not)."""

    def postprocess_model_after_build(self, model: torch.nn.Module) -> None:
        """Adjust a built component before its attention backend, gradient checkpointing and LoRA are set
        (default: no-op). Every role's component gets it; on ranks that do not load the weights its parameters are
        still on meta, so it must not read their values."""
        return None
