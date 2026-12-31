"""MAGI-2: one joint audio/video forward over a packed sequence."""

from __future__ import annotations

from argparse import Namespace

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import get_timestep_embedding

from miles.backends.fsdp_utils.models.native.magi2.lora import TARGETS
from miles.backends.fsdp_utils.models.native.magi2.modeling import (
    TEXT,
    Attention,
    Experts,
    HyperConnection,
    ModalityLinear,
    ModalityRMSNorm,
    MoEMLP,
    MultiHeadMoE,
)
from miles.utils.types import CondKwargs

from .train_pipeline_config import TrainPipelineConfig, register_train_pipeline_config


@register_train_pipeline_config("magi2")
class Magi2TrainPipelineConfig(TrainPipelineConfig):
    hf_ckpt_name_patterns = ("magi-2", "magi2")
    model_backend_path = "miles.backends.fsdp_utils.model_backend.MilesModelBackend"
    model_package = "miles.backends.fsdp_utils.models.native.magi2"
    supports_cfg_training = False
    forward_extra_streams = ("audio",)
    engine_splits_experts = True
    lora_target_modules = list(TARGETS)
    merges_lora_in_forward = True
    enable_autocast = False

    @classmethod
    def validate_args(cls, args: Namespace) -> None:
        if args.loss_type not in ("policy_loss", "sft_loss", "art", "custom_loss"):
            raise ValueError(
                f"MAGI-2 trains with --loss-type policy_loss, sft_loss, art or custom_loss, not {args.loss_type}"
            )
        if getattr(args, "magi2_cache_frozen_experts", False) and not (
            args.loss_type == "sft_loss"
            and args.use_lora
            and (args.gradient_checkpointing or getattr(args, "magi2_fast_replay", False))
            and args.expert_parallel_size == 8
            and args.sequence_parallel_size == 8
            and args.lora_target_modules
            and "experts" not in args.lora_target_modules
        ):
            raise ValueError(
                "--magi2-cache-frozen-experts requires SP8/EP8 LoRA SFT, frozen experts and checkpointing or fast replay"
            )
        if getattr(args, "magi2_fast_replay", False) and not (
            getattr(args, "magi2_cache_frozen_experts", False)
            and args.fsdp_attention_backend == "_flash_4"
            and args.ulysses_degree in (0, 8)
            and set(args.lora_target_modules) <= {"linear_qkv", "linear_proj"}
        ):
            raise ValueError(
                "--magi2-fast-replay requires --magi2-cache-frozen-experts, FA4, Ulysses 8 and attention-only LoRA"
            )
        if getattr(args, "magi2_quack_experts", False) and not getattr(args, "magi2_fast_replay", False):
            raise ValueError("--magi2-quack-experts requires --magi2-fast-replay")
        if getattr(args, "magi2_overlap_shared", False) and not (
            getattr(args, "magi2_replicate_frozen", False) and not args.gradient_checkpointing
        ):
            raise ValueError("--magi2-overlap-shared requires replicated frozen weights and no layer checkpoints")
        retained = getattr(args, "magi2_retain_expert_layers", 0)
        if retained and not (
            1 <= retained <= 36 and getattr(args, "magi2_fast_replay", False) and not args.gradient_checkpointing
        ):
            raise ValueError(
                "--magi2-retain-expert-layers requires 1..36 routed layers with fast replay and no layer checkpoints"
            )
        if getattr(args, "magi2_unmerged_lora", False) and not getattr(args, "magi2_factored_lora_grad", False):
            raise ValueError("--magi2-unmerged-lora requires --magi2-factored-lora-grad")
        if getattr(args, "magi2_split_lora_grad", False):
            if getattr(args, "magi2_factored_lora_grad", False):
                raise ValueError("--magi2-split-lora-grad and --magi2-factored-lora-grad are mutually exclusive")
            if not (getattr(args, "magi2_fast_replay", False) and args.lora_rank == 16 and args.lora_alpha == 32):
                raise ValueError("--magi2-split-lora-grad requires fast replay, rank 16 and alpha 32")
        if getattr(args, "magi2_factored_lora_grad", False) and not (
            getattr(args, "magi2_fast_replay", False)
            and args.lora_rank == 16
            and (args.lora_alpha == 32 or (args.lora_alpha == 16 and getattr(args, "magi2_unmerged_lora", False)))
        ):
            raise ValueError(
                "--magi2-factored-lora-grad requires fast replay and rank 16 with alpha 32 "
                "or alpha 16 with --magi2-unmerged-lora"
            )
        if getattr(args, "magi2_replicate_frozen", False) and not (
            getattr(args, "magi2_fast_replay", False)
            and args.fsdp_frozen_params_in_forward_dtype
            and not args.offload_train
        ):
            raise ValueError(
                "--magi2-replicate-frozen needs fast replay and frozen weights in forward dtype without offload"
            )
        if args.micro_batch_size != 1:
            raise ValueError("MAGI-2 packs one sample per forward: pass --micro-batch-size 1")
        if (args.diffusion_forward_dtype, args.fsdp_master_dtype) != ("bf16", "fp32"):
            raise ValueError("MAGI-2 runs with --diffusion-forward-dtype bf16 and --fsdp-master-dtype fp32 only")
        if args.loss_type == "sft_loss" and "audio" not in (args.fsdp_flow_shift or {}):
            raise ValueError("MAGI-2 SFT noises both streams: pass --fsdp-flow-shift visual=...,audio=...")
        if args.fsdp_attention_backend not in ("_flash_3", "_flash_4"):
            raise ValueError(
                "MAGI-2 attends with sinks: --fsdp-attention-backend takes _flash_3 or _flash_4, "
                f"got {args.fsdp_attention_backend!r}"
            )
        if 0 < args.ulysses_degree < args.sequence_parallel_size and args.ring_algorithm != "gather":
            raise ValueError("MAGI-2 runs a ring stage only with --ring-algorithm gather")

    @classmethod
    def rollout_sample_params(cls, args: Namespace, sample) -> dict:
        if not sample.conditions:
            return {}
        # A first frame pins target rows; its replay through a rollout is not validated.
        if any(condition.get("role") != "reference" for condition in sample.conditions):
            raise ValueError(
                f"MAGI-2 rolls out on reference conditions: the dataset row {sample.prompt[:60]!r} has {sample.conditions}"
            )
        # The prompt cites them as ref_1, ref_2, ... in this order. A video comes with its sound; the engine drops the
        # audio_path of one that has none.
        groups = []
        for condition in sample.conditions:
            streams = ("video", "audio") if condition["type"] == "video" else (condition["type"],)
            groups.append({f"{stream}_path": condition["uri"] for stream in streams})
        return {"reference_groups": groups}

    def configure(self, args: Namespace) -> None:
        self.sequence_parallel_size = args.sequence_parallel_size
        self.fast_replay = getattr(args, "magi2_fast_replay", False)
        self.overlap_shared = getattr(args, "magi2_overlap_shared", False)
        self.quack_experts = getattr(args, "magi2_quack_experts", False)
        self.retain_expert_layers = getattr(args, "magi2_retain_expert_layers", 0)
        self.factored_lora_grad = getattr(args, "magi2_factored_lora_grad", False)
        self.split_lora_grad = getattr(args, "magi2_split_lora_grad", False)
        self.unmerged_lora = getattr(args, "magi2_unmerged_lora", False)
        self.cache_frozen_experts = getattr(args, "magi2_cache_frozen_experts", False)

    def postprocess_model_after_build(self, model: torch.nn.Module) -> None:
        if self.cache_frozen_experts:
            model.cache_frozen_experts = True
            if self.retain_expert_layers:
                routed = [m for m in model.modules() if isinstance(m, Experts)]
                if len(routed) < self.retain_expert_layers:
                    raise ValueError("More retained expert projections requested than routed layers")
                for module in routed[-self.retain_expert_layers :]:
                    module.retain_gate_up = True
            for module in model.modules():
                if isinstance(module, MoEMLP):
                    module.overlap_shared = self.overlap_shared
                if isinstance(module, Experts):
                    module.cache_output = True
                    module.quack_experts = self.quack_experts
                if self.fast_replay and isinstance(
                    module, (Attention, MultiHeadMoE, ModalityLinear, HyperConnection, ModalityRMSNorm)
                ):
                    module.fast_replay = True
                if isinstance(module, ModalityLinear):
                    module.factored_lora_grad = self.factored_lora_grad
                    module.unmerged_lora = self.unmerged_lora
                    module.split_lora_grad = self.split_lora_grad

    def prepare_cond_kwargs(self, cond: CondKwargs | None, device: torch.device) -> dict:
        if cond is None or cond.magi2_packed_sequence is None:
            raise ValueError("MAGI-2 trains on the engine's denoising_env.pos_cond_kwargs.magi2_packed_sequence")
        return {
            name: value.to(device) if isinstance(value, torch.Tensor) else value
            for name, value in cond.magi2_packed_sequence.items()
        }

    def collate_cond_for_sample_batch(
        self, per_sample_cond_kwargs: list[dict], device: torch.device, pad_to_len: int | None = None
    ) -> dict:
        (cond,) = per_sample_cond_kwargs
        return cond

    def compute_noise_pred(
        self,
        *,
        model: torch.nn.Module,
        latents_input: dict[str, torch.Tensor],
        timesteps_input: dict[str, torch.Tensor],
        pos_cond: dict,
        **_,
    ) -> dict[str, torch.Tensor]:
        """Pack [target video] [target audio] [static rows] and run the model on it, as sgl-d's denoising stage does.

        Args:
            latents_input: ``visual`` [1, 48, T, H, W], whose V = T * H * W positions are the video rows in order, and
                ``audio`` [1, A, 64].
            pos_cond: sgl-d's packed sequence of R rows.
                ``modality`` [R] and ``coords`` [R, 10], the position of each row.
                ``time_ids`` [R]: the stream whose time a row takes, ``TEXT`` for time zero.
                ``static_rows`` [R - V - A, 64]: the rows after the targets. Text rows are zero, reference rows hold
                clean latents, and rows from ``valid`` on are padding.
                ``text`` [text and padding rows, 5120]: the text encoder's features.
        """
        video, audio = latents_input["visual"][0], latents_input["audio"][0]
        static_rows, modality = pos_cond["static_rows"], pos_cond["modality"]
        video_rows = video.flatten(1).T
        num_video, num_targets = len(video_rows), len(video_rows) + len(audio)
        if (pos_cond["time_ids"][:num_targets] == TEXT).any():
            raise NotImplementedError("MAGI-2 does not train samples with a given first frame yet")
        # A sample packed for a smaller sequence-parallel group than this one takes more padding.
        padding = -len(modality) % self.sequence_parallel_size
        modality = F.pad(modality, (0, padding), value=TEXT)

        times = torch.cat([timesteps_input["visual"], timesteps_input["audio"], audio.new_zeros(1)])
        time_ids = F.pad(pos_cond["time_ids"], (0, padding), value=TEXT)
        time_features = get_timestep_embedding(times, 64, flip_sin_to_cos=True, downscale_freq_shift=0)[time_ids]
        time_features[pos_cond["valid"] :] = 0

        velocity = model(
            latents=F.pad(
                torch.cat([F.pad(video_rows, (0, audio.shape[1] - video_rows.shape[1])), audio, static_rows]),
                (0, 0, 0, padding),
            ),
            text=F.pad(pos_cond["text"], (0, 0, 0, padding)),
            text_index=(modality == TEXT).cumsum(0) - 1,
            coords=F.pad(pos_cond["coords"], (0, 0, 0, padding), value=1.0),
            modality=modality,
            time_features=time_features,
            num_valid=pos_cond["valid"],
        )
        return {
            "visual": velocity[:num_video, : len(video)].T.reshape_as(video)[None],
            "audio": velocity[None, num_video:num_targets],
        }

    def cfg_combine(self, noise_pred_pos, noise_pred_neg, guidance_scale, true_cfg_scale=None) -> torch.Tensor:
        raise NotImplementedError("MAGI-2 trains unguided")
