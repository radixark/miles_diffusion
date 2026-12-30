"""MAGI-2: one joint audio/video forward over a packed sequence."""

from __future__ import annotations

import math
from argparse import Namespace

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import get_timestep_embedding

from miles.backends.fsdp_utils.models.native.magi2.modeling import TEXT
from miles.utils.types import CondKwargs

from .train_pipeline_config import TrainPipelineConfig, register_train_pipeline_config

NON_EXPERT_LORA_TARGETS = (
    "linear_qkv",
    "linear_proj",
    "gate_up_proj",
    "down_proj",
    "split_linear",
    "merge_linear",
    "shared_gate_up_proj",
    "shared_down_proj",
    "modality_gate_up_proj",
    "modality_down_proj",
)
EXPERT_LORA_TARGETS = ("W_gate_up", "W_down")
_CONDITION_STREAMS = {
    "image": ("image",),
    "audio": ("audio",),
    "video": ("video", "audio"),
    "video_audio": ("video", "audio"),
}


@register_train_pipeline_config("magi2")
class Magi2TrainPipelineConfig(TrainPipelineConfig):
    hf_ckpt_name_patterns = ("magi-2", "magi2")
    model_backend_path = "miles.backends.fsdp_utils.model_backend.MilesModelBackend"
    model_package = "miles.backends.fsdp_utils.models.native.magi2"
    supports_cfg_training = False
    supports_batched_forward = False
    forward_extra_streams = ("audio",)
    default_video_fps = 25
    lora_implementation = "native"
    # every projection that runs in bf16, the experts' included
    lora_target_modules = [*NON_EXPERT_LORA_TARGETS, *EXPERT_LORA_TARGETS]
    enable_autocast = False
    rollout_video_flow_shift = 7.0
    rollout_audio_flow_shift = 3.0

    @classmethod
    def rollout_encode_uses_vae(cls, args: Namespace) -> bool:
        if args.diffusion_task == "t2va":
            return False
        if args.diffusion_task == "ref2va":
            return True
        raise ValueError(
            "MAGI-2 trainer rollout supports --diffusion-task t2va or ref2va only, "
            f"got {args.diffusion_task!r}"
        )

    @classmethod
    def validate_args(cls, args: Namespace) -> None:
        # The causal VAE decodes 4n+1 frames, and at 25 fps repeats the last one.
        if args.video_fps not in (25, 12.5):
            raise ValueError(f"MAGI-2 Base renders at 25 or 12.5 fps, not --video-fps {args.video_fps:g}")
        tail, frames = int(args.video_fps == 25), args.diffusion_output_num_frames
        if frames is not None and (frames <= tail or (frames - tail - 1) % 4):
            raise ValueError(
                f"MAGI-2 Base renders 4n+{1 + tail} frames at {args.video_fps:g} fps, "
                f"not --diffusion-output-num-frames {frames}"
            )
        # Every check below governs FSDP training; a --debug-rollout-only run builds no trainer.
        if args.debug_rollout_only:
            return
        if args.loss_type not in ("policy_loss", "sft_loss", "dmd2", "art", "custom_loss"):
            raise ValueError(
                f"MAGI-2 trains with --loss-type policy_loss, sft_loss, dmd2, art or custom_loss, not {args.loss_type}"
            )
        if args.micro_batch_size != 1:
            raise ValueError("MAGI-2 packs one sample per forward: pass --micro-batch-size 1")
        if (args.diffusion_forward_dtype, args.fsdp_master_dtype) != ("bf16", "fp32"):
            raise ValueError("MAGI-2 runs with --diffusion-forward-dtype bf16 and --fsdp-master-dtype fp32 only")
        if args.loss_type == "sft_loss" and "audio" not in (args.fsdp_flow_shift or {}):
            raise ValueError("MAGI-2 SFT noises both streams: pass --fsdp-flow-shift visual=...,audio=...")
        if args.loss_type == "dmd2":
            rollout_video_shift = (
                cls.rollout_video_flow_shift if args.diffusion_flow_shift is None else float(args.diffusion_flow_shift)
            )
            # 15/7 repeats in decimal; 6-decimal CLI values like 2.142857 agree to ~1e-7.
            if not math.isclose(
                args.fsdp_flow_shift["visual"] * cls.rollout_audio_flow_shift,
                args.fsdp_flow_shift["audio"] * rollout_video_shift,
                rel_tol=1e-5,
            ):
                raise ValueError(
                    f"MAGI-2 DMD2 needs --fsdp-flow-shift visual : audio = {args.fsdp_flow_shift['visual']} : "
                    f"{args.fsdp_flow_shift['audio']} to equal the rollout shifts "
                    f"{rollout_video_shift} : {cls.rollout_audio_flow_shift}"
                )
        if args.fsdp_attention_backend not in ("_flash_3", "_flash_4"):
            raise ValueError(
                "MAGI-2 attends with sinks: --fsdp-attention-backend takes _flash_3 or _flash_4, "
                f"got {args.fsdp_attention_backend!r}"
            )
        if 0 < args.ulysses_degree < args.sequence_parallel_size and args.ring_algorithm != "gather":
            raise ValueError("MAGI-2 runs a ring stage only with --ring-algorithm gather")

    @classmethod
    def apply_rollout_sampling_params(
        cls, args: Namespace, sampling_params: dict, extra_sampling_params: dict
    ) -> None:
        # The engine takes MAGI-2 Base's frame rate as target.fps, and refuses a request fps other than 25.
        if (fps := sampling_params.pop("fps", None)) is not None:
            extra_sampling_params["target"] = {"fps": fps}

    @classmethod
    def rollout_sample_params(cls, args: Namespace, sample) -> dict:
        task = getattr(args, "diffusion_task", None)
        if task == "t2va" and sample.conditions:
            raise ValueError(
                f"MAGI-2 --diffusion-task t2va takes no reference media, and the dataset row "
                f"{sample.prompt[:60]!r} carries conditions"
            )
        if not sample.conditions:
            if task == "ref2va":
                raise ValueError(
                    f"MAGI-2 --diffusion-task ref2va requires reference conditions, and the dataset row "
                    f"{sample.prompt[:60]!r} has none"
                )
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
            condition_type = condition.get("type")
            streams = _CONDITION_STREAMS.get(condition_type)
            if streams is None:
                raise ValueError(
                    f"MAGI-2 reference condition type must be one of {sorted(_CONDITION_STREAMS)}, "
                    f"got {condition_type!r} on row {sample.prompt[:60]!r}"
                )
            groups.append({f"{stream}_path": condition["uri"] for stream in streams})
        return {"reference_groups": groups}

    def configure(self, args: Namespace) -> None:
        self.sequence_parallel_size = args.sequence_parallel_size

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
