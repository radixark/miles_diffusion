"""MiniMax H3: Flow-GRPO and SFT through one joint audio/video forward."""

from __future__ import annotations

import functools
import logging
import math
from argparse import Namespace

import torch

from miles.backends.fsdp_utils.models.diffusers.installed_flash_attn import FLASH_ATTN_FUNC_RETURN_LSE_KEYWORD
from miles.utils.types import CondKwargs

from .train_pipeline_config import TrainPipelineConfig, register_train_pipeline_config

logger = logging.getLogger(__name__)

AUDIO_IN_CHANNELS = 32

# (height, width) -> target.aspect_ratio: what sgl-d's minimax_h3_resolve_spatial_shape renders at short edge 768, the
# one MiniMax verifies (area cap: 21:9 gets a 672 short edge)
H3_ROLLOUT_CANVASES = {
    (672, 1536): "21:9",
    (768, 1344): "16:9",
    (768, 1024): "4:3",
    (768, 768): "1:1",
    (1024, 768): "3:4",
    (1344, 768): "9:16",
}
# sgl-d's MINIMAX_H3_CANVAS_MULTIPLE and MINIMAX_H3_MAX_PIXELS
H3_CANVAS_MULTIPLE = 32
H3_MAX_PIXELS = 768 * 1344


def _rollout_target(height: int, width: int) -> tuple[str, int] | None:
    """The aspect ratio and short edge an H3 request names this canvas by.

    Args:
        height: canvas height in pixels.
        width: canvas width in pixels.

    Returns:
        ``(aspect_ratio, short_edge)``: a verified canvas's from the table, another's as the preset that renders it at
        its own short edge (sgl-d's arithmetic below its area cap); None when no preset renders it so.
    """
    if (height, width) in H3_ROLLOUT_CANVASES:
        return H3_ROLLOUT_CANVASES[(height, width)], 768
    short_edge = min(height, width)
    for aspect_ratio in H3_ROLLOUT_CANVASES.values():
        ratio_width, ratio_height = (int(value) for value in aspect_ratio.split(":"))
        ratio = max(ratio_width, ratio_height) / min(ratio_width, ratio_height)
        if short_edge * short_edge * ratio > H3_MAX_PIXELS:
            continue
        # each side to the nearest multiple, as sgl-d rounds it
        rendered_short, rendered_long = (
            int(round(edge / H3_CANVAS_MULTIPLE)) * H3_CANVAS_MULTIPLE for edge in (short_edge, short_edge * ratio)
        )
        canvas = (rendered_short, rendered_long) if ratio_width >= ratio_height else (rendered_long, rendered_short)
        if canvas == (height, width):
            return aspect_ratio, short_edge
    return None


def _checked_rollout_target(height: int, width: int, *, source: str) -> tuple[str, int]:
    """``_rollout_target`` of a canvas an H3 rollout can render as asked; raises for any other."""
    if height % H3_CANVAS_MULTIPLE or width % H3_CANVAS_MULTIPLE:
        raise ValueError(
            f"{source} gives {height}x{width}; each side of an H3 canvas is a multiple of {H3_CANVAS_MULTIPLE}"
        )
    target = _rollout_target(height, width)
    if target is None:
        raise ValueError(
            f"{source} gives {height}x{width}; no H3 aspect ratio renders it at short edge {min(height, width)} within "
            "sgl-d's area cap"
        )
    return target


@functools.cache
def _warn_unverified_canvas(height: int, width: int, aspect_ratio: str, short_edge: int) -> None:
    # once per canvas: a shape strategy's draws are checked group by group
    logger.warning(
        f"{height}x{width} is not an H3 canvas MiniMax verifies; the rollout renders {aspect_ratio} at short edge "
        f"{short_edge}"
    )


# sgl-d's MINIMAX_H3_SUPPORTED_FPS and MINIMAX_H3_MIN/MAX_DURATION_SECONDS
H3_FPS = 24
H3_MIN_DURATION_SECONDS = 4.0
H3_MAX_DURATION_SECONDS = 15.0


def _h3_time_shift_sigmas(num_steps: int, shift: float) -> torch.Tensor:
    """sgl-d's minimax_h3_time_shift_sigmas (no DMD rungs), op for op in float32, so the grid is the engine's bit for
    bit: ``num_steps + 1`` points from 1 to 0, each shifted to ``shift s / (1 + (shift - 1) s)``."""
    base = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float32)
    shifted = torch.unique_consecutive(shift * base / (1 + (shift - 1) * base))
    if shifted[-1].item() > 0.0:
        shifted = torch.cat([shifted, torch.tensor([0.0], dtype=shifted.dtype)])
    return shifted


def _without_padding_tail(layout: dict, token_tags: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Token tags and position ids without the padding tail [cu_seqlens[1], seq_len).

    The engine attends the tail as its own document; the trained DiT attends unmasked, so the tail must not reach it.
    """
    used = int(layout["cu_seqlens"][1])
    return token_tags[:used], layout["img_position_ids"][:used]


@register_train_pipeline_config("h3")
class H3TrainPipelineConfig(TrainPipelineConfig):
    """MiniMax H3: GRPO and SFT of t2va or Ref2VA, through one packed forward over video and audio."""

    tasks = ("t2va", "ref2va")
    hf_ckpt_name_patterns = ("minimax-h3", "minimax_h3", "/h3")
    model_backend_path = "miles.backends.fsdp_utils.model_backend.MilesModelBackend"
    model_package = "miles.backends.fsdp_utils.models.native.h3"
    supports_cfg_training = False
    # Video and audio rows share one attention sequence, so the forward reads both.
    forward_extra_streams = ("audio",)
    # No loss reaches the audio head when --fsdp-supervised-streams leaves audio out and no --diffusion-kl-beta
    # regularizes it, so its LoRA may hold no optimizer state.
    optimizer_state_allowed_missing = ["audio"]
    enable_autocast = False
    # The train forward reads each sample's grid off its own rollout (the packed layout in its denoising env), and a
    # micro-batch holds one packed sequence, so samples of different canvases never share a forward.
    supports_mixed_resolution = True
    # sgl-d's canvas grid: 16x VAE downsample x 2x2 patch
    resolution_granularity = H3_CANVAS_MULTIPLE
    # The packed layout carries each sample's video and audio length too.
    supports_mixed_num_frames = True
    attention_output_cache_backends = tuple(FLASH_ATTN_FUNC_RETURN_LSE_KEYWORD)

    lora_target_modules = [
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
        "ff.net.0.proj",
        "ff.net.2",
    ]

    @classmethod
    def validate_args(cls, args: Namespace) -> None:
        if args.loss_type == "sft_loss" and args.micro_batch_size != 1:
            raise ValueError("H3 packed SFT requires --micro-batch-size 1")
        # The visual shift would mis-set the audio's corruption sigmas and AdaLN conditioning.
        if args.loss_type == "sft_loss" and "audio" not in (args.fsdp_flow_shift or {}):
            raise ValueError("H3 SFT requires --fsdp-flow-shift visual=...,audio=...")
        # The package attends a ring stage over gathered keys and values and has no rotating form.
        if 0 < args.ulysses_degree < args.sequence_parallel_size and args.ring_algorithm != "gather":
            raise ValueError(
                "H3 runs a ring stage (--ulysses-degree below the SP size) only with --ring-algorithm gather"
            )
        # The checkpoint keeps the Ref2VA DiT in a component of its own; an engine serves either one as transformer.
        ref2va = args.diffusion_task == "ref2va"
        component = "transformer_ref" if ref2va else "transformer"
        if args.hf_checkpoint_components != {"transformer": component}:
            raise ValueError(
                f"H3 trains its DiT as the module transformer, and --diffusion-task {args.diffusion_task} reads it "
                f"from the checkpoint's {component} component: pass --update-weight-target-module transformer "
                f"--hf-checkpoint-component transformer={component}, got {args.hf_checkpoint_components}"
            )
        if args.loss_type == "sft_loss":
            return
        # SFT's encoder checks these against its target media instead
        height, width = args.diffusion_height, args.diffusion_width
        target = _checked_rollout_target(height, width, source="--diffusion-height / --diffusion-width")
        if (height, width) not in H3_ROLLOUT_CANVASES:
            logger.warning(
                f"--diffusion-height / --diffusion-width gives {height}x{width}, not an H3 canvas MiniMax verifies; "
                f"the rollout renders {target[0]} at short edge {target[1]}"
            )
        cls.check_rollout_num_frames(args.diffusion_output_num_frames, source="--diffusion-output-num-frames")
        # A Ref2VA pair's reference audio rows take the audio time, which only Flow-GRPO and DMD2 feed.
        if ref2va and args.loss_type not in ("policy_loss", "dmd2") and not args.debug_rollout_only:
            raise ValueError(
                "H3 Ref2VA rollouts train under --loss-type policy_loss (Flow-GRPO) or dmd2, or render with "
                "--debug-rollout-only"
            )
        if ref2va and args.custom_generate_function_path is not None:
            raise ValueError(
                "H3 Ref2VA requests take their conditions from the built-in generate path: drop "
                "--custom-generate-function-path"
            )
        # An engine loads one weight partition when it starts and serves that partition's tasks alone.
        variant = "ref2va" if ref2va else "fl2va"
        if (args.sglang_model_variant or "fl2va").lower() != variant or args.sglang_model_subfolder is not None:
            raise ValueError(
                f"H3 --diffusion-task {args.diffusion_task} needs engines on the {variant} partition: "
                f"--sglang-model-variant {variant} and no --sglang-model-subfolder, got "
                f"{args.sglang_model_variant} and {args.sglang_model_subfolder}"
            )
        # A render has no critic.
        if args.loss_type == "dmd2" and not args.debug_rollout_only:
            if args.diffusion_flow_shift is None:
                raise ValueError(
                    "H3 DMD2 needs --diffusion-flow-shift: the critic's two shifts are checked against the rollout's"
                )
            # The teacher is scored where the rollout pairs the two clocks: one step index through both shifts.
            if not math.isclose(
                args.fsdp_flow_shift["visual"] * args.diffusion_audio_flow_shift,
                args.fsdp_flow_shift["audio"] * args.diffusion_flow_shift,
            ):
                raise ValueError(
                    f"H3 DMD2 needs --fsdp-flow-shift visual : audio = {args.fsdp_flow_shift['visual']} : "
                    f"{args.fsdp_flow_shift['audio']} to equal --diffusion-flow-shift : "
                    f"--diffusion-audio-flow-shift = {args.diffusion_flow_shift} : {args.diffusion_audio_flow_shift}"
                )

    @classmethod
    def apply_rollout_sampling_params(
        cls,
        args: Namespace,
        sampling_params: dict,
        extra_sampling_params: dict,
    ) -> None:
        aspect_ratio, short_edge = _rollout_target(args.diffusion_height, args.diffusion_width)
        extra_sampling_params.update(
            {
                "task": args.diffusion_task,
                # A Ref2VA request takes its sample's own conditions from rollout_sample_params.
                "conditions": [],
                "target": {
                    "short_edge": short_edge,
                    "aspect_ratio": aspect_ratio,
                    "duration_seconds": args.diffusion_output_num_frames / H3_FPS,
                },
                "audio_flow_shift": float(args.diffusion_audio_flow_shift),
                "reference_resize_mode": args.diffusion_h3_reference_resize_mode,
            }
        )
        if args.diffusion_flow_shift is not None:
            extra_sampling_params["flow_shift"] = float(args.diffusion_flow_shift)
        # MiniMaxH3SamplingParams marks CFG/canvas fields init=False; canvas comes from target.
        extra_sampling_params.pop("guidance_scale_2", None)
        for key in (
            "guidance_scale",
            "guidance_scale_2",
            "true_cfg_scale",
            "negative_prompt",
            "width",
            "height",
            "num_frames",
            "fps",
        ):
            sampling_params.pop(key, None)

    @classmethod
    def rollout_step_grids(cls, args: Namespace) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Each stream's rollout steps on its own time-shift grid (visual --diffusion-flow-shift, audio
        --diffusion-audio-flow-shift): sgl-d's float32 sigmas and, as its rollout replays them, sigma x 1000."""
        if args.diffusion_flow_shift is None:
            raise ValueError(
                "H3 --dmd2-skip-engine-denoising needs --diffusion-flow-shift to rebuild the visual rollout step grid"
            )
        grids = {}
        for stream_name, shift in (("visual", args.diffusion_flow_shift), ("audio", args.diffusion_audio_flow_shift)):
            sigmas = _h3_time_shift_sigmas(args.diffusion_num_steps, float(shift))
            # sgl-d's minimax_h3_rollout._replay_timesteps
            grids[stream_name] = (sigmas[:-1] * 1000.0, sigmas)
        return grids

    @classmethod
    def check_rollout_resolution(cls, height: int, width: int, *, source: str) -> None:
        aspect_ratio, short_edge = _checked_rollout_target(height, width, source=source)
        if (height, width) not in H3_ROLLOUT_CANVASES:
            _warn_unverified_canvas(height, width, aspect_ratio, short_edge)

    @classmethod
    def apply_rollout_resolution(cls, sampling_params: dict, height: int, width: int) -> None:
        aspect_ratio, short_edge = _rollout_target(height, width)
        extra = sampling_params["extra_sampling_params"]
        sampling_params["extra_sampling_params"] = {
            **extra,
            "target": {**extra["target"], "aspect_ratio": aspect_ratio, "short_edge": short_edge},
        }

    @classmethod
    def check_rollout_num_frames(cls, num_frames: int, *, source: str) -> None:
        duration = num_frames / H3_FPS
        if not H3_MIN_DURATION_SECONDS <= duration <= H3_MAX_DURATION_SECONDS:
            raise ValueError(
                f"{source} {num_frames} is {duration:g} s at {H3_FPS} fps; an H3 rollout renders "
                f"{H3_MIN_DURATION_SECONDS:g} to {H3_MAX_DURATION_SECONDS:g} s"
            )

    @classmethod
    def apply_rollout_num_frames(cls, sampling_params: dict, num_frames: int) -> None:
        extra = sampling_params["extra_sampling_params"]
        sampling_params["extra_sampling_params"] = {
            **extra,
            "target": {**extra["target"], "duration_seconds": num_frames / H3_FPS},
        }

    @classmethod
    def rendered_num_frames(cls, num_frames: int) -> int:
        # sgl-d renders round(duration_seconds * 24) frames snapped up to its 17n+5 grid (minimax_h3_align_frame_count)
        return num_frames + (5 - num_frames) % 17

    @classmethod
    def rollout_sample_params(cls, args: Namespace, sample) -> dict:
        if args.diffusion_task != "ref2va":
            if sample.conditions:
                raise ValueError(
                    f"H3 --diffusion-task {args.diffusion_task} takes no reference media, and the dataset row "
                    f"{sample.prompt[:60]!r} carries conditions"
                )
            return {}
        # A keyframe pins target rows; its replay through a rollout is not validated.
        if not sample.conditions or any(condition.get("role") != "reference" for condition in sample.conditions):
            raise ValueError(
                f"H3 Ref2VA rolls out on reference conditions: the dataset row {sample.prompt[:60]!r} has "
                f"{sample.conditions}"
            )
        return {"conditions": sample.conditions}

    def prepare_cond_kwargs(self, cond: CondKwargs | None, device: torch.device) -> dict:
        if cond is None:
            return {}
        kwargs: dict = {}
        if cond.encoder_hidden_states:
            enc = torch.cat(cond.encoder_hidden_states).to(device)
            if enc.ndim == 2:
                enc = enc.unsqueeze(0)
            kwargs["encoder_hidden_states"] = enc
        if cond.h3_packed_layout is not None:
            kwargs["h3_packed_layout"] = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in cond.h3_packed_layout.items()
            }
        if cond.h3_token_tags is not None:
            kwargs["h3_token_tags"] = cond.h3_token_tags.to(device)
        if cond.h3_reference_visual is not None:
            kwargs["h3_reference_visual"] = cond.h3_reference_visual.to(device)
            kwargs["h3_reference_audio"] = cond.h3_reference_audio.to(device)
            kwargs["h3_reference_visual_timestep"] = cond.h3_reference_visual_timestep
            kwargs["h3_reference_audio_timestep"] = cond.h3_reference_audio_timestep
        # A rollout always generates the soundtrack.
        kwargs["h3_target_has_soundtrack"] = True
        return kwargs

    def collate_cond_for_sample_batch(
        self,
        per_sample_cond_kwargs: list[dict],
        device: torch.device,
        pad_to_len: int | None = None,
    ) -> dict:
        if len(per_sample_cond_kwargs) != 1:
            raise NotImplementedError("H3 GRPO currently requires micro-batch-size-sample=1")
        return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in per_sample_cond_kwargs[0].items()}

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
        """Pack the target rows of each stream, plus any reference rows, and run one joint H3 forward.

        Each row group gets its own time through ``timestep_indices``; text keeps the target video time:

            row group         rows                 time                             when
            target video      update_mask          visual                           always
            target audio      audio_update_mask    audio                            latents_input has audio
            reference video   ~update_mask         max(visual, reference visual)    pos_cond has references (Ref2VA)
            reference audio   ~audio_update_mask   max(audio, reference audio)      pos_cond has references (Ref2VA)

        SFT, Flow-GRPO and DMD2 feed both streams. NFT feeds the visual stream alone, so its audio rows stay zero
        at the video time.
        """
        del neg_cond, joint_cond, use_cfg, cfg_batching, guidance_scale, true_cfg_scale
        cond = pos_cond
        visual = latents_input["visual"]
        device, dtype = visual.device, visual.dtype
        if visual.shape[0] != 1:
            raise NotImplementedError("H3 packed forward supports batch size 1 for now")

        layout = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in cond["h3_packed_layout"].items()}
        token_tags, position_ids = _without_padding_tail(layout, torch.as_tensor(cond["h3_token_tags"], device=device))
        visual_positions = layout["img_pos"].view(-1).long()
        audio_positions = layout["audio_pos"].view(-1).long()
        visual_mask = layout["update_mask"].view(-1).bool()
        # A t2va layout packs every audio row as a target and carries no audio_update_mask.
        audio_mask = (
            layout.get("audio_update_mask", torch.ones_like(audio_positions, dtype=torch.bool)).view(-1).bool()
        )

        # The transformer takes one row block per modality, each ordered like its ``*_indices``, and scatters them
        # into the packed buffer itself. H3 time runs from t=0 noise to t=1 clean.
        visual_hidden = torch.zeros(1, int(visual_positions.shape[0]), visual.shape[-1], device=device, dtype=dtype)
        visual_hidden[0, visual_mask] = visual[0].to(dtype)
        audio_hidden = torch.zeros(1, int(audio_positions.shape[0]), AUDIO_IN_CHANNELS, device=device, dtype=dtype)
        visual_time = 1.0 - (timesteps_input["visual"].float() / float(self.num_train_timesteps)).view(-1)
        times = [visual_time]
        timestep_indices = torch.zeros(token_tags.shape[0], device=device, dtype=torch.long)
        if "audio" in latents_input:
            audio_hidden[0, audio_mask] = latents_input["audio"][0].to(dtype)
            audio_time = 1.0 - (timesteps_input["audio"].float() / float(self.num_train_timesteps)).view(-1)
            timestep_indices[audio_positions[audio_mask]] = len(times)
            times.append(audio_time)
        if "h3_reference_visual" in cond:
            visual_hidden[0, ~visual_mask] = cond["h3_reference_visual"].to(device=device, dtype=dtype)
            audio_hidden[0, ~audio_mask] = cond["h3_reference_audio"].to(device=device, dtype=dtype)
            timestep_indices[visual_positions[~visual_mask]] = len(times)
            times.append(visual_time.clamp_min(cond["h3_reference_visual_timestep"]))
            timestep_indices[audio_positions[~audio_mask]] = len(times)
            times.append(audio_time.clamp_min(cond["h3_reference_audio_timestep"]))

        out = model(
            hidden_states=visual_hidden,
            audio_hidden_states=audio_hidden,
            encoder_hidden_states=cond["encoder_hidden_states"].to(device=device, dtype=dtype),
            timestep=torch.cat(times).to(dtype),
            timestep_indices=timestep_indices,
            token_tags=token_tags.long(),
            position_ids=position_ids.to(device=device, dtype=torch.float32),
            video_indices=visual_positions,
            audio_indices=audio_positions,
            text_indices=layout["text_pos"].view(-1).long(),
        )
        # H3 predicts clean - noise; the shared flow objective predicts noise - clean.
        visual_velocity = out[0] if isinstance(out, tuple) else out.sample
        predictions = {"visual": (-visual_velocity[:, visual_mask]).to(dtype)}
        # A silent target's audio rows are noised silence: they keep the packed sequence native but carry no loss.
        if "audio" in latents_input and cond["h3_target_has_soundtrack"]:
            audio_velocity = out[1] if isinstance(out, tuple) else out.audio_sample
            predictions["audio"] = (-audio_velocity[:, audio_mask]).to(dtype)
        return predictions

    def cfg_combine(
        self,
        noise_pred_pos: torch.Tensor,
        noise_pred_neg: torch.Tensor,
        guidance_scale: float,
        true_cfg_scale: float | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("H3 distilled CFG into the checkpoint; the forward is unguided")
