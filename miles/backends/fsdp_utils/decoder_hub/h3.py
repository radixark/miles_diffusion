"""MiniMax H3 trainer-side VAE decoder (video + lazy audio) matching SGLang's MiniMaxH3DecodingStage."""

from __future__ import annotations

import json
import logging
import os
from argparse import Namespace
from typing import TYPE_CHECKING

import torch

from miles.backends.fsdp_utils.decoder_hub import DecodedMedia, TrainerMediaDecoder, register_trainer_decoder

if TYPE_CHECKING:
    from miles.backends.fsdp_utils.trainer_rollout import TrainerRolloutTask

logger = logging.getLogger(__name__)

_H3_VIDEO_LATENT_CHANNELS = 24
_H3_VIDEO_PATCH_SIZE = (1, 2, 2)
_H3_AUDIO_CHANNELS = 2


def _resolve_h3_pipeline_config(ckpt_dir: str, hf_checkpoint: str):
    """Resolve the variant-specific H3 PipelineConfig via SGLang's registry without hitting HF Hub."""
    from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import MiniMaxH3PipelineConfig
    from sglang.multimodal_gen.registry import get_model_info, get_non_diffusers_pipeline_name

    for candidate in dict.fromkeys((hf_checkpoint, ckpt_dir)):
        if not candidate:
            continue
        if get_non_diffusers_pipeline_name(candidate) is not None or os.path.isdir(candidate):
            info = get_model_info(candidate, backend="sglang")
            if info is not None and info.pipeline_config_cls is not None:
                return info.pipeline_config_cls()
    return MiniMaxH3PipelineConfig()


def _ensure_sglang_server_args(ckpt_dir: str, hf_checkpoint: str):
    """Initialize SGLang global ServerArgs once from the local checkpoint and return its PipelineConfig."""
    from sglang.multimodal_gen.runtime.server_args.server_args import (
        ServerArgs,
        get_global_server_args,
        set_global_server_args,
    )

    try:
        return get_global_server_args().pipeline_config
    except ValueError:
        pipeline_config = _resolve_h3_pipeline_config(ckpt_dir, hf_checkpoint)
        subfolder = "FL2VA" if os.path.isdir(os.path.join(ckpt_dir, "FL2VA")) else None
        set_global_server_args(
            ServerArgs(
                model_path=ckpt_dir,
                model_subfolder=subfolder,
                pipeline_config=pipeline_config,
            )
        )
        return pipeline_config


def _resolve_h3_checkpoint_dir(hf_checkpoint: str) -> str:
    from miles.rollout.encoder_hub.h3.common import checkpoint_dir

    return checkpoint_dir(
        hf_checkpoint,
        ["FL2VA/video_vae/*", "FL2VA/audio_vae/*", "video_vae/*", "audio_vae/*"],
    )


def _resolve_component_dir(ckpt_dir: str, component: str) -> str:
    fl2va_dir = os.path.join(ckpt_dir, "FL2VA", component)
    if os.path.isdir(fl2va_dir):
        return fl2va_dir
    return os.path.join(ckpt_dir, component)


def _load_filtered_state(vae, safetensors_path: str) -> None:
    """Load decoder-only safetensors weights matching SGLang VAELoader's key filter and weight_norm handling."""
    from safetensors.torch import load_file
    from sglang.multimodal_gen.runtime.loader.utils import adopt_plain_weight_norm_state

    state = load_file(safetensors_path)
    key_filter = getattr(vae, "checkpoint_key_filter", None)
    if key_filter is not None:
        state = {name: tensor for name, tensor in state.items() if key_filter(name)}
    adopt_plain_weight_norm_state(vae, state)
    vae.load_state_dict(state, strict=True)


def _load_h3_video_vae_on_cpu(ckpt_dir: str):
    """Load MiniMaxH3VideoVAE decoder-only weights in SGLang's exact fp16-autocast layout."""
    from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import MiniMaxH3VideoVAEConfig
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE
    from sglang.multimodal_gen.runtime.platforms import current_platform

    vae_dir = _resolve_component_dir(ckpt_dir, "video_vae")
    with open(os.path.join(vae_dir, "config.json")) as f:
        vae_json = json.load(f)

    # Single-device worker decode with encoder skipped: saves ~0.68 GiB of unused encoder weights on host and GPU.
    config = MiniMaxH3VideoVAEConfig(
        load_encoder=False,
        use_parallel_decode=False,
        use_parallel_tiling=False,
    )
    config.update_model_arch(vae_json)
    config.post_init()

    vae = MiniMaxH3VideoVAE(config)
    source_subdir = vae_json.get("source_path")
    source_dir = os.path.join(vae_dir, source_subdir) if source_subdir else vae_dir
    _load_filtered_state(vae, os.path.join(source_dir, vae_json["source_safetensors_path"]))
    # Matches MiniMaxH3PipelineConfig.vae_decode_precision == "fp16" and halves decoder bytes (~4.5 GiB).
    vae.prepare_decoder_autocast_weights(torch.float16)
    vae = current_platform.optimize_vae(vae)
    vae.eval()
    return vae, config.arch_config


def _load_h3_audio_vae_on_cpu(ckpt_dir: str):
    """Load MiniMaxH3AudioVAE decoder-only weights in fp32 matching SGLang's MiniMaxH3DecodingStage."""
    from sglang.multimodal_gen.configs.models.vaes.minimax_h3_audio import MiniMaxH3AudioVAEConfig
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3AudioVAE

    vae_dir = _resolve_component_dir(ckpt_dir, "audio_vae")
    with open(os.path.join(vae_dir, "config.json")) as f:
        vae_json = json.load(f)

    # Decoder-only omits the encoder (~0.32 GiB) and its AttnProjection module.
    config = MiniMaxH3AudioVAEConfig(load_encoder=False)
    config.update_model_arch(vae_json)
    config.post_init()

    vae = MiniMaxH3AudioVAE(config)
    source_subdir = vae_json.get("source_path")
    source_dir = os.path.join(vae_dir, source_subdir) if source_subdir else vae_dir
    _load_filtered_state(vae, os.path.join(source_dir, vae_json["source_safetensors_path"]))
    vae = vae.to(dtype=torch.float32).eval()
    return vae, config.arch_config


@register_trainer_decoder("h3")
class H3TrainerDecoder(TrainerMediaDecoder):
    """MiniMax H3 video + optional audio decoder running SGLang's exact decode path on trainer GPUs."""

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self._ckpt_dir: str | None = None
        self._trim_audio_to_video: bool = False
        self._video_vae = None
        self._video_arch = None
        self._audio_vae = None
        self._audio_arch = None

    def load_on_cpu(self, *, need_audio: bool = False) -> None:
        if self._ckpt_dir is None:
            self._ckpt_dir = _resolve_h3_checkpoint_dir(self.args.hf_checkpoint)
        if self._video_vae is None:
            pipeline_config = _ensure_sglang_server_args(self._ckpt_dir, self.args.hf_checkpoint)
            self._trim_audio_to_video = bool(pipeline_config.trim_audio_to_video)
            logger.info("Loading MiniMax H3 video VAE on CPU for trainer-side rollout decoding")
            self._video_vae, self._video_arch = _load_h3_video_vae_on_cpu(self._ckpt_dir)
        if need_audio and self._audio_vae is None:
            logger.info("Loading MiniMax H3 audio VAE on CPU for trainer-side rollout decoding")
            self._audio_vae, self._audio_arch = _load_h3_audio_vae_on_cpu(self._ckpt_dir)

    def move_to(self, device: torch.device | str, *, include_audio: bool = False) -> None:
        if self._video_vae is not None:
            self._video_vae.to(device=device)
        if include_audio and self._audio_vae is not None:
            self._audio_vae.to(device=device)

    def _decode_video(
        self,
        visual_rows: torch.Tensor,
        *,
        target_height: int,
        target_width: int,
        device: torch.device,
    ) -> torch.Tensor:
        from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
        from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
        from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import use_vae_fast_path
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_tokens import (
            minimax_h3_unpatchify_video_tokens,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
            _canonical_visual_video_frames,
            _reverse_normalize_latents,
        )

        if target_height % 32 != 0 or target_width % 32 != 0:
            raise ValueError(f"MiniMax H3 target canvas must be divisible by 32, got {target_height}x{target_width}")
        patch_h = target_height // 32
        patch_w = target_width // 32
        spatial_tokens = patch_h * patch_w
        if visual_rows.ndim != 2 or visual_rows.shape[0] % spatial_tokens != 0:
            raise ValueError(
                f"MiniMax H3 visual rows shape {tuple(visual_rows.shape)} is incompatible with "
                f"target canvas {target_height}x{target_width} (spatial_tokens={spatial_tokens})"
            )
        latent_t = int(visual_rows.shape[0]) // spatial_tokens

        visual_latent = minimax_h3_unpatchify_video_tokens(
            visual_rows.to(device=device, dtype=torch.float32),
            latent_shape=(latent_t, patch_h, patch_w, _H3_VIDEO_LATENT_CHANNELS),
            patch_size=_H3_VIDEO_PATCH_SIZE,
        )
        visual_decode_latent = _reverse_normalize_latents(
            visual_latent,
            mean_values=self._video_arch.latents_mean,
            std_values=self._video_arch.latents_std,
            name="video_vae",
        )
        with (
            torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"),
            use_vae_fast_path(self._video_vae, quality_allows(self.args.diffusion_quality, "lossless")),
            set_forward_context(current_timestep=0, attn_metadata=None),
        ):
            decoded = self._video_vae.decode_base(visual_decode_latent)
        frames = self._video_vae.processor.revert_tensor(decoded, runtime_owned=True)
        frames = _canonical_visual_video_frames(frames, batch_size=1)
        h, w = int(frames.shape[-2]), int(frames.shape[-1])
        if h < target_height or w < target_width:
            raise ValueError(
                f"Decoded MiniMax H3 video {h}x{w} is smaller than target canvas {target_height}x{target_width}"
            )
        if h != target_height or w != target_width:
            frames = frames[..., :target_height, :target_width]
        # [1, C, F, H, W] -> [C, F, H, W] float32 in [0, 1] on CPU.
        return frames[0].to(dtype=torch.float32).contiguous().cpu()

    def _decode_audio(
        self,
        audio_rows: torch.Tensor,
        *,
        device: torch.device,
        num_frames: int | None = None,
    ) -> tuple[torch.Tensor, int]:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_tokens import (
            minimax_h3_unpack_audio_tokens,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
            _canonical_output_audio_waveform,
            _deterministic_audio_decode_context,
            _reverse_normalize_latents,
        )

        audio_latent = minimax_h3_unpack_audio_tokens(
            audio_rows.to(device=device, dtype=torch.float32),
            audio_t=int(audio_rows.shape[0]),
            audio_channel=_H3_AUDIO_CHANNELS,
        )
        audio_decode_latent = _reverse_normalize_latents(
            audio_latent,
            mean_values=self._audio_arch.latents_mean,
            std_values=self._audio_arch.latents_std,
            name="audio_vae",
        )
        with _deterministic_audio_decode_context():
            waveform = self._audio_vae.decode(audio_decode_latent)
        waveform = _canonical_output_audio_waveform(waveform, batch_size=1)
        sample_rate = int(self._audio_vae.sample_rate)
        if self._trim_audio_to_video and num_frames and self.args.video_fps:
            num_samples = round(int(num_frames) / float(self.args.video_fps) * sample_rate)
            if 0 < num_samples < int(waveform.shape[-1]):
                waveform = waveform[..., :num_samples].contiguous()
        return waveform[0].to(dtype=torch.float32).contiguous().cpu(), sample_rate

    def decode_one(
        self,
        task: TrainerRolloutTask,
        final_latents: dict[str, torch.Tensor],
        *,
        device: torch.device,
        decode_audio: bool,
    ) -> DecodedMedia:
        target_height = int(task.height if task.height is not None else self.args.diffusion_height)
        target_width = int(task.width if task.width is not None else self.args.diffusion_width)
        visual = self._decode_video(
            final_latents["visual"],
            target_height=target_height,
            target_width=target_width,
            device=device,
        )
        audio = None
        sample_rate = None
        if decode_audio and "audio" in final_latents:
            audio, sample_rate = self._decode_audio(
                final_latents["audio"],
                device=device,
                num_frames=int(visual.shape[1]),
            )
        return DecodedMedia(visual=visual, audio=audio, audio_sample_rate=sample_rate)
