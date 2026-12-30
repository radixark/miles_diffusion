"""MAGI-2 Base trainer-side VAE decoder (TurboVAE video + lazy EAR-VAE audio) matching Magi2BaseDecodingStage."""

from __future__ import annotations

import logging
from argparse import Namespace
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from miles.backends.fsdp_utils.decoder_hub import DecodedMedia, TrainerMediaDecoder, register_trainer_decoder

if TYPE_CHECKING:
    from miles.backends.fsdp_utils.trainer_rollout import TrainerRolloutTask

logger = logging.getLogger(__name__)


def _load_magi2_turbo_vae_on_cpu(ckpt_dir: Path):
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import Magi2BaseTurboLoader

    vae = Magi2BaseTurboLoader.load_vae(ckpt_dir / "turbo_vae")
    return vae.to(device="cpu", dtype=torch.bfloat16).eval().requires_grad_(False)


def _load_magi2_ear_vae_on_cpu(ckpt_dir: Path):
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import Magi2EarLoader

    vae = Magi2EarLoader.load_vae(ckpt_dir / "ear_vae")
    vae = vae.to(device="cpu", dtype=torch.float32).eval().requires_grad_(False)
    vae.fold_weight_norm()
    return vae


@register_trainer_decoder("magi2")
class Magi2TrainerDecoder(TrainerMediaDecoder):
    """MAGI-2 Base video (TurboVAE) + optional audio (EAR-VAE) decoder on trainer GPUs."""

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self._ckpt_dir = Path(args.hf_checkpoint)
        self._turbo_vae = None
        self._audio_vae = None
        self._turbo_fast_enabled = False
        self._audio_fast_enabled = False

    def load_on_cpu(self, *, need_audio: bool = False) -> None:
        if self._turbo_vae is None:
            logger.info("Loading MAGI-2 TurboVAE decoder on CPU for trainer-side rollout decoding")
            self._turbo_vae = _load_magi2_turbo_vae_on_cpu(self._ckpt_dir)
        if need_audio and self._audio_vae is None:
            logger.info("Loading MAGI-2 EAR-VAE audio decoder on CPU for trainer-side rollout decoding")
            self._audio_vae = _load_magi2_ear_vae_on_cpu(self._ckpt_dir)

    def move_to(self, device: torch.device | str, *, include_audio: bool = False) -> None:
        target = torch.device(device)
        if self._turbo_vae is not None:
            self._turbo_vae.to(device=target)
            if target.type == "cuda" and not self._turbo_fast_enabled:
                self._turbo_vae.enable_gpu_ndhwc_fast_path()
                self._turbo_fast_enabled = True
        if include_audio and self._audio_vae is not None:
            self._audio_vae.to(device=target)
            if target.type == "cuda" and not self._audio_fast_enabled:
                self._audio_vae.enable_gpu_fast_path()
                self._audio_fast_enabled = True

    def _decode_video(self, visual_latent: torch.Tensor, *, device: torch.device) -> torch.Tensor:
        from sglang.multimodal_gen.configs.models.vaes.base import get_channelwise_decode_scale_and_shift
        from sglang.multimodal_gen.configs.models.vaes.magi2 import Magi2VideoVAEConfig
        from sglang.multimodal_gen.configs.sample.magi2 import base_tail_frames
        from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import use_vae_decode_quality

        quality = getattr(self.args, "diffusion_quality", None) or "lossless"
        fps = float(getattr(self.args, "video_fps", None) or 25.0)
        z = visual_latent.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        scale, shift = get_channelwise_decode_scale_and_shift(
            Magi2VideoVAEConfig().arch_config,
            device,
            torch.float32,
        )
        with use_vae_decode_quality(self._turbo_vae, quality):
            z_in = (z / scale + shift).to(z.dtype)
            pixels = self._turbo_vae.decode(z_in, return_uint8_thwc=True)
        # pixels: [T, H, W, 3] uint8 on GPU -> append 25fps tail frame -> [3, F, H, W] uint8 on CPU.
        tail = base_tail_frames(fps)
        if tail and pixels.shape[0] > 0:
            pixels = torch.cat([pixels, pixels[-1:]], dim=0)
        return pixels.permute(3, 0, 1, 2).contiguous().cpu()

    def _decode_audio(self, audio_latent: torch.Tensor, *, device: torch.device) -> tuple[torch.Tensor, int]:
        from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import use_vae_decode_quality

        quality = getattr(self.args, "diffusion_quality", None) or "lossless"
        with use_vae_decode_quality(self._audio_vae, quality):
            waveform = self._audio_vae.decode(audio_latent.to(device=device)).float()
        return waveform.contiguous().cpu(), int(self._audio_vae.sample_rate)

    def decode_one(
        self,
        task: TrainerRolloutTask,
        final_latents: dict[str, torch.Tensor],
        *,
        device: torch.device,
        decode_audio: bool,
    ) -> DecodedMedia:
        visual = self._decode_video(final_latents["visual"], device=device)
        if getattr(self.args, "rollout_video_dtype", "fp32") != "uint8":
            visual = visual.float() / 255.0
        audio = None
        sample_rate = None
        if decode_audio and "audio" in final_latents:
            audio, sample_rate = self._decode_audio(final_latents["audio"], device=device)
        return DecodedMedia(visual=visual, audio=audio, audio_sample_rate=sample_rate)
