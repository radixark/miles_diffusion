"""Wan2.2 trainer-side VAE decoder matching SGLang's WanPipeline decode path."""

from __future__ import annotations

import logging
from argparse import Namespace
from typing import TYPE_CHECKING

import torch

from miles.backends.fsdp_utils.decoder_hub import (
    DecodedMedia,
    TrainerMediaDecoder,
    register_trainer_decoder,
)

if TYPE_CHECKING:
    from miles.backends.fsdp_utils.trainer_rollout import TrainerRolloutTask

logger = logging.getLogger(__name__)


@register_trainer_decoder("wan2_2")
class Wan2_2TrainerDecoder(TrainerMediaDecoder):
    """Wan2.2 AutoencoderKLWan decoder with tiling enabled and CPU-resident offload."""

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self._vae = None
        self._latents_mean: torch.Tensor | None = None
        self._latents_std: torch.Tensor | None = None

    def load_on_cpu(self, *, need_audio: bool = False) -> None:
        del need_audio
        if self._vae is not None:
            return
        from diffusers import AutoencoderKLWan

        logger.info("Loading Wan2.2 VAE on CPU for trainer-side rollout decoding")
        vae = AutoencoderKLWan.from_pretrained(
            self.args.hf_checkpoint,
            subfolder="vae",
            torch_dtype=torch.float32,
        )
        if hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        vae.eval()
        self._vae = vae
        z_dim = int(vae.config.z_dim)
        self._latents_mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
        self._latents_std = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, z_dim, 1, 1, 1)

    def move_to(self, device: torch.device | str, *, include_audio: bool = False) -> None:
        del include_audio
        if self._vae is not None:
            self._vae.to(device=device)

    def decode_one(
        self,
        task: TrainerRolloutTask,
        final_latents: dict[str, torch.Tensor],
        *,
        device: torch.device,
        decode_audio: bool,
    ) -> DecodedMedia:
        del task, decode_audio
        latent = final_latents[self.args.primary_stream]
        if latent.ndim == 4:
            latent = latent.unsqueeze(0)
        latent = latent.to(device=device, dtype=torch.float32)
        mean = self._latents_mean.to(device=device, dtype=torch.float32)
        std = self._latents_std.to(device=device, dtype=torch.float32)
        latent = (latent * std + mean).to(dtype=self._vae.dtype)
        decoded = self._vae.decode(latent, return_dict=False)[0]
        # [1, C, F, H, W] -> [C, F, H, W] float32 in [0, 1] on CPU.
        visual = (decoded[0].float() / 2.0 + 0.5).clamp(0.0, 1.0).contiguous().cpu()
        return DecodedMedia(visual=visual)
