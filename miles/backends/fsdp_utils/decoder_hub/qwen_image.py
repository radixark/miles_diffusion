"""Qwen-Image trainer-side VAE decoder matching SGLang's QwenImagePipelineConfig decode path."""

from __future__ import annotations

import logging
from argparse import Namespace
from typing import TYPE_CHECKING

import torch

from miles.backends.fsdp_utils.decoder_hub import DecodedMedia, TrainerMediaDecoder, register_trainer_decoder

if TYPE_CHECKING:
    from miles.backends.fsdp_utils.trainer_rollout import TrainerRolloutTask

logger = logging.getLogger(__name__)


def _unpack_qwen_image_latents(
    latents: torch.Tensor,
    *,
    patch_h: int,
    patch_w: int,
) -> torch.Tensor:
    """Unpack 2x2 packed token rows ``[patch_h * patch_w, C * 4]`` to ``[1, C, 1, patch_h * 2, patch_w * 2]``."""
    if latents.ndim == 2:
        latents = latents.unsqueeze(0)
    batch_size, seq_len, packed_channels = latents.shape
    if seq_len != patch_h * patch_w:
        raise ValueError(f"Qwen-Image packed latent length {seq_len} does not match patch grid {patch_h}x{patch_w}")
    if packed_channels % 4 != 0:
        raise ValueError(f"Qwen-Image packed channel dim must be divisible by 4, got {packed_channels}")
    channels = packed_channels // 4
    unpacked = latents.view(batch_size, patch_h, patch_w, channels, 2, 2)
    unpacked = unpacked.permute(0, 3, 1, 4, 2, 5).reshape(batch_size, channels, 1, patch_h * 2, patch_w * 2)
    return unpacked.contiguous()


def _resolve_patch_grid(task: TrainerRolloutTask, args: Namespace) -> tuple[int, int]:
    """Read (patch_h, patch_w) from img_shapes when present (mixed resolutions), else from task canvas."""
    pos_cond = task.denoising_env.pos_cond_kwargs if task.denoising_env is not None else None
    img_shapes = getattr(pos_cond, "img_shapes", None)
    if img_shapes:
        first = img_shapes[0]
        if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple)):
            first = first[0]
        if len(first) == 3:
            return int(first[1]), int(first[2])
    height = int(task.height if task.height is not None else args.diffusion_height)
    width = int(task.width if task.width is not None else args.diffusion_width)
    if height % 16 != 0 or width % 16 != 0:
        raise ValueError(f"Qwen-Image canvas must be divisible by 16, got {height}x{width}")
    return height // 16, width // 16


@register_trainer_decoder("qwen_image")
class QwenImageTrainerDecoder(TrainerMediaDecoder):
    """Qwen-Image AutoencoderKLQwenImage decoder with CPU-resident offload."""

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self._vae = None
        self._latents_mean: torch.Tensor | None = None
        self._latents_std: torch.Tensor | None = None

    def load_on_cpu(self, *, need_audio: bool = False) -> None:
        del need_audio
        if self._vae is not None:
            return
        from diffusers import AutoencoderKLQwenImage

        logger.info("Loading Qwen-Image VAE on CPU for trainer-side rollout decoding")
        vae = AutoencoderKLQwenImage.from_pretrained(
            self.args.hf_checkpoint,
            subfolder="vae",
            torch_dtype=torch.bfloat16,
        )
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
        del decode_audio
        patch_h, patch_w = _resolve_patch_grid(task, self.args)
        latent = _unpack_qwen_image_latents(
            final_latents[self.args.primary_stream],
            patch_h=patch_h,
            patch_w=patch_w,
        ).to(device=device, dtype=torch.float32)
        mean = self._latents_mean.to(device=device, dtype=torch.float32)
        std = self._latents_std.to(device=device, dtype=torch.float32)
        latent = (latent * std + mean).to(dtype=self._vae.dtype)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            decoded = self._vae.decode(latent, return_dict=False)[0]
        # [1, C, 1, H, W] -> [C, 1, H, W] float32 in [0, 1] on CPU.
        visual = (decoded[0].float() / 2.0 + 0.5).clamp(0.0, 1.0).contiguous().cpu()
        return DecodedMedia(visual=visual)
