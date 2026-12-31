"""Trainer-side VAE decoder registry for Flow-GRPO and online eval under --rollout-denoise-backend trainer.

Each decoder is loaded lazily on CPU only when a rank actually decodes media,
moved to GPU once per rollout batch after FSDP DiT reshard/sleep, and returned
to CPU immediately after decoding so Denoise and Train pay zero GPU VAE memory.
"""

from __future__ import annotations

import importlib
import time
from abc import ABC, abstractmethod
from argparse import Namespace
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from miles.utils.memory_utils import clear_memory
from miles.utils.processing_utils import image_or_video_to_uint8

if TYPE_CHECKING:
    from miles.backends.fsdp_utils.trainer_rollout import TrainerRolloutTask

__all__ = [
    "DecodedMedia",
    "TrainerMediaDecoder",
    "create_trainer_decoder",
    "get_trainer_decoder_cls",
    "has_trainer_decoder",
    "register_trainer_decoder",
    "registered_trainer_decoders",
]

_REGISTRY: dict[str, type[TrainerMediaDecoder]] = {}
_BUILTIN_MODULES = (
    "miles.backends.fsdp_utils.decoder_hub.h3",
    "miles.backends.fsdp_utils.decoder_hub.qwen_image",
    "miles.backends.fsdp_utils.decoder_hub.wan2_2",
)
_BUILTINS_LOADED = False


def _ensure_builtins_loaded() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    for module_name in _BUILTIN_MODULES:
        importlib.import_module(module_name)


@dataclass
class DecodedMedia:
    """Decoded per-sample media on CPU in the exact layout rm_hub and eval_media consume."""

    # Canonical [C, F, H, W] CPU tensor (uint8 [0, 255] or float32 [0, 1]).
    visual: torch.Tensor
    # Optional [C, L] float32 CPU waveform.
    audio: torch.Tensor | None = None
    audio_sample_rate: int | None = None


class TrainerMediaDecoder(ABC):
    """Model-family VAE decoder with CPU-resident offload lifecycle."""

    def __init__(self, args: Namespace) -> None:
        self.args = args

    @abstractmethod
    def load_on_cpu(self, *, need_audio: bool = False) -> None:
        """Ensure required VAE weights are loaded on CPU."""

    @abstractmethod
    def move_to(self, device: torch.device | str, *, include_audio: bool = False) -> None:
        """Move loaded decoder modules onto ``device`` (CUDA for decode, CPU for sleep)."""

    @abstractmethod
    def decode_one(
        self,
        task: TrainerRolloutTask,
        final_latents: dict[str, torch.Tensor],
        *,
        device: torch.device,
        decode_audio: bool,
    ) -> DecodedMedia:
        """Decode one sample's final latents on ``device`` and return float32 [0, 1] visual (+ optional audio) on CPU."""

    def decode_batch(
        self,
        items: list[tuple[TrainerRolloutTask, dict[str, torch.Tensor]]],
        *,
        device: torch.device,
        video_dtype: str = "fp32",
        clear_cache: bool = True,
    ) -> list[tuple[DecodedMedia, float]]:
        """Wake VAE onto ``device`` once, decode all items, quantize if requested, and return VAE to CPU.

        When ``clear_cache`` is False, skip ``clear_memory()`` so the caller keeps PyTorch's CUDA
        caching-allocator pool warm across pipelined waves and into training under expandable segments.
        """
        if not items:
            return []
        any_audio = any(task.decode_audio for task, _ in items)
        self.load_on_cpu(need_audio=any_audio)
        outputs: list[tuple[DecodedMedia, float]] = []
        try:
            self.move_to(device, include_audio=any_audio)
            with torch.no_grad():
                for task, final_latents in items:
                    t0 = time.perf_counter()
                    media = self.decode_one(
                        task,
                        final_latents,
                        device=device,
                        decode_audio=bool(task.decode_audio),
                    )
                    visual = media.visual
                    if video_dtype == "uint8":
                        visual = image_or_video_to_uint8(visual, round_normalized=False)
                    media = DecodedMedia(
                        visual=visual.contiguous().cpu(),
                        audio=None if media.audio is None else media.audio.contiguous().cpu(),
                        audio_sample_rate=media.audio_sample_rate,
                    )
                    outputs.append((media, time.perf_counter() - t0))
        finally:
            self.move_to("cpu", include_audio=any_audio)
            if clear_cache and device.type == "cuda":
                clear_memory()
        return outputs


def register_trainer_decoder(family: str):
    """Register a ``TrainerMediaDecoder`` subclass under ``args.diffusion_model_family``."""

    def decorator(cls: type[TrainerMediaDecoder]) -> type[TrainerMediaDecoder]:
        _REGISTRY[family] = cls
        return cls

    return decorator


def registered_trainer_decoders() -> tuple[str, ...]:
    _ensure_builtins_loaded()
    return tuple(sorted(_REGISTRY))


def has_trainer_decoder(family: str) -> bool:
    _ensure_builtins_loaded()
    return family in _REGISTRY


def get_trainer_decoder_cls(family: str) -> type[TrainerMediaDecoder]:
    _ensure_builtins_loaded()
    if family not in _REGISTRY:
        raise ValueError(
            f"No trainer-side VAE decoder is registered for model family {family!r}; "
            f"available decoders: {list(sorted(_REGISTRY))}"
        )
    return _REGISTRY[family]


def create_trainer_decoder(args: Namespace) -> TrainerMediaDecoder:
    cls = get_trainer_decoder_cls(args.diffusion_model_family)
    return cls(args)
