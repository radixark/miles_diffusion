"""Wan2.2 training pipeline config."""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from miles.utils.types import CondKwargs

from .train_pipeline_config import TrainPipelineConfig, register_train_pipeline_config


@register_train_pipeline_config("wan2_2")
class Wan2_2TrainPipelineConfig(TrainPipelineConfig):
    tasks = ("t2v",)
    # sgl-d Wan2_2_T2V_A14B_SamplingParam
    default_video_fps = 16
    hf_ckpt_name_patterns = ("wan2.2", "wan-2.2")
    cfg_batching = False
    # diffusers derives temb.dtype from cond; keep it fp32 to match rollout's head table.
    input_dtype_policy = {"latents": None, "cond": "fp32", "timestep": None}
    # High-noise expert ("transformer") handles t >= boundary, low-noise expert
    # ("transformer_2") the rest.
    boundary_ratio = 0.875

    def postprocess_model_after_build(self, model: torch.nn.Module) -> None:
        """Patchify with a GEMM so the trainer matches the engine's fp32-accumulating F.linear. Before LoRA, so that
        a LoRA on patch_embedding wraps the patched Conv3d as its base layer."""
        for name, module in model.named_modules():
            if name.endswith("patch_embedding") and isinstance(module, torch.nn.Conv3d):
                module.forward = types.MethodType(_gemm_patchify_forward, module)

    def component_for_timestep(self, timestep: float) -> str:
        if timestep >= self.boundary_ratio * self.num_train_timesteps:
            return "transformer"
        return "transformer_2"

    def select_guidance_scale(
        self,
        timestep: float,
        guidance_scale: float,
        guidance_scale_2: float | None,
    ) -> float:
        if timestep >= self.boundary_ratio * self.num_train_timesteps:
            return guidance_scale
        # Rollout backend (sglang-diffusion) uses batch.guidance_scale_2 for low-noise steps with NO fallback;
        # While high-noise and low-noise can be different;
        # A misalignment of guidance_scale_2 between training and rollout would hurt training significantly, so we require it to be set explicitly.
        assert guidance_scale_2 is not None, (
            "Wan2.2 low-noise steps require --diffusion-guidance-scale-2 "
            "(rollout already denoises them with guidance_scale_2)."
        )
        return guidance_scale_2

    def prepare_cond_kwargs(self, cond: CondKwargs | None, device: torch.device) -> dict:
        if cond is None or not cond.encoder_hidden_states:
            return {}
        enc = torch.cat(cond.encoder_hidden_states).to(device)
        if enc.ndim == 2:
            enc = enc.unsqueeze(0)
        return {"encoder_hidden_states": enc}

    def collate_cond_for_sample_batch(
        self,
        per_sample_cond_kwargs: list[dict],
        device: torch.device,
        pad_to_len: int | None = None,  # accepted for interface parity (PR #10); Wan2.2 concats fixed-length T5 embeds
    ) -> dict:
        encs = [kw["encoder_hidden_states"] for kw in per_sample_cond_kwargs]
        return {"encoder_hidden_states": torch.cat(encs, dim=0).to(device)}

    def cfg_combine(
        self,
        noise_pred_pos: torch.Tensor,
        noise_pred_neg: torch.Tensor,
        guidance_scale: float,
        true_cfg_scale: float | None = None,
    ) -> torch.Tensor:
        scale = true_cfg_scale if true_cfg_scale is not None else guidance_scale
        return noise_pred_neg + scale * (noise_pred_pos - noise_pred_neg)


def _gemm_patchify_forward(self: torch.nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
    """Conv3d-as-GEMM for the kernel==stride patchify case (see hook above)."""
    pt, ph, pw = self.kernel_size
    batch, chan, t, h, w = x.shape
    if tuple(self.stride) != (pt, ph, pw) or t % pt or h % ph or w % pw:
        return F.conv3d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
    t_, h_, w_ = t // pt, h // ph, w // pw
    x = x.reshape(batch, chan, t_, pt, h_, ph, w_, pw)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
    x = x.reshape(batch, t_ * h_ * w_, chan * pt * ph * pw)
    x = F.linear(x, self.weight.reshape(self.weight.shape[0], -1), self.bias)
    return x.reshape(batch, t_, h_, w_, -1).permute(0, 4, 1, 2, 3).contiguous()
