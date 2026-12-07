"""QwenImage training pipeline config."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from miles.utils.types import CondKwargs

from .train_pipeline_config import TrainPipelineConfig, register_train_pipeline_config


def _rebuild_pos_embed_freqs_on_cuda(model) -> None:
    """Rebuild QwenEmbedRope ``pos_freqs`` / ``neg_freqs`` on the model's
    CUDA device so train-side (diffusers) matches rollout-side (sglang-d)
    bit-exactly.

    diffusers' ``QwenEmbedRope.__init__`` builds these caches on CPU
    (``torch.arange(4096)`` with no ``device=``), and its ``forward``
    only ``.to(device)``s them — values stay CPU-computed.  sglang-d
    meta-inits and its forward rebuilds on CUDA.  CPU vs CUDA
    ``torch.pow`` differ by fp32 ULPs, so the two caches byte-differ →
    RoPE output differs → every block's output drifts → frozen-weight
    ``noise_pred`` mean|Δ| ~2e-02.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    for submod in model.modules():
        # Match by attribute shape rather than class name so we also
        # handle ``QwenEmbedLayer3DRope`` and similar variants
        if not (
            hasattr(submod, "pos_freqs")
            and hasattr(submod, "neg_freqs")
            and hasattr(submod, "rope_params")
            and hasattr(submod, "axes_dim")
            and hasattr(submod, "theta")
        ):
            continue
        theta = submod.theta

        def _params(index: torch.Tensor, dim: int, theta: float = theta) -> torch.Tensor:
            inv = 1.0 / torch.pow(
                theta,
                torch.arange(0, dim, 2, device=device).to(torch.float32).div(dim),
            )
            freqs = torch.outer(index, inv)
            return torch.polar(torch.ones_like(freqs), freqs)

        pos_idx = torch.arange(4096, device=device)
        neg_idx = torch.arange(4096, device=device).flip(0) * -1 - 1
        submod.pos_freqs = torch.cat([_params(pos_idx, d) for d in submod.axes_dim], dim=1)
        submod.neg_freqs = torch.cat([_params(neg_idx, d) for d in submod.axes_dim], dim=1)
        # clear @lru_cache function
        cvf = getattr(submod, "_compute_video_freqs", None)
        if cvf is not None and hasattr(cvf, "cache_clear"):
            cvf.cache_clear()


@register_train_pipeline_config("qwen_image")
class QwenImageTrainPipelineConfig(TrainPipelineConfig):
    tasks = ("t2i",)
    hf_ckpt_name_patterns = ("qwen-image",)
    cfg_batching = False
    # prepare_cond_kwargs forwards the rollout's own img_shapes, so the train-side RoPE is
    # rebuilt from each sample's grid; nothing here reads --diffusion-height / --diffusion-width.
    supports_mixed_resolution = True
    # 8x VAE downsample x 2x2 DiT patch packing.
    resolution_granularity = 16

    # 1000 is the model's normalizer, not the scheduler range: sglang-d's DiT divides by the same
    # literal. Reading num_train_timesteps here would diverge from the rollout at any other range.
    def process_timestep_as_input(self, timesteps):
        return timesteps / 1000.0

    def process_sigma_as_timesteps_input(self, sigmas):
        # Identity only while num_train_timesteps equals the 1000 above; else sigma * N / 1000.
        return sigmas

    lora_target_modules = [
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
        "add_q_proj",
        "add_k_proj",
        "add_v_proj",
        "to_add_out",
        "img_mlp.net.0.proj",
        "img_mlp.net.2",
        "txt_mlp.net.0.proj",
        "txt_mlp.net.2",
    ]

    # Last-block text-branch outputs are discarded by parent transformer.forward.
    optimizer_state_allowed_missing = [
        "transformer_blocks.59.attn.to_add_out.",
        "transformer_blocks.59.txt_norm2.",
        "transformer_blocks.59.txt_mlp.",
    ]

    def prepare_cond_kwargs(self, cond: CondKwargs | None, device: torch.device) -> dict:
        if cond is None:
            return {}
        kwargs = {}
        if cond.encoder_hidden_states:
            enc = torch.cat(cond.encoder_hidden_states).to(device)
            # Ensure batch dimension: (seq_len, dim) → (1, seq_len, dim)
            if enc.ndim == 2:
                enc = enc.unsqueeze(0)
            kwargs["encoder_hidden_states"] = enc
        if cond.txt_seq_lens:
            kwargs["txt_seq_lens"] = cond.txt_seq_lens
        if cond.img_shapes:
            kwargs["img_shapes"] = cond.img_shapes
        return kwargs

    def collate_cond_for_sample_batch(
        self,
        per_sample_cond_kwargs: list[dict],
        device: torch.device,
        pad_to_len: int | None = None,
    ) -> dict:
        """Pad+stack per-sample encoder_hidden_states to (M, max_len, D), build
        the corresponding (M, max_len) bool mask from txt_seq_lens, and
        list-concat img_shapes. Mask isn't transmitted from
        rollout — it is fully derivable from txt_seq_lens which is.

        When ``pad_to_len`` is given, pad to ``max(max(seq_lens), pad_to_len)``
        instead of the batch-local max. This lets the flat-train-pair trainer
        reproduce the legacy window-collated padding width (the old code path
        padded once over the whole optimizer window, so all tiles shared one
        seq_len), which is required for bitwise parity at bf16.
        """
        seq_lens: list[int] = []
        encs: list[torch.Tensor] = []
        img_shapes: list = []
        for kw in per_sample_cond_kwargs:
            lens = kw.get("txt_seq_lens") or []
            # sgl main emits batch-level txt_seq_lens; entries are identical for one prompt, take the first.
            assert len(lens) >= 1 and len({int(x) for x in lens}) == 1, (
                f"collate expects per-sample cond_kwargs with identical txt_seq_lens, " f"got {lens}"
            )
            L = int(lens[0])
            seq_lens.append(L)
            enc = kw["encoder_hidden_states"]  # (1, L_i, D) — L_i may equal L or be padded already
            assert (
                enc.shape[0] == 1
            ), f"collate expects per-sample encoder_hidden_states with batch=1, got {tuple(enc.shape)}"
            encs.append(enc)
            shapes = kw.get("img_shapes") or []
            assert len(shapes) == 1, f"collate expects per-sample img_shapes of length 1, got {shapes}"
            img_shapes.append(shapes[0])

        max_len = max(seq_lens)
        if pad_to_len is not None:
            max_len = max(max_len, int(pad_to_len))
        padded = []
        for enc, _L in zip(encs, seq_lens, strict=False):
            cur_len = enc.shape[1]
            if cur_len < max_len:
                # pad seq dim on the right; F.pad with 4-tuple pads the last 2 dims
                # (..., D, L) → pad last dim 0, pad second-last dim by max_len - cur_len.
                enc = F.pad(enc, (0, 0, 0, max_len - cur_len))
            elif cur_len > max_len:
                enc = enc[:, :max_len, :]
            padded.append(enc)
        encoder_hidden_states = torch.cat(padded, dim=0).to(device)  # (M, max_len, D)

        mask = torch.arange(max_len, device=device).unsqueeze(0) < torch.tensor(seq_lens, device=device).unsqueeze(
            1
        )  # (M, max_len) bool

        return {
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_hidden_states_mask": mask,
            "img_shapes": img_shapes,
        }

    def maybe_legacy_window_pad_len(self, conds: list) -> int | None:
        # LEGACY 2D parity: reproduce the legacy whole-window cond pad width. TODO: remove with legacy 2D path.
        lens = [int(c.txt_seq_lens[0]) for c in conds if c is not None and c.txt_seq_lens]
        return max(lens) if lens else None

    def cfg_combine(
        self,
        noise_pred_pos: torch.Tensor,
        noise_pred_neg: torch.Tensor,
        guidance_scale: float,
        true_cfg_scale: float | None = None,
    ) -> torch.Tensor:
        """CFG matching sglang-d's Qwen-Image rollout.

        Mirrors ``QwenImagePipelineConfig.postprocess_cfg_noise`` in sglang-d:
          - pick ``true_cfg_scale`` if set, else ``guidance_scale``
          - combine with ``uncond + scale * (cond - uncond)``
          - **rescale to cond_norm only when ``true_cfg_scale > 1.0``**
        """
        scale = true_cfg_scale if true_cfg_scale is not None else guidance_scale
        combined = noise_pred_neg + scale * (noise_pred_pos - noise_pred_neg)
        if true_cfg_scale is not None and true_cfg_scale > 1.0:
            pos_norm = torch.norm(noise_pred_pos, dim=-1, keepdim=True)
            combined_norm = torch.norm(combined, dim=-1, keepdim=True).clamp_min(1e-12)
            combined = combined * (pos_norm / combined_norm)
        return combined

    def postprocess_model_after_materialize(self, model: torch.nn.Module) -> None:
        """Postprocess the model after FSDP wrap + weight materialization."""
        _rebuild_pos_embed_freqs_on_cuda(model)
