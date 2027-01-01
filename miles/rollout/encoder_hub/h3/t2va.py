"""MiniMax H3 offline t2va SFT encode.

Every encode recipe is imported from the sglang engine rather than ported, so
cached train pairs stay bit-compatible with the engine's rollout conditioning:

- packed layout: ``minimax_h3_packed_sequence``;
- x0 rows: ``minimax_h3_encode_reference_video_rows`` (fp32 VAE, seed-42
  posterior sample, mean/std normalization, [1,2,2] patchify -> [rows, 96]);
- audio x0 rows: the video's own soundtrack over its frames' interval (``common.encode_target_audio``);
- text ids: ``minimax_h3_text_only_ids`` (verbatim prompt, no special tokens).
"""

from __future__ import annotations

from argparse import Namespace

import torch

from miles.rollout.encoder_hub.h3 import common
from miles.rollout.encoder_hub.h3.common import H3_TEXT_HIDDEN_DIM
from miles.utils.types import Sample

H3_SHORT_EDGE = 768


# ---------------------------------------------------------------------------
# Encoder hub interface: the entry points sft_rollout calls
# ---------------------------------------------------------------------------


def validate_args(args: Namespace) -> None:
    common.validate_frame_grid_and_stride(args)
    height, width = int(args.diffusion_height), int(args.diffusion_width)
    if min(height, width) != H3_SHORT_EDGE:
        raise ValueError(f"H3 pins short_edge={H3_SHORT_EDGE}, got {height}x{width}")
    if height % 32 or width % 32:
        # /16 VAE latent grid then /2 patchify: both spatial dims must survive.
        raise ValueError(f"H3 canvas dims must be multiples of 32, got {height}x{width}")


def _assert_no_conditions(sample: Sample) -> None:
    if sample.conditions:
        raise ValueError("H3 t2va SFT takes no reference conditions")


def load_encoder(args: Namespace, device: torch.device) -> dict:
    return common.load_encoders(args, device)


sglang_encoder_pools = common.sglang_encoder_pools
sglang_stage_specs = common.sglang_stage_specs


def sglang_encoder_server_args(args: Namespace) -> dict:
    # every partition ships the same encoders; the engine reads one, and FL2VA is t2va's
    return {"model_path": args.sft_encoder_checkpoint, "model_variant": "fl2va"}


def sglang_encoder_requests(sample: Sample, media_clip: dict, args: Namespace) -> dict[str, dict]:
    """One request per encoder pool; ``media_clip`` is the probed clip, which the target pool decodes itself."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
        MINIMAX_H3_SFT_TARGET_CLIP_EXTRA_KEY,
    )

    _assert_no_conditions(sample)
    common.assert_target_audio_is_the_clips_own(sample, media_clip["frame_times_seconds"])
    target_clip = {
        "path": sample.target["visual"],
        "num_frames": media_clip["num_frames"],
        "width": args.diffusion_width,
        "height": args.diffusion_height,
    }
    audio_request = common.target_audio_request(
        frame_times_seconds=media_clip["frame_times_seconds"],
        duration_seconds=media_clip["num_frames"] / common.H3_FPS,
        audio_sample_rate=media_clip["audio_sample_rate"],
    )
    if audio_request is not None:
        target_clip["audio"] = audio_request
    return {
        "text": {"prompt": sample.prompt},
        "target": {"prompt": sample.prompt, "extra": {MINIMAX_H3_SFT_TARGET_CLIP_EXTRA_KEY: target_clip}},
    }


def encoder_outputs_from_sglang(sample: Sample, media_clip: dict, replies_by_role: dict[str, dict]) -> EncoderOutputs:
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
        MINIMAX_H3_SFT_TARGET_EXTRA_KEY,
        MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY,
    )

    text = replies_by_role["text"][f"extra.{MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY}"]["positive"]
    target = replies_by_role["target"][f"extra.{MINIMAX_H3_SFT_TARGET_EXTRA_KEY}"]
    target_has_soundtrack = media_clip["audio_sample_rate"] is not None
    return {
        "target_visual_rows": target["target_visual_rows"],
        "target_latent_t": target["target_latent_t"],
        "target_latent_h": target["target_latent_h"],
        "target_latent_w": target["target_latent_w"],
        "target_audio_rows": common.target_audio_rows(
            target["target_audio_payload"] if target_has_soundtrack else None,
            duration_seconds=media_clip["num_frames"] / common.H3_FPS,
            path=sample.target["visual"],
        ),
        "target_has_soundtrack": target_has_soundtrack,
        # the engine's states are [text_len, 5120]
        "text_hidden_states": text["hidden_states"][None],
    }


class EncoderOutputs(common.H3TargetOutputs):
    text_hidden_states: torch.Tensor  # [1, text_len, 5120]


@torch.no_grad()
def compute_encoder_outputs(
    encoder: dict, sample: Sample, media_clip: dict, generator: torch.Generator, args: Namespace
) -> EncoderOutputs:
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.presentation import (
        minimax_h3_text_only_ids,
    )

    _assert_no_conditions(sample)

    del generator  # the engine encode recipe pins its own VAE sample seed (42)
    device = encoder["device"]

    target_outputs = common.encode_target(encoder, sample, media_clip)

    text_ids = minimax_h3_text_only_ids(encoder["tokenizer"], sample.prompt).to(device)
    hidden = encoder["text_encoder"](
        input_ids=text_ids[None],
        attention_mask=torch.ones_like(text_ids)[None],
        use_cache=False,
    ).last_hidden_state
    if list(hidden.shape) != [1, int(text_ids.shape[0]), H3_TEXT_HIDDEN_DIM]:
        raise ValueError(f"unexpected text hidden shape {list(hidden.shape)}")
    return {**target_outputs, "text_hidden_states": hidden}


def assemble_train_pair(sample: Sample, encoder_outputs: EncoderOutputs) -> dict:
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence,
    )

    text_hidden_states = encoder_outputs["text_hidden_states"]
    target_audio_rows = encoder_outputs["target_audio_rows"]
    packed = minimax_h3_packed_sequence(
        text_len=text_hidden_states.shape[1],
        latent_t=encoder_outputs["target_latent_t"],
        latent_h=encoder_outputs["target_latent_h"],
        latent_w=encoder_outputs["target_latent_w"],
        audio_t=target_audio_rows.shape[0] // 2,
        include_keyframe_cond=False,
    )
    return common.train_pair(
        sample,
        {"visual": encoder_outputs["target_visual_rows"], "audio": target_audio_rows},
        text_hidden_states,
        packed,
        packed["token_tags"],
        h3_target_has_soundtrack=encoder_outputs["target_has_soundtrack"],
    )
