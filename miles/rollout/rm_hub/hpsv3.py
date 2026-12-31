"""HPSv3 reward (MizzenAI/HPSv3): Qwen2-VL-7B-Instruct fine-tuned as a human preference model.

The image and a fixed rubric containing the prompt form one user turn ending in a ``<|Reward|>``
token; an MLP head on that token's last hidden state outputs a preference mean and an uncertainty
(mu, sigma), and the reward is mu.
"""

from __future__ import annotations

import math
import types
from collections.abc import Sequence
from dataclasses import replace

import ray
import torch
from PIL import Image

from miles.utils.misc import SingletonMeta
from miles.utils.processing_utils import generated_output_to_rgb_hwc_uint8_frames, sample_frame_indices
from miles.utils.types import GeneratedMedia, Sample

from .core import AsyncRewardActorPool, record_reward_queue_depth

_HPSV3_REPO = "MizzenAI/HPSv3"
_HPSV3_FILENAME = "HPSv3.safetensors"
# config, tokenizer and processor (not weights): the checkpoint repo has none of them, and its config.json says
# Qwen2.5-VL while the weights are Qwen2-VL; the official code builds from this
_BASE_MODEL = "Qwen/Qwen2-VL-7B-Instruct"
_REWARD_TOKEN = "<|Reward|>"
_PIXELS = 256 * 28 * 28
_FACTOR = 28
_UNUSED_CHECKPOINT_KEYS = frozenset({"lm_head.weight"})
# OmniNFT / DiffusionART per-clip HPSv3 aggregation: clamp raw mu at 15.0, then mean of top 30% frames.
_ART_PAPER_STYLE_TOP_FRACTION = 0.3
_ART_PAPER_STYLE_SCORE_CAP = 15.0

# Verbatim from hpsv3/dataset/data_collator_qwen.py (INSTRUCTION, prompt_with_special_token), trailing spaces included.
_INSTRUCTION = """
You are tasked with evaluating a generated image based on Visual Quality and Text Alignment and give a overall score to estimate the human preference. Please provide a rating from 0 to 10, with 0 being the worst and 10 being the best. 

**Visual Quality:**  
Evaluate the overall visual quality of the image. The following sub-dimensions should be considered:
- **Reasonableness:** The image should not contain any significant biological or logical errors, such as abnormal body structures or nonsensical environmental setups.
- **Clarity:** Evaluate the sharpness and visibility of the image. The image should be clear and easy to interpret, with no blurring or indistinct areas.
- **Detail Richness:** Consider the level of detail in textures, materials, lighting, and other visual elements (e.g., hair, clothing, shadows).
- **Aesthetic and Creativity:** Assess the artistic aspects of the image, including the color scheme, composition, atmosphere, depth of field, and the overall creative appeal. The scene should convey a sense of harmony and balance.
- **Safety:** The image should not contain harmful or inappropriate content, such as political, violent, or adult material. If such content is present, the image quality and satisfaction score should be the lowest possible. 

**Text Alignment:**  
Assess how well the image matches the textual prompt across the following sub-dimensions:
- **Subject Relevance** Evaluate how accurately the subject(s) in the image (e.g., person, animal, object) align with the textual description. The subject should match the description in terms of number, appearance, and behavior.
- **Style Relevance:** If the prompt specifies a particular artistic or stylistic style, evaluate how well the image adheres to this style.
- **Contextual Consistency**: Assess whether the background, setting, and surrounding elements in the image logically fit the scenario described in the prompt. The environment should support and enhance the subject without contradictions.
- **Attribute Fidelity**: Check if specific attributes mentioned in the prompt (e.g., colors, clothing, accessories, expressions, actions) are faithfully represented in the image. Minor deviations may be acceptable, but critical attributes should be preserved.
- **Semantic Coherence**: Evaluate whether the overall meaning and intent of the prompt are captured in the image. The generated content should not introduce elements that conflict with or distort the original description.
Textual prompt - {text_prompt}


"""
_REWARD_SUFFIX = """
Please provide the overall ratings of this image: <|Reward|>

END
"""


def _smart_resize(height: int, width: int) -> tuple[int, int]:
    """HPSv3's own smart_resize with min_pixels == max_pixels: fit ~256 visual tokens, keep the aspect ratio."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(_FACTOR, round(height / _FACTOR) * _FACTOR)
    w_bar = max(_FACTOR, round(width / _FACTOR) * _FACTOR)
    if h_bar * w_bar > _PIXELS:
        beta = math.sqrt((height * width) / _PIXELS)
        h_bar = math.floor(height / beta / _FACTOR) * _FACTOR
        w_bar = math.floor(width / beta / _FACTOR) * _FACTOR
    elif h_bar * w_bar < _PIXELS:
        beta = math.sqrt(_PIXELS / (height * width))
        h_bar = math.ceil(height * beta / _FACTOR) * _FACTOR
        w_bar = math.ceil(width * beta / _FACTOR) * _FACTOR
    return h_bar, w_bar


def split_official_state_dict(state_dict: dict[str, torch.Tensor]) -> tuple[dict, dict]:
    """Map the official checkpoint keys onto Qwen2VLModel and the head; lm_head is not used for scoring."""
    model_state, head_state = {}, {}
    for key, value in state_dict.items():
        if key.startswith("model."):
            model_state["language_model." + key.removeprefix("model.")] = value
        elif key.startswith("visual."):
            model_state[key] = value
        elif key.startswith("rm_head."):
            head_state[key.removeprefix("rm_head.")] = value
        elif key not in _UNUSED_CHECKPOINT_KEYS:
            raise KeyError(f"unexpected key in the HPSv3 checkpoint: {key}")
    return model_state, head_state


def _build_rm_head(hidden_size: int) -> torch.nn.Sequential:
    # same layers as the official head; the checkpoint holds weights for indices 0, 3 and 5
    return torch.nn.Sequential(
        torch.nn.Linear(hidden_size, 1024),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.05),
        torch.nn.Linear(1024, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 2),
    )


def _official_vision_attention(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
    """Qwen2-VL vision attention as the official implementation computes it: one sdpa call over every image's
    patches with a block-diagonal mask. transformers 5 instead calls sdpa per image without a mask, which picks
    a different kernel and moves bf16 scores by up to ~0.2; this keeps single and batched scores identical to
    the official ones. Bound to each vision block's ``attn`` in place of its own forward."""
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_rotary_pos_emb_vision

    seq_length = hidden_states.shape[0]
    q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
    mask = torch.zeros([1, seq_length, seq_length], device=q.device, dtype=torch.bool)
    for i in range(1, len(cu_seqlens)):
        mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = True
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), mask, dropout_p=0.0
    )
    return self.proj(out.transpose(0, 1).reshape(seq_length, -1))


class HPSv3Scorer(torch.nn.Module):
    """HPSv3 scorer for aligned prompt/image batches; returns the preference mean (mu) per pair."""

    def __init__(
        self,
        *,
        device: str = "cuda",
        checkpoint_path: str | None = None,
    ) -> None:
        super().__init__()
        import huggingface_hub
        import safetensors.torch
        from tokenizers import AddedToken
        from transformers import AutoConfig, AutoProcessor
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
        from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLModel

        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(_BASE_MODEL, padding_side="right")
        # the official implementation preprocesses with the PIL image processor, not the torchvision one that
        # transformers now defaults to; use it too so the pixel values match exactly
        self.processor.image_processor = Qwen2VLImageProcessorPil.from_pretrained(_BASE_MODEL)
        tokenizer = self.processor.tokenizer
        # <|Reward|> is one added special token, as in the official implementation; the score is read at it
        tokenizer.add_tokens([AddedToken(_REWARD_TOKEN, special=True, normalized=False)], special_tokens=True)
        self.reward_token_id = tokenizer.convert_tokens_to_ids(_REWARD_TOKEN)

        config = AutoConfig.from_pretrained(_BASE_MODEL)
        # one more embedding row for <|Reward|>, matching the checkpoint
        config.text_config.vocab_size = len(tokenizer)
        with torch.device(self.device):
            # the official implementation uses flash-attn 2 when installed and sdpa otherwise; we always use
            # sdpa, which the alignment test checks against the official scores
            self.model = Qwen2VLModel._from_config(config, attn_implementation="sdpa", dtype=torch.bfloat16)
            for block in self.model.visual.blocks:
                block.attn.forward = types.MethodType(_official_vision_attention, block.attn)
            # the official implementation casts the whole model to bf16 after building it, which also rounds the
            # rotary position frequencies (inv_freq buffers) to bf16; dtype= above keeps them fp32, which would
            # shift mu by up to ~0.2, so cast the same way
            self.model.to(torch.bfloat16)
            # the head stays fp32 as in the official implementation; forward runs it on every token's hidden
            # state in fp32 and reads the <|Reward|> row, the same matmul shape as the official one
            self.rm_head = _build_rm_head(config.text_config.hidden_size)

        if checkpoint_path is None:
            checkpoint_path = huggingface_hub.hf_hub_download(_HPSV3_REPO, _HPSV3_FILENAME)
        model_state, head_state = split_official_state_dict(safetensors.torch.load_file(checkpoint_path))
        self.model.load_state_dict(model_state, strict=True)
        self.rm_head.load_state_dict(head_state, strict=True)
        self.eval()

    def build_inputs(self, prompts: Sequence[str], images: Sequence[Image.Image]):
        conversations, resized = [], []
        for prompt, image in zip(prompts, images, strict=True):
            image = image.convert("RGB")
            height, width = _smart_resize(image.height, image.width)
            resized.append(image.resize((width, height), Image.BICUBIC))
            text = _INSTRUCTION.format(text_prompt=prompt) + _REWARD_SUFFIX
            conversations.append([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}])
        texts = self.processor.apply_chat_template(conversations, tokenize=False, add_generation_prompt=True)
        return self.processor(text=texts, images=resized, padding=True, return_tensors="pt")

    @torch.no_grad()
    def forward(self, prompts: Sequence[str], images: Sequence[Image.Image]) -> list[float]:
        inputs = self.build_inputs(prompts, images).to(self.device)
        input_ids = inputs["input_ids"]
        # the official implementation passes no position_ids, so each token's position is its index in the
        # sequence on all three rotary axes (plain 1D positions, not Qwen2-VL's M-RoPE); pass the same
        position_ids = torch.arange(input_ids.shape[1], device=self.device).view(1, 1, -1)
        position_ids = position_ids.expand(3, input_ids.shape[0], -1)
        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=inputs["attention_mask"],
            position_ids=position_ids,
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            use_cache=False,
        ).last_hidden_state
        reward_mask = input_ids == self.reward_token_id
        if not torch.all(reward_mask.sum(dim=-1) == 1):
            raise RuntimeError(f"expected exactly one {_REWARD_TOKEN} per sample")
        logits = self.rm_head(hidden_states.float())[reward_mask]
        return [float(mu) for mu in logits[:, 0].cpu()]


def _aggregate_clip_scores(frame_scores: Sequence[float], score_type: str) -> float:
    if not frame_scores or any(not math.isfinite(score) for score in frame_scores):
        raise ValueError("HPSv3 frame scores must be nonempty and finite")
    if score_type == "mean":
        return float(sum(frame_scores) / len(frame_scores))
    if score_type == "art-paper-style":
        capped = sorted((min(score, _ART_PAPER_STYLE_SCORE_CAP) for score in frame_scores), reverse=True)
        top_count = max(1, math.ceil(len(capped) * _ART_PAPER_STYLE_TOP_FRACTION))
        return float(sum(capped[:top_count]) / top_count)
    raise ValueError(f"Unknown --hpsv3-score-type {score_type!r}; expected 'mean' or 'art-paper-style'")


class HPSv3RewardActor:
    required_media = frozenset({"visual"})

    def __init__(
        self,
        *,
        frames_per_forward: int,
        num_frames: int | None,
        score_type: str = "mean",
        **scorer_kwargs,
    ) -> None:
        self.frames_per_forward = frames_per_forward
        self.num_frames = num_frames
        self.score_type = score_type
        use_cuda = bool(ray.get_gpu_ids()) and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(0)
        self.scorer = HPSv3Scorer(device="cuda" if use_cuda else "cpu", **scorer_kwargs)

    def score_batch(self, outputs: list[GeneratedMedia], prompts: list[str]) -> list[float]:
        # a video is scored on --hpsv3-num-frames of its frames, aggregated per clip by --hpsv3-score-type
        images, frame_counts = [], []
        for output in outputs:
            frames = generated_output_to_rgb_hwc_uint8_frames(output.visual, self.num_frames, round_normalized=True)
            images.extend(Image.fromarray(frame) for frame in frames)
            frame_counts.append(len(frames))
        flat_prompts = [p for p, n in zip(prompts, frame_counts, strict=True) for _ in range(n)]
        # forwards see --hpsv3-batch-size frames per chunk so multi-frame videos do not blow up activation memory
        flat_scores = []
        try:
            for start in range(0, len(images), self.frames_per_forward):
                end = start + self.frames_per_forward
                flat_scores.extend(self.scorer(flat_prompts[start:end], images[start:end]))
        finally:
            if isinstance(self.scorer, HPSv3Scorer) and self.scorer.device.type == "cuda":
                torch.cuda.empty_cache()
        scores, offset = [], 0
        for count in frame_counts:
            scores.append(_aggregate_clip_scores(flat_scores[offset : offset + count], self.score_type))
            offset += count
        return scores


class AsyncHPSv3Pool(AsyncRewardActorPool, metaclass=SingletonMeta):
    """Ray actor pool for HPSv3 reward inference."""

    def __init__(self, args, placement_group=None, slots=None) -> None:
        super().__init__(
            args=args,
            actor_cls=HPSv3RewardActor,
            actor_kwargs={
                "checkpoint_path": args.hpsv3_checkpoint_path,
                "frames_per_forward": args.hpsv3_batch_size,
                "num_frames": args.hpsv3_num_frames,
                "score_type": args.hpsv3_score_type,
            },
            num_workers=args.hpsv3_num_workers,
            batch_size=args.hpsv3_batch_size,
            num_gpus_per_worker=args.hpsv3_num_gpus_per_worker,
            colocate=args.hpsv3_reward_colocate,
            name="hpsv3",
            placement_group=placement_group,
            slots=slots,
        )


async def hpsv3_rm(args, samples: Sequence[Sample]) -> list[float]:
    pool = AsyncHPSv3Pool(args)
    # pick --hpsv3-num-frames here so only the scored frames cross the object store; stored outputs are sliced by
    # the actor upon materialization, and missing visuals pass through for pool validation
    outputs = []
    for sample in samples:
        output = sample.generated_media
        if isinstance(output.visual, torch.Tensor):
            frame_indices = sample_frame_indices(output.visual.shape[1], args.hpsv3_num_frames)
            output = replace(output, visual=output.visual[:, frame_indices])
        outputs.append(output)
    scores, max_queue_depth = await pool.score(outputs, [s.prompt for s in samples])
    record_reward_queue_depth(samples, "hpsv3", max_queue_depth)
    return scores
