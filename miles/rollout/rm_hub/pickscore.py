from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import ray
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as vision_functional

from miles.utils.misc import SingletonMeta
from miles.utils.output_store import StoredTensor
from miles.utils.processing_utils import generated_output_to_rgb_hwc_uint8_frames, sample_frame_indices
from miles.utils.types import GeneratedMedia, Sample

from .core import AsyncRewardActorPool, record_reward_queue_depth


def _feature_tensor(features):
    # transformers <5.0 returns a plain tensor; >=5.0 returns BaseModelOutputWithPooling.
    if isinstance(features, torch.Tensor):
        return features
    if hasattr(features, "pooler_output") and isinstance(features.pooler_output, torch.Tensor):
        return features.pooler_output
    raise TypeError(f"Cannot extract embedding tensor from {type(features)!r}")


class PickScoreScorer(torch.nn.Module):
    """CLIP PickScore for (prompt, image) pairs; raw logits scaled to ~0-1."""

    def __init__(
        self,
        *,
        device: str = "cuda",
        processor_path: str,
        model_path: str,
    ) -> None:
        super().__init__()
        from transformers import CLIPModel, CLIPProcessor

        self.device = torch.device(device)
        self.processor = CLIPProcessor.from_pretrained(processor_path)
        self.model = CLIPModel.from_pretrained(model_path).eval().to(device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def forward(self, prompts: Sequence[str], images: Sequence[Image.Image]) -> list[float]:
        image_inputs = self.processor(images=list(images), return_tensors="pt", padding=True)
        image_inputs = {k: v.to(device=self.device) for k, v in image_inputs.items()}
        if "pixel_values" in image_inputs:
            image_inputs["pixel_values"] = image_inputs["pixel_values"].float()
        return [float(score) for score in self._score(prompts, image_inputs).detach().cpu()]

    def _score(self, prompts: Sequence[str], image_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        text_inputs = self.processor(
            text=list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}

        image_embs = _feature_tensor(self.model.get_image_features(**image_inputs))
        image_embs = image_embs / image_embs.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)

        text_embs = _feature_tensor(self.model.get_text_features(**text_inputs))
        text_embs = text_embs / text_embs.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)

        scores = self.model.logit_scale.exp() * (text_embs * image_embs).sum(dim=-1)
        # Flow-Factory convention: scale raw PickScore logits (~0-26) to ~0-1.
        return scores.float() / 26.0


class DifferentiablePickScore(PickScoreScorer):
    """The same score for ``[B, 3, H, W]`` images in [0, 1], as a ``[B]`` tensor with a gradient into the images.

    The CLIP processor's image steps run on the float images: resize the shortest edge, centre crop, normalize.
    """

    def forward(self, prompts: Sequence[str], images: torch.Tensor) -> torch.Tensor:
        config = self.processor.image_processor
        pixel_values = vision_functional.resize(
            images, [config.size["shortest_edge"]], interpolation=InterpolationMode.BICUBIC, antialias=True
        )
        # torchvision's center_crop rounds an odd margin's half up, one pixel off the processor.
        height, width = config.crop_size["height"], config.crop_size["width"]
        top, left = (pixel_values.shape[-2] - height) // 2, (pixel_values.shape[-1] - width) // 2
        pixel_values = vision_functional.crop(pixel_values, top, left, height, width)
        pixel_values = vision_functional.normalize(pixel_values, mean=config.image_mean, std=config.image_std)
        return self._score(prompts, {"pixel_values": pixel_values})


class PickScoreRewardActor:
    required_media = frozenset({"visual"})

    def __init__(
        self,
        *,
        processor_path: str,
        model_path: str,
        frames_per_forward: int,
        num_frames: int | None,
    ) -> None:
        self.frames_per_forward = frames_per_forward
        self.num_frames = num_frames
        gpu_ids = ray.get_gpu_ids()
        use_cuda = bool(gpu_ids) and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(0)
        device = "cuda" if use_cuda else "cpu"
        self.scorer = PickScoreScorer(
            device=device,
            processor_path=processor_path,
            model_path=model_path,
        )

    def score_batch(self, outputs: list[GeneratedMedia], prompts: list[str]) -> list[float]:
        # a video is scored on --pickscore-num-frames of its frames, averaged; already picked frames pass unchanged
        images, frame_counts = [], []
        for output in outputs:
            frames = generated_output_to_rgb_hwc_uint8_frames(output.visual, self.num_frames)
            images.extend(Image.fromarray(frame) for frame in frames)
            frame_counts.append(len(frames))
        flat_prompts = [p for p, n in zip(prompts, frame_counts, strict=True) for _ in range(n)]
        # forwards see --pickscore-batch-size frames, the chunking the e2e standards were recorded with
        flat_scores = []
        for start in range(0, len(images), self.frames_per_forward):
            end = start + self.frames_per_forward
            flat_scores.extend(self.scorer(flat_prompts[start:end], images[start:end]))
        scores, offset = [], 0
        for count in frame_counts:
            scores.append(float(sum(flat_scores[offset : offset + count]) / count))
            offset += count
        return scores


class AsyncPickScorePool(AsyncRewardActorPool, metaclass=SingletonMeta):
    """Ray actor pool for GPU PickScore reward inference."""

    def __init__(self, args, placement_group=None, slots=None) -> None:
        super().__init__(
            args=args,
            actor_cls=PickScoreRewardActor,
            actor_kwargs={
                "processor_path": args.pickscore_processor_path,
                "model_path": args.pickscore_model_path,
                "frames_per_forward": args.pickscore_batch_size,
                "num_frames": args.pickscore_num_frames,
            },
            num_workers=args.pickscore_num_workers,
            batch_size=args.pickscore_batch_size,
            num_gpus_per_worker=args.pickscore_num_gpus_per_worker,
            colocate=args.pickscore_reward_colocate,
            name="pickscore",
            placement_group=placement_group,
            slots=slots,
        )


async def pickscore_rm(args, samples: Sequence[Sample]) -> list[float]:
    pool = AsyncPickScorePool(args)
    # pick --pickscore-num-frames here so only the scored frames cross the object store; a stored output is not
    # here to pick from, so its actor picks them
    outputs = []
    for sample in samples:
        output = sample.generated_media
        if not isinstance(output.visual, StoredTensor):
            frame_indices = sample_frame_indices(output.visual.shape[1], args.pickscore_num_frames)
            output = replace(output, visual=output.visual[:, frame_indices])
        outputs.append(output)
    scores, max_queue_depth = await pool.score(outputs, [s.prompt for s in samples])
    record_reward_queue_depth(samples, "pickscore", max_queue_depth)
    return scores
