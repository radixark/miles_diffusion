import logging
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image

from miles.utils.misc import SingletonMeta
from miles.utils.processing_utils import generated_output_to_rgb_hwc_uint8_frames
from miles.utils.types import GeneratedMedia, Sample

from .core import AsyncRewardActorPool, record_reward_queue_depth

logger = logging.getLogger(__name__)


def _init_paddleocr():
    # actor-only dependency: the manager imports this module just to dispatch
    from paddleocr import PaddleOCR

    # The images install the CPU build of paddle (requirements.txt).
    return PaddleOCR(
        use_angle_cls=False,
        lang="en",
        use_gpu=False,
        show_log=False,
    )


class OcrScorer:
    def __init__(self):
        """OCR reward calculator"""
        self.ocr = _init_paddleocr()

    @torch.no_grad()
    def __call__(self, images: list[Image.Image] | list[np.ndarray], prompts: list[str]) -> list[float]:
        """
        Calculate OCR reward
        :param images: List of input images (PIL or numpy format)
        :param prompts: Corresponding target text list
        :return: Reward tensor (CPU)
        """
        from Levenshtein import distance

        assert len(images) == len(
            prompts
        ), f"Images({len(images)}) and prompts({len(prompts)}) must have the same length"

        rewards = []
        for img, raw_prompt in zip(images, prompts, strict=False):
            parts = raw_prompt.split('"')
            target = parts[1].replace(" ", "").lower() if len(parts) >= 3 else ""
            if not target:
                logger.warning(f"Invalid OCR prompt: {raw_prompt!r}")
                rewards.append(0.0)
                continue

            if isinstance(img, Image.Image):
                img = np.array(img)

            try:
                result = self.ocr.ocr(img, cls=False)
                recognized_text = (
                    "".join([res[1][0] if res[1][1] > 0 else "" for res in result[0]]) if result and result[0] else ""
                )

                recognized_text = recognized_text.replace(" ", "").lower()
                if target in recognized_text:
                    dist = 0
                else:
                    dist = distance(recognized_text, target)
                if dist > len(target):
                    dist = len(target)

            except Exception as e:
                logger.warning(f"OCR processing failed: {e}")
                dist = len(target)
            reward = 1 - dist / len(target)
            rewards.append(reward)

        return rewards


class OcrRewardActor:
    required_media = frozenset({"visual"})

    def __init__(self):
        self.scorer = OcrScorer()

    def score_batch(self, outputs: list[GeneratedMedia], prompts: list[str]) -> list[float]:
        assert len(outputs) == 1, f"OCR scores one image per call, got {len(outputs)}"
        # flow_grpo feeds PaddleOCR rounded RGB (not BGR) uint8; matching it keeps the reward bit-identical
        (image,) = generated_output_to_rgb_hwc_uint8_frames(outputs[0].visual, None, round_normalized=True)
        return self.scorer([image], prompts)


class AsyncOcrPool(AsyncRewardActorPool, metaclass=SingletonMeta):
    """Ray actor pool for CPU PaddleOCR reward inference."""

    def __init__(self, args) -> None:
        super().__init__(
            args=args,
            actor_cls=OcrRewardActor,
            actor_kwargs={},
            num_workers=args.ocr_num_workers,
            batch_size=1,
            num_gpus_per_worker=0,
            colocate=False,
            name="ocr",
        )


async def ocr_rm(args, samples: Sequence[Sample]) -> list[float]:
    pool = AsyncOcrPool(args)
    scores, max_queue_depth = await pool.score([s.generated_media for s in samples], [s.prompt for s in samples])
    record_reward_queue_depth(samples, "ocr", max_queue_depth)
    return scores
