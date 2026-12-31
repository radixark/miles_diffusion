"""OpenAI-compatible image API rewards."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from PIL import Image

from miles.utils.api_rm_config import OpenAIImageRewardConfig
from miles.utils.output_store import StoredTensor
from miles.utils.processing_utils import (
    encode_image_as_png_data_url,
    generated_output_to_rgb_hwc_uint8_frames,
    sample_frame_indices,
)
from miles.utils.types import GeneratedMedia, Sample

from .api import ApiRewardActor, AsyncApiRewardPool
from .core import record_reward_queue_depth

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion


_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "image_reward",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"score": {"type": "number"}},
            "required": ["score"],
            "additionalProperties": False,
        },
    },
}


class OpenAIImageRewardActor(ApiRewardActor):
    """Score a prompt with its image, or with sampled frames of its video, using the OpenAI-compatible Chat
    Completions API."""

    required_media = frozenset({"visual"})

    def __init__(self, **kwargs) -> None:
        from openai import OpenAI

        self.config = OpenAIImageRewardConfig(**kwargs)
        self.client = OpenAI(
            api_key=os.environ[self.config.api_key_env],
            base_url=self.config.base_url,
            timeout=self.config.timeout_s,
            max_retries=2,
        )

    def build_request(self, output: GeneratedMedia, prompt: str) -> dict[str, Any]:
        num_frames = self.config.num_frames
        if num_frames is None and output.visual.ndim == 4 and output.visual.shape[1] > 1:
            raise ValueError(
                f"The OpenAI API reward got a video of {output.visual.shape[1]} frames: set num_frames in its config "
                "to score evenly spaced frames"
            )
        # In temporal order, so a rubric can refer to the frames as one clip.
        frames = generated_output_to_rgb_hwc_uint8_frames(output.visual, num_frames, round_normalized=True)
        images = [
            {"type": "image_url", "image_url": {"url": encode_image_as_png_data_url(Image.fromarray(frame))}}
            for frame in frames
        ]
        return {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": self.config.prompt},
                {"role": "user", "content": [{"type": "text", "text": prompt}, *images]},
            ],
            "response_format": _RESPONSE_FORMAT,
        }

    def send_request(self, request: dict[str, Any]) -> ChatCompletion:
        return self.client.chat.completions.create(**request)

    def parse_response(self, response: ChatCompletion) -> float:
        score = json.loads(response.choices[0].message.content)["score"]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("Reward score must be a finite number")
        if not self.config.score_min <= score <= self.config.score_max:
            raise ValueError(f"Reward score must be in [{self.config.score_min}, {self.config.score_max}]")
        return float(score)


class AsyncOpenAIPool(AsyncApiRewardPool):
    """Ray pool for OpenAI-compatible image rewards."""

    name = "openai_api"
    actor_base_cls = OpenAIImageRewardActor


async def openai_api_rm(args, samples: Sequence[Sample], **kwargs) -> list[float]:
    pool = AsyncOpenAIPool(args)
    # pick num_frames here so only the scored frames cross the object store; a stored output is not here to pick
    # from, so its actor picks them
    num_frames = args._openai_api_rm_config.actor_kwargs.get("num_frames")
    outputs = []
    for sample in samples:
        output = sample.generated_media
        if num_frames is not None and not isinstance(output.visual, StoredTensor):
            frame_indices = sample_frame_indices(output.visual.shape[1], num_frames)
            output = replace(output, visual=output.visual[:, frame_indices])
        outputs.append(output)
    scores, max_queue_depth = await pool.score(outputs, [s.prompt for s in samples])
    record_reward_queue_depth(samples, "openai_api", max_queue_depth)
    return scores
