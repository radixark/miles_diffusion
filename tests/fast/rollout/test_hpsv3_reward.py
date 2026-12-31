"""HPSv3 reward plumbing that does not need the 7B model; parity with the official scorer is
tests/fast-gpu/test_hpsv3_alignment.py.

Mental model (image or video sample):

    sample.generated_media.visual (float or uint8 CFHW, F >= 1)
        -> hpsv3_rm                     : pre-sample inline tensors to --hpsv3-num-frames; pass StoredTensor / None
        -> HPSv3RewardActor.score_batch : sample frames -> round -> uint8 -> PIL -> chunk by --hpsv3-batch-size -> mean
        -> HPSv3Scorer                  : smart_resize to ~256 visual tokens -> Qwen2-VL -> rm_head at <|Reward|> -> mu

Covered: the actor rounds when quantising (1), samples/chunks/averages multi-frame videos with prompt alignment (2),
and scores whole stored videos identically to inline pre-sampled frames (3); the official checkpoint keys
split onto Qwen2VLModel and rm_head, dropping only lm_head (4); smart_resize keeps the official
token budget (5); hpsv3_rm hands inline tensors (pre-sampled), StoredTensor (unsliced), and None (for pool
validation) to its pool and records its backlog (6); AsyncHPSv3Pool forwards frame-sampling kwargs (7);
batched_async_rm takes the hpsv3 fast path (8); weighted_mixture_rm accepts hpsv3 (9).
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch

import miles.rollout.rm_hub.hpsv3 as hpsv3_module
from miles.rollout.rm_hub import batched_async_rm
from miles.rollout.rm_hub.hpsv3 import AsyncHPSv3Pool, HPSv3RewardActor, split_official_state_dict
from miles.rollout.rm_hub.weighted_mixture_rm import parse_weights
from miles.utils.output_store import StoredTensor
from miles.utils.processing_utils import sample_frame_indices
from miles.utils.types import GeneratedMedia, Sample

# one pixel row [0, 0.5, 1] per channel; rounding gives 128 in the middle, truncation 127
_ROW = torch.tensor([0.0, 0.5, 1.0]).reshape(1, 1, 1, 3).repeat(3, 1, 1, 1)


def _actor_with(
    scorer,
    *,
    frames_per_forward: int = 8,
    num_frames: int | None = None,
    score_type: str = "mean",
) -> HPSv3RewardActor:
    actor = HPSv3RewardActor.__new__(HPSv3RewardActor)
    actor.scorer = scorer
    actor.frames_per_forward = frames_per_forward
    actor.num_frames = num_frames
    actor.score_type = score_type
    return actor


def test_actor_rounds_when_quantising():
    """The official scorer reads PNGs, which diffusers writes with rounding."""
    actor = _actor_with(lambda prompts, images: [float(np.asarray(image)[0, 1, 0]) for image in images])

    assert actor.score_batch([GeneratedMedia(visual=_ROW)], ["prompt"]) == [128.0]


def test_actor_samples_chunks_and_averages_video_frames():
    """Distinct videos are evenly sampled, paired with their own prompts across chunk boundaries, and averaged."""
    # video_a: 5 frames [0, 64, 128, 191, 255] -> 3 sampled [0, 2, 4] -> [0, 128, 255] (mean 127.6667)
    video_a = torch.stack([torch.full((3, 1, 1), i / 4.0) for i in range(5)], dim=1)
    # video_b: 2 frames [26, 230] -> fewer than num_frames=3 so both frames kept -> mean 128.0
    video_b = torch.stack([torch.full((3, 1, 1), 0.1), torch.full((3, 1, 1), 0.9)], dim=1)
    chunk_sizes = []
    prompt_bias = {"p0": 1000.0, "p1": 2000.0}

    def scorer(prompts, images):
        chunk_sizes.append(len(images))
        return [prompt_bias[p] + float(np.asarray(image)[0, 0, 0]) for p, image in zip(prompts, images, strict=True)]

    actor = _actor_with(scorer, frames_per_forward=2, num_frames=3)
    scores = actor.score_batch([GeneratedMedia(visual=video_a), GeneratedMedia(visual=video_b)], ["p0", "p1"])

    # 3 + 2 = 5 frames split into chunks [2, 2, 1], with chunk 2 spanning video_a's last frame and video_b's first.
    assert chunk_sizes == [2, 2, 1]
    assert scores == pytest.approx([1000.0 + (0.0 + 128.0 + 255.0) / 3.0, 2000.0 + (26.0 + 230.0) / 2.0])


@pytest.mark.parametrize(
    ("total_frames", "num_frames"),
    [(7, 3), (7, 1), (7, None), (2, 3)],
    ids=["3_of_7", "1_of_7", "all_of_7", "3_of_2"],
)
def test_actor_picks_the_same_frames_from_a_whole_stored_video(total_frames, num_frames):
    """A stored video reaches the actor whole; it must score identically to inline pre-sampled frames.
    Unpicked frames sit on the 0-255 scale so quantising before sampling would shift the picked frames."""
    actor = _actor_with(
        lambda prompts, images: [float(np.asarray(image, dtype=np.float64).sum()) for image in images],
        frames_per_forward=8,
        num_frames=num_frames,
    )
    picked_frames = sample_frame_indices(total_frames, num_frames)
    video = torch.rand(3, total_frames, 4, 6)
    for frame in set(range(total_frames)) - set(picked_frames):
        video[:, frame] = 200.0

    whole = actor.score_batch([GeneratedMedia(visual=video)], ["p"])
    picked = actor.score_batch([GeneratedMedia(visual=video[:, picked_frames])], ["p"])

    assert whole == picked


def test_actor_art_paper_style_caps_and_averages_top_30_percent_frames():
    """art-paper-style caps frame scores at 15.0 and averages the top ceil(0.3 * N) frames per clip."""
    # 5 frames with raw scores [2.0, 20.0, 10.0, 16.0, 6.0] -> capped [2, 15, 10, 15, 6] -> top 2 mean = 15.0
    # 5 frames with raw scores [1.0, 8.0, 4.0, 12.0, 6.0] -> top 2 [12.0, 8.0] -> mean = 10.0
    raw_by_prompt = {"p0": [2.0, 20.0, 10.0, 16.0, 6.0], "p1": [1.0, 8.0, 4.0, 12.0, 6.0]}
    offsets = {"p0": 0, "p1": 0}

    def scorer(prompts, images):
        out = []
        for p in prompts:
            out.append(raw_by_prompt[p][offsets[p]])
            offsets[p] += 1
        return out

    video = torch.zeros(3, 5, 1, 1)
    actor = _actor_with(scorer, frames_per_forward=4, num_frames=5, score_type="art-paper-style")
    assert actor.score_batch([GeneratedMedia(visual=video), GeneratedMedia(visual=video)], ["p0", "p1"]) == pytest.approx(
        [15.0, 10.0]
    )


def test_official_keys_split_onto_model_and_head():
    model_state, head_state = split_official_state_dict(
        {
            "model.layers.0.mlp.up_proj.weight": 1,
            "model.embed_tokens.weight": 2,
            "visual.blocks.0.attn.qkv.weight": 3,
            "rm_head.5.bias": 4,
            "lm_head.weight": 5,
        }
    )

    assert model_state == {
        "language_model.layers.0.mlp.up_proj.weight": 1,
        "language_model.embed_tokens.weight": 2,
        "visual.blocks.0.attn.qkv.weight": 3,
    }
    assert head_state == {"5.bias": 4}
    with pytest.raises(KeyError, match="score_head"):
        split_official_state_dict({"score_head.weight": 0})


@pytest.mark.parametrize(
    "height, width, expected",
    [(512, 512, (448, 448)), (1024, 1024, (448, 448)), (768, 1024, (364, 504)), (1344, 768, (588, 336))],
)
def test_smart_resize_keeps_the_official_token_budget(height, width, expected):
    assert hpsv3_module._smart_resize(height, width) == expected


@pytest.mark.asyncio
async def test_hpsv3_rm_hands_the_raw_tensor_to_its_pool(monkeypatch):
    pool = AsyncMock()
    pool.score.return_value = ([7.5], 3)
    monkeypatch.setattr(hpsv3_module, "AsyncHPSv3Pool", lambda args: pool)
    sample = Sample(prompt="prompt", generated_output=_ROW)

    assert await hpsv3_module.hpsv3_rm(Namespace(hpsv3_num_frames=None), [sample]) == [7.5]
    (outputs, prompts), _ = pool.score.await_args
    assert torch.equal(outputs[0].visual, _ROW) and prompts == ["prompt"]
    assert sample.reward_max_queue_depth == {"hpsv3": 3.0}


@pytest.mark.asyncio
async def test_hpsv3_rm_pre_samples_inline_and_passes_stored_and_none_through(monkeypatch):
    pool = AsyncMock()
    pool.score.return_value = ([8.2, 7.1, 0.0], 1)
    monkeypatch.setattr(hpsv3_module, "AsyncHPSv3Pool", lambda args: pool)
    video = torch.stack([torch.full((3, 1, 1), float(i)) for i in range(10)], dim=1)
    stored_video = StoredTensor(object(), "generated_output.0")
    samples = [
        Sample(prompt="inline", generated_output=video),
        Sample(prompt="stored", generated_output=stored_video),
        Sample(prompt="missing", generated_output=None),
    ]

    assert await hpsv3_module.hpsv3_rm(Namespace(hpsv3_num_frames=4), samples) == [8.2, 7.1, 0.0]
    (outputs, prompts), _ = pool.score.await_args
    assert torch.equal(outputs[0].visual, video[:, [0, 3, 6, 9]])
    assert outputs[1].visual is stored_video
    assert outputs[2].visual is None
    assert prompts == ["inline", "stored", "missing"]
    assert samples[0].reward_max_queue_depth == {"hpsv3": 1.0}


def test_async_hpsv3_pool_forwards_frame_sampling_kwargs(monkeypatch):
    captured = {}

    def fake_super_init(self, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(hpsv3_module.AsyncRewardActorPool, "__init__", fake_super_init)
    AsyncHPSv3Pool._instances.pop(AsyncHPSv3Pool, None)
    try:
        args = Namespace(
            hpsv3_checkpoint_path="/tmp/hpsv3.safetensors",
            hpsv3_num_workers=2,
            hpsv3_batch_size=4,
            hpsv3_num_gpus_per_worker=1.0,
            hpsv3_reward_colocate=True,
            hpsv3_num_frames=8,
            hpsv3_score_type="art-paper-style",
        )
        AsyncHPSv3Pool(args)
    finally:
        AsyncHPSv3Pool._instances.pop(AsyncHPSv3Pool, None)

    assert captured["actor_kwargs"] == {
        "checkpoint_path": "/tmp/hpsv3.safetensors",
        "frames_per_forward": 4,
        "num_frames": 8,
        "score_type": "art-paper-style",
    }
    assert captured["batch_size"] == 4


@pytest.mark.asyncio
async def test_batched_async_rm_uses_hpsv3_batch_fast_path(monkeypatch):
    hpsv3_rm = AsyncMock(return_value=[3.0, 1.0])
    monkeypatch.setattr(hpsv3_module, "hpsv3_rm", hpsv3_rm)
    args = Namespace(custom_rm_path=None, rm_type="hpsv3", reward_weights_by_stream_view={"visual": {"hpsv3": 1.0}})
    samples = [Sample(index=3), Sample(index=1)]

    assert await batched_async_rm(args, samples) == [{"hpsv3": 3.0, "visual": 3.0}, {"hpsv3": 1.0, "visual": 1.0}]
    hpsv3_rm.assert_awaited_once_with(args, samples)


def test_weighted_mixture_accepts_hpsv3():
    assert parse_weights("hpsv3=0.5,hps=0.5") == [("hpsv3", 0.5), ("hps", 0.5)]
