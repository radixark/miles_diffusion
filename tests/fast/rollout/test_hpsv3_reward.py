"""HPSv3 reward plumbing that does not need the 7B model; parity with the official scorer is
tests/fast-gpu/test_hpsv3_alignment.py.

Mental model (image or video sample):

    sample.generated_media.visual (float or uint8 CFHW, F >= 1)
        -> hpsv3_rm                     : pre-sample inline tensors to --hpsv3-num-frames; pass StoredTensor / None
        -> HPSv3RewardActor.score_batch : sample frames -> round -> uint8 -> PIL -> chunk by --hpsv3-batch-size -> aggregate
        -> HPSv3Scorer                  : smart_resize to ~256 visual tokens -> Qwen2-VL -> rm_head at <|Reward|> -> mu

Covered: the actor rounds when quantising (1), samples/chunks/averages multi-frame videos with prompt alignment (2),
scores whole stored videos identically to inline pre-sampled frames (3), aggregates art-paper-style per clip and
rejects non-finite scores or invalid score types before loading weights (4); the official checkpoint keys
split onto Qwen2VLModel and rm_head, dropping only lm_head (5); smart_resize keeps the official
token budget (6); hpsv3_rm hands inline tensors (pre-sampled), StoredTensor (unsliced), and None (for pool
validation) to its pool and records its backlog (7); AsyncHPSv3Pool forwards frame-sampling and score-type kwargs (8);
batched_async_rm takes the hpsv3 fast path (9); weighted_mixture_rm accepts hpsv3 (10); CLI parses --hpsv3-score-type (11).
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import shlex
import sys
from argparse import Namespace
from unittest.mock import AsyncMock, Mock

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
    """art-paper-style caps each frame at 15.0 before averaging the top ceil(0.3 * N) frames per clip."""
    # p0 (N=5, top ceil(1.5)=2): capped [15, 11, 10, 6, 2] -> mean(15, 11) = 13.0 (post-mean cap would give 15.0)
    # p1 (N=4, top ceil(1.2)=2): capped [12, 8, 4, 1] -> mean(12, 8) = 10.0 (round(1.2)=1 would give 12.0)
    # p2 (N=1, single image): capped [15] -> 15.0
    raw_by_prompt = {
        "p0": [2.0, 20.0, 10.0, 11.0, 6.0],
        "p1": [1.0, 12.0, 4.0, 8.0],
        "p2": [20.0],
    }
    offsets = {"p0": 0, "p1": 0, "p2": 0}

    def scorer(prompts, images):
        out = []
        for p in prompts:
            out.append(raw_by_prompt[p][offsets[p]])
            offsets[p] += 1
        return out

    actor = _actor_with(scorer, frames_per_forward=4, num_frames=5, score_type="art-paper-style")
    assert actor.score_batch(
        [
            GeneratedMedia(visual=torch.zeros(3, 5, 1, 1)),
            GeneratedMedia(visual=torch.zeros(3, 4, 1, 1)),
            GeneratedMedia(visual=torch.zeros(3, 1, 1, 1)),
        ],
        ["p0", "p1", "p2"],
    ) == pytest.approx([13.0, 10.0, 15.0])

    for bad_score in (float("nan"), float("inf")):
        bad_actor = _actor_with(
            lambda prompts, images, s=bad_score: [s] * len(images), num_frames=2, score_type="art-paper-style"
        )
        with pytest.raises(ValueError, match="nonempty and finite"):
            bad_actor.score_batch([GeneratedMedia(visual=torch.zeros(3, 2, 1, 1))], ["p0"])


def test_hpsv3_actor_rejects_unknown_score_type_before_loading():
    """Invalid score types must fail immediately rather than after loading the 7B HPSv3 model."""
    with pytest.raises(ValueError, match="Unknown --hpsv3-score-type"):
        HPSv3RewardActor(frames_per_forward=4, num_frames=None, score_type="unknown")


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

    assert await hpsv3_module.hpsv3_rm(Namespace(hpsv3_num_frames=None, hpsv3_prompt_metadata_key=None), [sample]) == [
        7.5
    ]
    (outputs, prompts), _ = pool.score.await_args
    assert torch.equal(outputs[0].visual, _ROW) and prompts == ["prompt"]
    assert sample.reward_max_queue_depth == {"hpsv3": 3.0}


@pytest.mark.asyncio
async def test_hpsv3_rm_reads_prompt_from_metadata_key_and_fails_before_pool_init(monkeypatch):
    pool = AsyncMock()
    pool.score.return_value = ([9.1], 1)
    monkeypatch.setattr(hpsv3_module, "AsyncHPSv3Pool", lambda args: pool)
    sample = Sample(
        prompt="a cow moos loudly in a meadow",
        metadata={"video_prompt": "a brown cow in a green meadow"},
        generated_output=_ROW,
    )

    assert await hpsv3_module.hpsv3_rm(
        Namespace(hpsv3_num_frames=None, hpsv3_prompt_metadata_key="video_prompt"), [sample]
    ) == [9.1]
    (_, prompts), _ = pool.score.await_args
    assert prompts == ["a brown cow in a green meadow"]

    pool_ctor = Mock(side_effect=AssertionError("AsyncHPSv3Pool must not be constructed on invalid metadata"))
    monkeypatch.setattr(hpsv3_module, "AsyncHPSv3Pool", pool_ctor)
    with pytest.raises(ValueError, match="--hpsv3-prompt-metadata-key"):
        await hpsv3_module.hpsv3_rm(
            Namespace(hpsv3_num_frames=None, hpsv3_prompt_metadata_key="video_prompt"),
            [Sample(prompt="prompt", metadata={}, generated_output=_ROW)],
        )
    pool_ctor.assert_not_called()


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

    assert await hpsv3_module.hpsv3_rm(Namespace(hpsv3_num_frames=4, hpsv3_prompt_metadata_key=None), samples) == [
        8.2,
        7.1,
        0.0,
    ]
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


def test_hpsv3_score_type_parses_from_cli(monkeypatch):
    from miles.backends.fsdp_utils.arguments import load_fsdp_args
    from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args, set_default_diffusion_args

    base_argv = (
        "test --hf-checkpoint Lightricks/LTX-2.3 --diffusion-task t2v --prompt-data prompts.jsonl "
        "--rollout-batch-size 2 --n-samples-per-prompt 2 --global-batch-size 4 --num-rollout 1 "
        "--actor-num-gpus-per-node 2 --rollout-num-gpus 2 --rollout-num-gpus-per-engine 1 "
        "--micro-batch-size 1 --rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        "--diffusion-sde-type cps --diffusion-guidance-scale 1.0 "
        "--diffusion-model-family ltx_av --fsdp-supervised-streams visual,audio --rm-type hpsv3"
    )
    for extra, expected_type, expected_key in [
        ("", "mean", None),
        (
            "--hpsv3-score-type art-paper-style --hpsv3-prompt-metadata-key video_prompt",
            "art-paper-style",
            "video_prompt",
        ),
    ]:
        monkeypatch.setattr(sys, "argv", shlex.split(f"{base_argv} {extra}"))
        args = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
        set_default_diffusion_args(args)
        miles_validate_args(args)
        assert (args.hpsv3_score_type, args.hpsv3_prompt_metadata_key) == (expected_type, expected_key)

    monkeypatch.setattr(sys, "argv", shlex.split(f'{base_argv} --hpsv3-prompt-metadata-key "  "'))
    args = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
    set_default_diffusion_args(args)
    with pytest.raises(ValueError, match="--hpsv3-prompt-metadata-key must be non-empty"):
        miles_validate_args(args)
