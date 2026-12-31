"""VideoAlign reward plumbing that does not need the checkpoint.

Mental model (one video scored by VideoAlign):

    sample.generated_media (visual [C, F, H, W] at its video_fps; the whole video crosses, as for DOVER)
        -> AsyncRewardActorPool : requires visual, builds its actors from the flags (1); a command line parses (7)
        -> VideoAlignRewardActor : frames at 2 fps of the video's own fps as upstream's smart_nframes picks them (2),
                                   rounded to uint8 (3); an image is refused
        -> VideoAlignScorer : raw (VQ, MQ, TA) -> normalized -> --videoalign-score-type,
                              overall = sum, art-paper-style = 0.5 * VQ + 0.5 * TA (4)

The scorer runs through the real PEFT-wrapped model (6); batched_async_rm routes videoalign through the registry (5).
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import shlex
import sys
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

import miles.rollout.rm_hub.videoalign as videoalign_module
from miles.rollout.rm_hub import batched_async_rm
from miles.rollout.rm_hub.videoalign import VideoAlignRewardActor, VideoAlignScorer, frame_indices_at_2fps
from miles.utils.types import GeneratedMedia, Sample


def _pool_args(**overrides) -> Namespace:
    args = dict(
        videoalign_model_path="Qwen/Qwen2-VL-2B-Instruct",
        videoalign_checkpoint_path=None,
        videoalign_score_type="overall",
        videoalign_num_workers=1,
        videoalign_batch_size=4,
        videoalign_num_gpus_per_worker=1.0,
        videoalign_reward_colocate=False,
    )
    return Namespace(**(args | overrides))


def test_pool_builds_its_actors_from_the_flags(monkeypatch):
    """(1) A flag that does not reach the actor would score with the default checkpoint or head."""
    captured = {}
    monkeypatch.setattr(
        videoalign_module.AsyncRewardActorPool, "__init__", lambda self, **kwargs: captured.update(kwargs)
    )
    pool = videoalign_module.AsyncVideoAlignPool.__new__(videoalign_module.AsyncVideoAlignPool)

    pool.__init__(_pool_args())
    assert captured["actor_kwargs"] == {
        "model_path": "Qwen/Qwen2-VL-2B-Instruct",
        "checkpoint_path": None,
        "score_type": "overall",
    }
    assert captured["actor_cls"].required_media == frozenset({"visual"})


# recorded from upstream vision_process.smart_nframes({"fps": 2.0}) + torch.linspace(...).round() at 219ab9db
@pytest.mark.parametrize(
    "num_frames, fps, expected",
    [
        (57, 24, [0, 19, 37, 56]),
        (96, 24, [0, 14, 27, 41, 54, 68, 81, 95]),
        (121, 24, [0, 13, 27, 40, 53, 67, 80, 93, 107, 120]),
        (400, 30, [0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 207, 223, 239, 255, 271, 287, 303,
                   319, 335, 351, 367, 383, 399]),
    ],
)  # fmt: skip
def test_frames_are_sampled_as_upstream_samples_them(num_frames, fps, expected):
    """(2) The checkpoint was trained on 2 fps frames; every frame (or a fixed count) is off-distribution, and every
    frame of a long video does not fit in memory."""
    assert frame_indices_at_2fps(num_frames, fps) == expected


def test_actor_scores_the_sampled_frames_rounded_to_uint8():
    """(2, 3) Truncating 0.5 to 127 instead of rounding to 128 shifts every pixel the model sees."""
    actor = VideoAlignRewardActor.__new__(VideoAlignRewardActor)
    seen = {}
    actor.scorer = lambda prompts, videos: seen.update(prompts=prompts, videos=videos) or [1.5]
    visual = torch.zeros(3, 57, 1, 1)
    visual[:, 19] = 0.5

    assert actor.score_batch([GeneratedMedia(visual=visual, video_fps=24.0)], ["a prompt"]) == [1.5]
    frames = seen["videos"][0]
    assert len(frames) == 4
    assert frames[1].getpixel((0, 0)) == (128, 128, 128)
    assert seen["prompts"] == ["a prompt"]
    with pytest.raises(ValueError, match="scores videos, but a sample generated an image"):
        actor.score_batch([GeneratedMedia(visual=torch.zeros(3, 1, 1, 1))], ["a prompt"])


@pytest.mark.parametrize(
    "score_type, expected",
    [("vq", (5.0 - 3.6757) / 2.2476), ("mq", (2.0 - 1.1646) / 1.3811), ("ta", (4.0 - 2.8105) / 2.5121)],
)
def test_each_head_is_normalized_with_its_own_mean_and_std_and_overall_is_their_sum(score_type, expected):
    """(4) Reading the wrong column or another head's mean and std would train on the wrong criterion."""
    scorer = VideoAlignScorer.__new__(VideoAlignScorer)
    torch.nn.Module.__init__(scorer)
    scorer.device = torch.device("cpu")
    scorer.build_inputs = lambda prompts, videos: {"input_ids": torch.zeros(1)}
    scorer.model = SimpleNamespace(get_base_model=lambda: lambda **inputs: torch.tensor([[5.0, 2.0, 4.0]]))

    scorer.score_type = score_type
    assert scorer(["p"], [[]]) == [pytest.approx(expected)]
    scorer.score_type = "overall"
    overall = (5.0 - 3.6757) / 2.2476 + (2.0 - 1.1646) / 1.3811 + (4.0 - 2.8105) / 2.5121
    assert scorer(["p"], [[]]) == [pytest.approx(overall)]
    scorer.score_type = "art-paper-style"
    art_paper_style = 0.5 * (5.0 - 3.6757) / 2.2476 + 0.5 * (4.0 - 2.8105) / 2.5121
    assert scorer(["p"], [[]]) == [pytest.approx(art_paper_style)]


def test_videoalign_scorer_rejects_unknown_score_type_before_loading():
    """Invalid score types must fail immediately rather than after loading Qwen2-VL-2B and LoRA weights."""
    with pytest.raises(ValueError, match="Unknown --videoalign-score-type"):
        VideoAlignScorer(device="cpu", model_path="Qwen/Qwen2-VL-2B-Instruct", checkpoint_path=None, score_type="bad")


def test_scorer_runs_through_the_peft_wrapped_reward_model():
    """(6) PEFT's wrapper passes inputs_embeds, labels and output flags the reward model's forward does not take."""
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2VLConfig

    config = Qwen2VLConfig(
        text_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=128,
            rope_scaling={"type": "mrope", "mrope_section": [4, 2, 2]},
        ),
        vision_config=dict(depth=1, embed_dim=16, hidden_size=32, num_heads=2, patch_size=14, temporal_patch_size=2),
        vocab_size=128,
    )
    config._attn_implementation = "sdpa"
    model = videoalign_module._Qwen2VLRewardModel(config)
    model.special_token_ids = [10, 11, 12]
    targets = videoalign_module._find_target_linear_names(model, ["lm_head", "rm_head", "embed_tokens", "visual"])
    scorer = VideoAlignScorer.__new__(VideoAlignScorer)
    torch.nn.Module.__init__(scorer)
    scorer.device, scorer.score_type = torch.device("cpu"), "overall"
    scorer.model = get_peft_model(model, LoraConfig(target_modules=targets, r=4, lora_alpha=8, task_type="CAUSAL_LM"))
    input_ids = torch.tensor([[1, 10, 2, 11, 3, 12]])
    scorer.build_inputs = lambda prompts, videos: {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }

    (score,) = scorer(["p"], [[]])
    assert isinstance(score, float)


async def test_batched_async_rm_routes_videoalign_through_the_registry(monkeypatch):
    """A missing BUILTIN_RMS entry would leave --rm-type videoalign unroutable; the batch is scored in one call."""
    videoalign_rm = AsyncMock(return_value=[0.1, 0.2])
    monkeypatch.setattr(videoalign_module, "videoalign_rm", videoalign_rm)
    args = Namespace(
        custom_rm_path=None, rm_type="videoalign", reward_weights_by_stream_view={"visual": {"videoalign": 1.0}}
    )
    samples = [Sample(index=3), Sample(index=1)]

    assert await batched_async_rm(args, samples) == [
        {"videoalign": 0.1, "visual": 0.1},
        {"videoalign": 0.2, "visual": 0.2},
    ]
    videoalign_rm.assert_awaited_once_with(args, samples)


def _parse(monkeypatch, extra_args: str) -> Namespace:
    from miles.backends.fsdp_utils.arguments import load_fsdp_args
    from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args, set_default_diffusion_args

    argv = (
        "test --hf-checkpoint Lightricks/LTX-2.3 --diffusion-task t2v --prompt-data prompts.jsonl "
        "--rollout-batch-size 2 --n-samples-per-prompt 2 --global-batch-size 4 --num-rollout 1 "
        "--actor-num-gpus-per-node 2 --rollout-num-gpus 2 --rollout-num-gpus-per-engine 1 "
        "--micro-batch-size 1 --rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        "--diffusion-sde-type cps --diffusion-guidance-scale 1.0 "
        f"--diffusion-model-family ltx_av --fsdp-supervised-streams visual,audio --rm-type videoalign {extra_args}"
    )
    monkeypatch.setattr(sys, "argv", shlex.split(argv))
    args = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
    set_default_diffusion_args(args)
    miles_validate_args(args)
    return args


@pytest.mark.asyncio
async def test_videoalign_rm_reads_prompt_from_metadata_key(monkeypatch):
    pool = AsyncMock()
    pool.score.return_value = ([0.5], 1)
    monkeypatch.setattr(videoalign_module, "AsyncVideoAlignPool", lambda args: pool)
    sample = Sample(
        prompt="a cow moos in a meadow",
        metadata={"video_prompt": "a brown cow walking in a green meadow"},
        generated_output=torch.zeros(3, 4, 8, 8),
        video_fps=25.0,
    )

    assert await videoalign_module.videoalign_rm(
        Namespace(videoalign_prompt_metadata_key="video_prompt"), [sample]
    ) == [0.5]
    (_, prompts), _ = pool.score.await_args
    assert prompts == ["a brown cow walking in a green meadow"]


@pytest.mark.asyncio
async def test_videoalign_rm_validates_metadata_prompt_before_creating_pool(monkeypatch):
    pool_ctor = Mock(side_effect=AssertionError("AsyncVideoAlignPool must not be constructed on invalid metadata"))
    monkeypatch.setattr(videoalign_module, "AsyncVideoAlignPool", pool_ctor)
    sample = Sample(prompt="visual scene", metadata={}, generated_output=torch.zeros(3, 4, 8, 8), video_fps=25.0)

    with pytest.raises(ValueError, match="--videoalign-prompt-metadata-key"):
        await videoalign_module.videoalign_rm(Namespace(videoalign_prompt_metadata_key="video_prompt"), [sample])
    pool_ctor.assert_not_called()


def test_an_audio_video_command_line_with_videoalign_parses(monkeypatch):
    """(7) An unregistered flag or rm type would only surface once the engines launched."""
    args = _parse(monkeypatch, "")
    assert args.reward_weights_by_stream_view == {"joint": {"videoalign": 1.0}}
    assert (args.videoalign_score_type, args.videoalign_num_workers, args.videoalign_prompt_metadata_key) == (
        "overall",
        1,
        None,
    )

    args_art = _parse(
        monkeypatch, "--videoalign-score-type art-paper-style --videoalign-prompt-metadata-key video_prompt"
    )
    assert args_art.videoalign_score_type == "art-paper-style"
    assert args_art.videoalign_prompt_metadata_key == "video_prompt"

    with pytest.raises(ValueError, match="--videoalign-prompt-metadata-key must be non-empty"):
        _parse(monkeypatch, '--videoalign-prompt-metadata-key "  "')
