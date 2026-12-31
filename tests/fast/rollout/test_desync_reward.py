"""DeSync reward preprocessing and plumbing that do not need the checkpoint.

Mental model (one audio-video clip scored by Synchformer):

    visual [C, F, H, W] at video_fps            audio [C, L] at audio_sample_rate
      -> 25 fps as ffmpeg fps=25 picks frames (1)     -> mono 16 kHz -> log-mel segments (2)
      -> 224 crop -> 16-frame segments, step 8        -> 10240-sample segments, step 5120
                 \\_______________ S segments of 0.32 s each _______________/
      -> evenly spaced 14-segment windows covering S (3)   [:14] and [-14:] when S <= 28
      -> |offset| of each window, averaged (4)   -> reward = -DeSync
      S < 14 (under 4.8 s) is an error that names the fewest frames that fill a window (5, 8); an image is refused

Pool: needs visual + audio, passes the checkpoint to the actor (6); batched_async_rm routes desync through the
registry (7); an audio-video command line with desync parses.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])

import math
import shlex
import subprocess
import sys
from argparse import Namespace
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import AsyncMock

import imageio_ffmpeg
import numpy as np
import pytest
import torch
import torchaudio

import miles.rollout.rm_hub.desync as desync_module
from miles.rollout.rm_hub import batched_async_rm
from miles.rollout.rm_hub.desync import (
    DesyncScorer,
    desync_reward_from_offset,
    resample_frame_indices,
    window_starts,
)
from miles.utils.types import GeneratedMedia, Sample


def _ffmpeg_fps25_frame_indices(num_frames: int, fps: Fraction) -> list[int]:
    """Source frame of every frame ffmpeg's ``fps=25:round=near`` filter emits; each source frame carries its index."""
    frames = np.zeros((num_frames, 4, 4, 3), np.uint8)
    frames[..., 0] = np.arange(num_frames)[:, None, None] % 256
    frames[..., 1] = np.arange(num_frames)[:, None, None] // 256
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "4x4", "-r", str(fps), "-i", "-",
        "-vf", "fps=25:round=near:start_time=0",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]  # fmt: skip
    out = subprocess.run(command, input=frames.tobytes(), capture_output=True, check=True).stdout
    emitted = np.frombuffer(out, np.uint8).reshape(-1, 4, 4, 3)
    return (emitted[:, 0, 0, 0].astype(int) + 256 * emitted[:, 0, 0, 1].astype(int)).tolist()


@pytest.mark.parametrize(
    "num_frames, fps",
    [(57, Fraction(24)), (120, Fraction(24)), (150, Fraction(30)), (100, Fraction(24000, 1001)), (49, Fraction(16))],
)
def test_frames_are_resampled_to_25_fps_as_ffmpeg_does(num_frames, fps):
    """(1) av-benchmark decodes at 25 fps with ffmpeg; picking the nearest instead of ffmpeg's frame shifts the clip."""
    ours = resample_frame_indices(num_frames, float(fps))
    # av-benchmark keeps int(25 * duration) of the frames ffmpeg emits
    assert len(ours) == int(25 * num_frames / fps)
    assert ours == _ffmpeg_fps25_frame_indices(num_frames, fps)[: len(ours)]


def test_video_segments_match_av_benchmark():
    """(1) A different resize, crop or normalization, or transforming after the 25 fps pick changes every frame."""
    from torchvision.transforms import v2

    scorer = DesyncScorer.__new__(DesyncScorer)
    torch.nn.Module.__init__(scorer)
    generator = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (120, 3, 90, 160), generator=generator, dtype=torch.uint8)

    # av-benchmark: VideoDataset decodes at 25 fps, truncates, applies sync_transform; extract_video segments it
    sync_transform = v2.Compose(
        [
            v2.Resize(224, interpolation=v2.InterpolationMode.BICUBIC),
            v2.CenterCrop(224),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    decoded = sync_transform(frames[resample_frame_indices(120, 24.0)])
    num_segments = (decoded.shape[0] - 16) // 8 + 1
    reference = torch.stack([decoded[i * 8 : i * 8 + 16] for i in range(num_segments)])

    assert torch.equal(scorer.video_segments(frames.permute(1, 0, 2, 3).float() / 255.0, 24.0), reference)


def test_audio_segments_match_av_benchmark():
    """(2) A wrong mel constant, log epsilon, pad or normalization moves every audio feature."""
    scorer = DesyncScorer.__new__(DesyncScorer)
    torch.nn.Module.__init__(scorer)
    scorer.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, win_length=400, hop_length=160, n_fft=1024, n_mels=128
    )
    torch.manual_seed(0)
    audio = torch.randn(2, 24000 * 5)

    # av-benchmark: SynchformerAudioDataset.sample + encode_audio_with_sync, verbatim up to extract_afeats
    waveform = torchaudio.transforms.Resample(24000, 16000)(audio.mean(dim=0))[None]
    num_segments = (waveform.shape[1] - 10240) // 5120 + 1
    segments = torch.stack([waveform[:, i * 5120 : i * 5120 + 10240] for i in range(num_segments)], dim=1)
    reference = torch.log(scorer.mel_spectrogram(segments) + 1e-6)
    reference = torch.nn.functional.pad(reference, (0, 66 - reference.shape[-1]))
    reference = (reference - -4.2677393) / (2 * 4.5689974)

    assert torch.equal(scorer.audio_segments(audio, 24000), reference[0])


@pytest.mark.parametrize(
    "num_segments, expected",
    [(14, [0]), (15, [0, 1]), (24, [0, 10]), (28, [0, 14]), (29, [0, 8, 15]), (56, [0, 14, 28, 42])],
)
def test_windows_are_av_benchmarks_first_and_last_up_to_9_6_s_and_cover_longer_clips(num_segments, expected):
    """(3) Up to 28 segments the windows must be av-benchmark's [:14] and [-14:]; past that they must cover every
    segment, or part of a long clip goes unscored."""
    starts = window_starts(num_segments)

    assert starts == expected
    covered = set().union(*(range(start, start + 14) for start in starts))
    assert covered == set(range(num_segments))


def _scorer_with_stub_model(logits_per_window: list[int]) -> DesyncScorer:
    scorer = DesyncScorer.__new__(DesyncScorer)
    torch.nn.Module.__init__(scorer)
    scorer.device = torch.device("cpu")
    scorer.offset_grid = torch.linspace(-2, 2, 21)
    windows = iter(logits_per_window)
    scorer.model = SimpleNamespace(
        extract_vfeats=lambda video: torch.zeros(video.shape[0], 1, 8, 4),
        extract_afeats=lambda audio: torch.zeros(1, audio.shape[1], 6, 4),
        compare_v_a=lambda video, audio: torch.nn.functional.one_hot(torch.tensor([next(windows)]), 21).float(),
    )
    scorer.video_segments = lambda visual, fps: torch.zeros(visual.shape[1] // 8, 16, 3, 2, 2)
    scorer.audio_segments = lambda audio, sample_rate: torch.zeros(audio.shape[-1] // 5120, 128, 66)
    return scorer


def test_desync_is_the_mean_absolute_offset_over_windows_and_the_reward_its_negative():
    """(4) Averaging signed offsets would let a +0.4 s and a -0.4 s window cancel out to a perfect score."""
    # 24 segments -> windows [0, 10]; class 12 is +0.4 s, class 8 is -0.4 s
    scorer = _scorer_with_stub_model([12, 8])
    media = GeneratedMedia(
        visual=torch.zeros(3, 24 * 8, 2, 2),
        video_fps=25.0,
        audio=torch.zeros(1, 24 * 5120),
        audio_sample_rate=16000,
    )

    actor = desync_module.DesyncRewardActor.__new__(desync_module.DesyncRewardActor)
    actor.scorer = scorer
    assert actor.score_batch([media], ["unused"]) == [pytest.approx(-0.4)]

    actor.scorer = _scorer_with_stub_model([12, 8])
    actor.score_type = "art-paper-style"
    assert actor.score_batch([media], ["unused"]) == [pytest.approx(1.0 / 1.4)]


def test_desync_reward_from_offset_rejects_unknown_score_type():
    assert desync_reward_from_offset(0.0, "neg-offset") == pytest.approx(0.0)
    assert desync_reward_from_offset(0.0, "art-paper-style") == pytest.approx(1.0)
    assert desync_reward_from_offset(0.6, "art-paper-style") == pytest.approx(1.0 / 1.6)
    with pytest.raises(ValueError, match="Unknown --desync-score-type"):
        desync_reward_from_offset(0.4, "invalid")
    with pytest.raises(ValueError, match="Unknown --desync-score-type"):
        desync_module.DesyncRewardActor(score_type="invalid")


def test_a_clip_shorter_than_one_window_is_refused():
    """(5) Padding a short clip would score frames that were never generated."""
    scorer = _scorer_with_stub_model([])
    media = GeneratedMedia(
        visual=torch.zeros(3, 13 * 8, 2, 2),
        video_fps=25.0,
        audio=torch.zeros(1, 24 * 5120),
        audio_sample_rate=16000,
    )

    with pytest.raises(ValueError, match="render at least 120 frames"):
        scorer(media)
    with pytest.raises(ValueError, match="scores videos, but a sample generated an image"):
        scorer(GeneratedMedia(visual=torch.zeros(3, 1, 2, 2), audio=media.audio, audio_sample_rate=16000))


@pytest.mark.parametrize("fps", [8, 16, 24, 25, 30, 60])
def test_the_minimum_a_short_clip_is_told_is_the_fewest_frames_whose_resampling_fills_a_window(fps):
    """(8) A run told to render that many frames must be scorable, and one frame fewer must not be."""
    count = math.ceil(desync_module._WINDOW_SECONDS * fps)
    assert len(resample_frame_indices(count, fps)) >= 120 > len(resample_frame_indices(count - 1, fps))


def _pool_args(**overrides) -> Namespace:
    args = dict(
        desync_checkpoint_path=None,
        desync_score_type="neg-offset",
        desync_num_workers=1,
        desync_batch_size=8,
        desync_num_gpus_per_worker=1.0,
        desync_reward_colocate=False,
    )
    return Namespace(**(args | overrides))


def test_pool_passes_the_checkpoint_to_its_actors(monkeypatch):
    """(6) A checkpoint flag that does not reach the actor would score with the default weights."""
    captured = {}
    monkeypatch.setattr(desync_module.AsyncRewardActorPool, "__init__", lambda self, **kwargs: captured.update(kwargs))
    pool = desync_module.AsyncDesyncPool.__new__(desync_module.AsyncDesyncPool)

    pool.__init__(_pool_args(desync_score_type="art-paper-style"))
    assert captured["actor_kwargs"] == {"checkpoint_path": None, "score_type": "art-paper-style"}
    assert captured["actor_cls"].required_media == frozenset({"visual", "audio"})


async def test_batched_async_rm_routes_desync_through_the_registry(monkeypatch):
    """A missing BUILTIN_RMS entry would leave --rm-type desync unroutable; the batch is scored in one call."""
    desync_rm = AsyncMock(return_value=[-0.2, 0.0])
    monkeypatch.setattr(desync_module, "desync_rm", desync_rm)
    args = Namespace(custom_rm_path=None, rm_type="desync", reward_weights_by_stream_view={"audio": {"desync": 1.0}})
    samples = [Sample(index=3), Sample(index=1)]

    assert await batched_async_rm(args, samples) == [{"desync": -0.2, "audio": -0.2}, {"desync": 0.0, "audio": 0.0}]
    desync_rm.assert_awaited_once_with(args, samples)


def _parse(monkeypatch, extra_args: str) -> Namespace:
    from miles.backends.fsdp_utils.arguments import load_fsdp_args
    from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args, set_default_diffusion_args

    argv = (
        "test --hf-checkpoint Lightricks/LTX-2.3 --diffusion-task t2v --prompt-data prompts.jsonl "
        "--rollout-batch-size 2 --n-samples-per-prompt 2 --global-batch-size 4 --num-rollout 1 "
        "--actor-num-gpus-per-node 2 --rollout-num-gpus 2 --rollout-num-gpus-per-engine 1 "
        "--micro-batch-size 1 --rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        "--diffusion-sde-type cps --diffusion-guidance-scale 1.0 "
        f"--diffusion-model-family ltx_av --fsdp-supervised-streams visual,audio --rm-type desync {extra_args}"
    )
    monkeypatch.setattr(sys, "argv", shlex.split(argv))
    args = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
    set_default_diffusion_args(args)
    miles_validate_args(args)
    return args


def test_an_audio_video_command_line_with_desync_parses(monkeypatch):
    """An unregistered flag or rm type would only surface once the engines launched."""
    args = _parse(monkeypatch, "--diffusion-output-num-frames 121")
    assert args.reward_weights_by_stream_view == {"joint": {"desync": 1.0}}
    assert (args.desync_num_workers, args.desync_batch_size, args.desync_score_type) == (1, 8, "neg-offset")

    args_art = _parse(monkeypatch, "--diffusion-output-num-frames 121 --desync-score-type art-paper-style")
    assert args_art.desync_score_type == "art-paper-style"
