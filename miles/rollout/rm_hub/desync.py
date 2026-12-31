"""DeSync reward: audio-video synchronization of a joint audio-video rollout (LTX-2.3 ``ltx_av``, H3 ``t2va``).

DeSync is av-benchmark's metric (hkchengrex/av-benchmark): Synchformer classifies the offset between the
soundtrack and the picture on a grid from -2 s to +2 s in 0.2 s steps, and DeSync is the mean |offset| in
seconds. Synchformer reads exactly 4.8 s at a time (14 segments of 0.32 s per stream), so the clip is cut into
evenly spaced 4.8 s windows that cover it and their |offset| is averaged. For a clip of at most 9.6 s these are
av-benchmark's first and last 4.8 s, so the score equals its DeSync. The reward is ``-DeSync``: higher is better.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np
import ray
import torch
import torchaudio
from torchvision.transforms import v2

from miles.utils.misc import SingletonMeta
from miles.utils.processing_utils import image_or_video_to_uint8
from miles.utils.types import GeneratedMedia, Sample

from .core import AsyncRewardActorPool, record_reward_queue_depth

_CHECKPOINT_REPO = "hkchengrex/MMAudio"
_CHECKPOINT_REVISION = "eb13a1a98fdbec91753775c57b074ccdfc60587c"
_CHECKPOINT_FILENAME = "ext_weights/synchformer_state_dict.pth"
_SCORE_TYPES = ("neg-offset", "art-paper-style")

_VIDEO_FPS = 25
_FRAME_SIZE = 224
_FRAMES_PER_SEGMENT = 16
_FRAMES_PER_SEGMENT_STEP = 8
_SAMPLE_RATE = 16000
_SAMPLES_PER_SEGMENT = 10240
_SAMPLES_PER_SEGMENT_STEP = 5120
_SEGMENTS_PER_WINDOW = 14
_WINDOW_FRAMES = (_SEGMENTS_PER_WINDOW - 1) * _FRAMES_PER_SEGMENT_STEP + _FRAMES_PER_SEGMENT
_WINDOW_SECONDS = Fraction(_WINDOW_FRAMES, _VIDEO_FPS)
# Synchformer's log-mel statistics (av-benchmark extract.py)
_MEL_MEAN = -4.2677393
_MEL_STD = 4.5689974
_MEL_FRAMES = 66

# av-benchmark VideoDataset.sync_transform, applied to uint8 [T, C, H, W] frames
_FRAME_TRANSFORM = v2.Compose(
    [
        v2.Resize(_FRAME_SIZE, interpolation=v2.InterpolationMode.BICUBIC),
        v2.CenterCrop(_FRAME_SIZE),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)


def resample_frame_indices(num_frames: int, fps: float) -> list[int]:
    """Source frame shown in each 25 fps output frame, as ffmpeg's ``fps=25:round=near`` filter picks it.

    The filter rounds each source frame's timestamp to the nearest 25 fps tick (halves away from zero) and fills
    tick ``n`` with the last source frame rounded to at most ``n``.
    """
    num_output_frames = math.floor(num_frames * _VIDEO_FPS / fps)
    return [min(math.ceil((n + 0.5) * fps / _VIDEO_FPS) - 1, num_frames - 1) for n in range(num_output_frames)]


def window_starts(num_segments: int) -> list[int]:
    """First segment of each 14-segment window; the windows are evenly spaced and cover every segment."""
    num_windows = math.ceil(num_segments / _SEGMENTS_PER_WINDOW)
    return np.linspace(0, num_segments - _SEGMENTS_PER_WINDOW, num_windows).round().astype(int).tolist()


class DesyncScorer(torch.nn.Module):
    """Synchformer DeSync for (video, waveform) pairs; one |offset| in seconds per sample."""

    def __init__(self, *, device: str = "cuda", checkpoint_path: str | None) -> None:
        super().__init__()
        from ._synchformer import Synchformer, make_class_grid

        self.device = torch.device(device)
        if checkpoint_path is None:
            from huggingface_hub import hf_hub_download

            checkpoint_path = hf_hub_download(_CHECKPOINT_REPO, _CHECKPOINT_FILENAME, revision=_CHECKPOINT_REVISION)
        self.model = Synchformer()
        self.model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True), strict=True)
        self.model = self.model.eval().to(self.device)
        self.offset_grid = make_class_grid(-2, 2, 21)
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=_SAMPLE_RATE, win_length=400, hop_length=160, n_fft=1024, n_mels=128
        )

    def video_segments(self, visual: torch.Tensor, fps: float) -> torch.Tensor:
        """``[C, F, H, W]`` at ``fps`` -> ``[S, 16, 3, 224, 224]`` segments of the 25 fps clip."""
        frames = _FRAME_TRANSFORM(image_or_video_to_uint8(visual, round_normalized=True).permute(1, 0, 2, 3))
        frames = frames[resample_frame_indices(frames.shape[0], fps)]
        num_segments = (frames.shape[0] - _FRAMES_PER_SEGMENT) // _FRAMES_PER_SEGMENT_STEP + 1
        starts = range(0, num_segments * _FRAMES_PER_SEGMENT_STEP, _FRAMES_PER_SEGMENT_STEP)
        return torch.stack([frames[start : start + _FRAMES_PER_SEGMENT] for start in starts])

    def audio_segments(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """``[C, L]`` at ``sample_rate`` -> ``[S, 128, 66]`` normalized log-mel segments of the 16 kHz track."""
        waveform = audio.float().mean(dim=0)
        if sample_rate != _SAMPLE_RATE:
            # the transform, not torchaudio.functional.resample: av-benchmark's kernel, bit for bit
            waveform = torchaudio.transforms.Resample(sample_rate, _SAMPLE_RATE)(waveform)
        num_segments = (waveform.shape[0] - _SAMPLES_PER_SEGMENT) // _SAMPLES_PER_SEGMENT_STEP + 1
        starts = range(0, num_segments * _SAMPLES_PER_SEGMENT_STEP, _SAMPLES_PER_SEGMENT_STEP)
        segments = torch.stack([waveform[start : start + _SAMPLES_PER_SEGMENT] for start in starts])
        mel = torch.log(self.mel_spectrogram(segments) + 1e-6)
        mel = torch.nn.functional.pad(mel, (0, _MEL_FRAMES - mel.shape[-1]))
        return (mel - _MEL_MEAN) / (2 * _MEL_STD)

    @torch.no_grad()
    def forward(self, output: GeneratedMedia) -> float:
        if output.video_fps is None:
            raise ValueError("the desync reward scores videos, but a sample generated an image")
        video = self.video_segments(output.visual, output.video_fps)
        audio = self.audio_segments(output.audio, output.audio_sample_rate)
        num_segments = min(video.shape[0], audio.shape[0])
        if num_segments < _SEGMENTS_PER_WINDOW:
            raise ValueError(
                f"DeSync scores {float(_WINDOW_SECONDS):g} s windows, but the clip has {output.visual.shape[1]} frames at "
                f"{output.video_fps:g} fps and {output.audio.shape[-1] / output.audio_sample_rate:.2f} s of audio; "
                f"render at least {math.ceil(_WINDOW_SECONDS * output.video_fps)} frames (--diffusion-output-num-frames)"
            )
        video = video[:num_segments].to(self.device)
        audio = audio[:num_segments].to(self.device)
        # each segment its own batch row, as av-benchmark's (b s) 1 layout extracts video features
        video_features = self.model.extract_vfeats(video.unsqueeze(1)).squeeze(1).unsqueeze(0)
        audio_features = self.model.extract_afeats(audio.unsqueeze(0).unsqueeze(2))
        offsets = []
        for start in window_starts(num_segments):
            end = start + _SEGMENTS_PER_WINDOW
            logits = self.model.compare_v_a(video_features[:, start:end], audio_features[:, start:end])
            offsets.append(abs(float(self.offset_grid[int(logits.argmax(dim=-1))])))
        return sum(offsets) / len(offsets)


def desync_reward_from_offset(mean_abs_offset: float, score_type: str = "neg-offset") -> float:
    """Convert mean absolute offset (seconds, >= 0) to a higher-is-better reward."""
    if score_type == "neg-offset":
        return -mean_abs_offset
    if score_type == "art-paper-style":
        return 1.0 / (1.0 + mean_abs_offset)
    raise ValueError(f"Unknown --desync-score-type {score_type!r}; expected one of {_SCORE_TYPES}")


class DesyncRewardActor:
    required_media = frozenset({"visual", "audio"})
    score_type: str = "neg-offset"

    def __init__(self, *, score_type: str = "neg-offset", **scorer_kwargs) -> None:
        if score_type not in _SCORE_TYPES:
            raise ValueError(f"Unknown --desync-score-type {score_type!r}; expected one of {_SCORE_TYPES}")
        self.score_type = score_type
        use_cuda = bool(ray.get_gpu_ids()) and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(0)
        self.scorer = DesyncScorer(device="cuda" if use_cuda else "cpu", **scorer_kwargs)

    def score_batch(self, outputs: list[GeneratedMedia], prompts: list[str]) -> list[float]:
        # no-text metric: prompts go unused
        return [desync_reward_from_offset(self.scorer(output), self.score_type) for output in outputs]


class AsyncDesyncPool(AsyncRewardActorPool, metaclass=SingletonMeta):
    """Ray actor pool for DeSync reward inference."""

    def __init__(self, args, placement_group=None, slots=None) -> None:
        super().__init__(
            args=args,
            actor_cls=DesyncRewardActor,
            actor_kwargs={
                "checkpoint_path": args.desync_checkpoint_path,
                "score_type": args.desync_score_type,
            },
            num_workers=args.desync_num_workers,
            batch_size=args.desync_batch_size,
            num_gpus_per_worker=args.desync_num_gpus_per_worker,
            colocate=args.desync_reward_colocate,
            name="desync",
            placement_group=placement_group,
            slots=slots,
        )


async def desync_rm(args, samples: Sequence[Sample]) -> list[float]:
    pool = AsyncDesyncPool(args)
    # the pool refuses a sample without both a video and a waveform
    scores, max_queue_depth = await pool.score([s.generated_media for s in samples], [s.prompt for s in samples])
    record_reward_queue_depth(samples, "desync", max_queue_depth)
    return scores
