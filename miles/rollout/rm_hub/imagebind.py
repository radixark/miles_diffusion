"""ImageBind reward: how well the soundtrack of a joint audio-video rollout fits its picture.

The reward is the cosine similarity between ImageBind's embedding of the video and its embedding of the audio, with
the official ImageBind loaders' preprocessing (facebookresearch/ImageBind ``imagebind/data.py``): five 2 s video
clips and three 2 s audio clips, evenly spaced over the clip, each embedding averaged over its clips inside the
model. Only file decoding is replaced by indexing the rollout's tensors. It is not av-benchmark's IB-score, which
samples the video at 0.5 fps and needs at least 4 s; this preprocessing scores any length.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import ray
import torch
import torchaudio
import torchvision

from miles.utils.misc import SingletonMeta
from miles.utils.processing_utils import image_or_video_to_uint8
from miles.utils.types import GeneratedMedia, Sample

from .core import AsyncRewardActorPool, record_reward_queue_depth

_CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth"
_CLIP_SECONDS = 2
_VIDEO_CLIPS = 5
_AUDIO_CLIPS = 3
_SAMPLE_RATE = 16000
_FRAME_SIZE = 224
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_MEL_BINS = 128
_MEL_FRAMES = 204
_MEL_MEAN = -4.268
_MEL_STD = 9.138


class ImageBindScorer(torch.nn.Module):
    """ImageBind video-audio cosine for (video, waveform) pairs, in [-1, 1]."""

    def __init__(self, *, device: str = "cuda", checkpoint_path: str | None) -> None:
        super().__init__()
        from imagebind.models import imagebind_model

        self.device = torch.device(device)
        if checkpoint_path is None:
            state_dict = torch.hub.load_state_dict_from_url(_CHECKPOINT_URL, map_location="cpu", weights_only=True)
        else:
            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        # pretrained=False: the official loader downloads into ./.checkpoints of the working directory
        self.model = imagebind_model.imagebind_huge(pretrained=False)
        self.model.load_state_dict(state_dict, strict=True)
        self.model = self.model.eval().to(self.device)

    def video_clips(self, visual: torch.Tensor, fps: float) -> torch.Tensor:
        """``[C, F, H, W]`` at ``fps`` -> ``[15, 3, 2, 224, 224]``: 5 clips x 3 spatial crops, as
        ``load_and_transform_video_data`` builds them from a decoded file."""
        from imagebind.data import NormalizeVideo, SpatialCrop, get_clip_timepoints
        from pytorchvideo import transforms as pv_transforms
        from pytorchvideo.data.clip_sampling import ConstantClipsPerVideoSampler

        frames = image_or_video_to_uint8(visual, round_normalized=True)
        num_frames = frames.shape[1]
        clip_sampler = ConstantClipsPerVideoSampler(clip_duration=_CLIP_SECONDS, clips_per_video=_VIDEO_CLIPS)
        frame_sampler = pv_transforms.UniformTemporalSubsample(num_samples=_CLIP_SECONDS)
        video_transform = torchvision.transforms.Compose(
            [pv_transforms.ShortSideScale(_FRAME_SIZE), NormalizeVideo(mean=_CLIP_MEAN, std=_CLIP_STD)]
        )
        clips = []
        for start_seconds, end_seconds in get_clip_timepoints(clip_sampler, num_frames / fps):
            # pytorchvideo's EncodedVideoDecord.get_clip: the frames whose index lies in [ceil(fps*start), ceil(fps*end))
            start = math.ceil(fps * start_seconds)
            end = min(math.ceil(fps * end_seconds), num_frames)
            # the decoder hands the official loader uint8 frames it casts to float; casting only the picked two is exact
            clip = frame_sampler(frames[:, start:end]).float() / 255.0
            clips.append(video_transform(clip))
        return torch.stack(SpatialCrop(_FRAME_SIZE, num_crops=3)(clips))

    def audio_clips(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """``[C, L]`` at ``sample_rate`` -> ``[3, 1, 128, 204]`` normalized fbank clips, as
        ``load_and_transform_audio_data`` builds them from a decoded file."""
        from imagebind.data import get_clip_timepoints, waveform2melspec
        from pytorchvideo.data.clip_sampling import ConstantClipsPerVideoSampler

        # waveform2melspec subtracts the mean in place on a view of this tensor (later overlapping clips see it, as
        # in the official loader), so it must not be the caller's tensor
        waveform = audio.to(torch.float32, copy=True)
        if sample_rate != _SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, orig_freq=sample_rate, new_freq=_SAMPLE_RATE)
        clip_sampler = ConstantClipsPerVideoSampler(clip_duration=_CLIP_SECONDS, clips_per_video=_AUDIO_CLIPS)
        clips = []
        for start_seconds, end_seconds in get_clip_timepoints(clip_sampler, waveform.shape[1] / _SAMPLE_RATE):
            # a multi-channel clip goes in whole, as from a decoded file: kaldi fbank reads its first channel
            clip = waveform[:, int(start_seconds * _SAMPLE_RATE) : int(end_seconds * _SAMPLE_RATE)]
            clips.append((waveform2melspec(clip, _SAMPLE_RATE, _MEL_BINS, _MEL_FRAMES) - _MEL_MEAN) / _MEL_STD)
        return torch.stack(clips)

    @torch.no_grad()
    def forward(self, outputs: Sequence[GeneratedMedia]) -> list[float]:
        from imagebind.models.imagebind_model import ModalityType

        if any(output.video_fps is None for output in outputs):
            raise ValueError("the imagebind reward scores videos, but a sample generated an image")
        video = torch.stack([self.video_clips(output.visual, output.video_fps) for output in outputs]).to(self.device)
        audio = torch.stack([self.audio_clips(output.audio, output.audio_sample_rate) for output in outputs])
        embeddings = self.model({ModalityType.VISION: video, ModalityType.AUDIO: audio.to(self.device)})
        # the audio head scales its unit embedding by a fixed logit scale of 20, so the dot product is not the cosine
        scores = torch.cosine_similarity(embeddings[ModalityType.VISION], embeddings[ModalityType.AUDIO], dim=-1)
        return [float(score) for score in scores.float().cpu()]


class ImageBindRewardActor:
    required_media = frozenset({"visual", "audio"})

    def __init__(self, **scorer_kwargs) -> None:
        use_cuda = bool(ray.get_gpu_ids()) and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(0)
        self.scorer = ImageBindScorer(device="cuda" if use_cuda else "cpu", **scorer_kwargs)

    def score_batch(self, outputs: list[GeneratedMedia], prompts: list[str]) -> list[float]:
        # no-text metric: prompts go unused
        return self.scorer(outputs)


class AsyncImageBindPool(AsyncRewardActorPool, metaclass=SingletonMeta):
    """Ray actor pool for ImageBind reward inference."""

    def __init__(self, args, placement_group=None, slots=None) -> None:
        super().__init__(
            args=args,
            actor_cls=ImageBindRewardActor,
            actor_kwargs={"checkpoint_path": args.imagebind_checkpoint_path},
            num_workers=args.imagebind_num_workers,
            batch_size=args.imagebind_batch_size,
            num_gpus_per_worker=args.imagebind_num_gpus_per_worker,
            colocate=args.imagebind_reward_colocate,
            name="imagebind",
            placement_group=placement_group,
            slots=slots,
        )


async def imagebind_rm(args, samples: Sequence[Sample]) -> list[float]:
    pool = AsyncImageBindPool(args)
    # the pool refuses a sample without both a video and a waveform
    scores, max_queue_depth = await pool.score([s.generated_media for s in samples], [s.prompt for s in samples])
    record_reward_queue_depth(samples, "imagebind", max_queue_depth)
    return scores
