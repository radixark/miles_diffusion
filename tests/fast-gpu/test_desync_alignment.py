"""DeSync on the real Synchformer checkpoint: the scorer reads the offset a clip was built with, and scores what
av-benchmark's own file pipeline scores.

Each clip is a noise texture with white flashes and a click per flash; the click is delayed by a known shift.
av-benchmark runs from a clone at a pinned commit, on the same clip written to a lossless mp4 and a wav: its
VideoDataset decodes and transforms the frames, its SynchformerAudioDataset reads the track, and its segmenting
(extract_video.py / extract.py, copied with einops' rearrange written as reshape, since those modules import
ImageBind) feeds Synchformer on the GPU, as extract.py runs it. The model is the vendored one: av-benchmark's own
calls a transformers API that version 5 removed, the one change the vendored copy makes, on the same weights.

Covered: an in-sync 8 s clip scores 0 (1); a +0.4 s and a -0.6 s shift score exactly 0.4 and 0.6 s (2);
a 5 s clip at 24 fps, one window, reads its shift too (3); the video segments equal av-benchmark's bit for bit,
and the DeSync equals its own (4).
"""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=240, suite="stage-b-3-gpu-h200", labels=[])

import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import av
import numpy as np
import pytest
import scipy.io.wavfile
import torch
import torchaudio

from miles.rollout.rm_hub.desync import DesyncScorer
from miles.utils.types import GeneratedMedia

_FPS, _SAMPLE_RATE, _HEIGHT, _WIDTH = 24, 24000, 192, 256
AV_BENCHMARK_REVISION = "f351b9a6fc6abde746d5f8e1d4c47c883319cb41"
_CACHE = Path.home() / ".cache" / "miles"


def _clip_tensors(num_frames: int, audio_shift_seconds: float) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 ``[F, H, W, 3]`` frames and a mono waveform whose clicks lag the flashes by ``audio_shift_seconds``."""
    generator = torch.Generator().manual_seed(num_frames)
    frames = torch.randint(0, 120, (num_frames, _HEIGHT, _WIDTH, 3), generator=generator, dtype=torch.uint8)
    num_samples = round(num_frames / _FPS * _SAMPLE_RATE)
    audio = 0.01 * torch.randn(num_samples, generator=generator)
    click_time = torch.arange(2400) / _SAMPLE_RATE
    click = 0.8 * torch.sin(2 * torch.pi * 1000 * click_time) * torch.exp(-click_time * 60)
    for flash in sorted(set(torch.randint(4, num_frames - 4, (num_frames // 10,), generator=generator).tolist())):
        frames[flash] = 250
        start = int((flash / _FPS + audio_shift_seconds) * _SAMPLE_RATE)
        if 0 <= start < num_samples - click.shape[0]:
            audio[start : start + click.shape[0]] += click
    return frames, audio


def _media(frames: torch.Tensor, audio: torch.Tensor) -> GeneratedMedia:
    return GeneratedMedia(
        visual=frames.permute(3, 0, 1, 2).float() / 255.0,
        video_fps=_FPS,
        audio=audio[None],
        audio_sample_rate=_SAMPLE_RATE,
    )


@pytest.fixture(scope="module")
def scorer():
    return DesyncScorer(device="cuda", checkpoint_path=None)


@pytest.mark.parametrize(
    "num_frames, shift, expected",
    [(192, 0.0, 0.0), (192, 0.4, 0.4), (192, -0.6, 0.6), (120, 0.2, 0.2)],
)
def test_desync_reads_the_offset_the_clip_was_built_with(scorer, num_frames, shift, expected):
    """(1-3) A misaligned frame resampling or audio segmenting shifts one stream against the other and moves the
    offset."""
    assert scorer(_media(*_clip_tensors(num_frames, shift))) == pytest.approx(expected, abs=1e-6)


def _clone_av_benchmark() -> Path:
    target = _CACHE / f"av_benchmark_{AV_BENCHMARK_REVISION[:12]}"
    if target.is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    # cloned into a staging directory and renamed into place, so an interrupted run leaves nothing half-cloned
    staging = Path(tempfile.mkdtemp(prefix=target.name + "_", dir=target.parent))
    subprocess.run(
        ["git", "clone", "--quiet", "https://github.com/hkchengrex/av-benchmark.git", str(staging)], check=True
    )
    subprocess.run(["git", "-C", str(staging), "checkout", "--quiet", AV_BENCHMARK_REVISION], check=True)
    try:
        staging.rename(target)
    except OSError:  # a concurrent run finished first
        shutil.rmtree(staging, ignore_errors=True)
    return target


@pytest.fixture(scope="module")
def av_benchmark():
    """av-benchmark's data pipeline and offset grid, imported from the pinned clone."""
    sys.path.insert(0, str(_clone_av_benchmark()))
    # audio_dataset imports a pytorchvideo clip sampler at module level that SynchformerAudioDataset never uses
    pytorchvideo_stub = {
        "pytorchvideo": ModuleType("pytorchvideo"),
        "pytorchvideo.data": ModuleType("pytorchvideo.data"),
    }
    pytorchvideo_stub["pytorchvideo.data.clip_sampling"] = ModuleType("pytorchvideo.data.clip_sampling")
    pytorchvideo_stub["pytorchvideo.data.clip_sampling"].ConstantClipsPerVideoSampler = None
    saved = {name: sys.modules.get(name) for name in pytorchvideo_stub}
    sys.modules.update(pytorchvideo_stub)
    try:
        from av_bench.data import audio_dataset, video_dataset
        from av_bench.synchformer.synchformer import make_class_grid
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name)
            else:
                sys.modules[name] = module
    yield {
        "audio_dataset": audio_dataset,
        "video_dataset": video_dataset,
        "class_grid": make_class_grid(-2, 2, 21),
    }
    sys.path.remove(str(_clone_av_benchmark()))


def _encode_video_with_sync(synchformer, x):
    # av-benchmark extract_video.py's encode_video_with_sync
    b, t, c, h, w = x.shape
    segment_size, step_size = 16, 8
    num_segments = (t - segment_size) // step_size + 1
    segments = [x[:, i * step_size : i * step_size + segment_size] for i in range(num_segments)]
    x = torch.stack(segments, dim=1).reshape(b * num_segments, 1, segment_size, c, h, w)
    x = synchformer.extract_vfeats(x)
    return x.reshape(b, num_segments, *x.shape[2:])


def _encode_audio_with_sync(synchformer, x, mel, pad_or_truncate):
    # av-benchmark extract.py's encode_audio_with_sync
    b, t = x.shape
    segment_size, step_size = 10240, 10240 // 2
    num_segments = (t - segment_size) // step_size + 1
    segments = [x[:, i * step_size : i * step_size + segment_size] for i in range(num_segments)]
    x = mel(torch.stack(segments, dim=1))
    x = pad_or_truncate(torch.log(x + 1e-6), 66)
    x = (x - -4.2677393) / (2 * 4.5689974)
    return synchformer.extract_afeats(x.unsqueeze(2))


def _write_lossless_files(frames: torch.Tensor, audio: torch.Tensor, directory: Path) -> tuple[Path, Path]:
    video_path, audio_path = directory / "clip.mp4", directory / "clip.wav"
    container = av.open(str(video_path), "w")
    stream = container.add_stream("libx264rgb", rate=Fraction(_FPS))
    stream.width, stream.height, stream.pix_fmt, stream.options = _WIDTH, _HEIGHT, "rgb24", {"qp": "0"}
    for frame in frames:
        container.mux(stream.encode(av.VideoFrame.from_ndarray(frame.numpy(), format="rgb24")))
    container.mux(stream.encode())
    container.close()
    scipy.io.wavfile.write(audio_path, _SAMPLE_RATE, audio.numpy().astype(np.float32))
    return video_path, audio_path


def _read_float_wav(path) -> tuple[torch.Tensor, int]:
    """``torchaudio.load`` for av-benchmark's audio dataset: the float wav as written, without a codec backend."""
    sample_rate, data = scipy.io.wavfile.read(path)
    return torch.from_numpy(data)[None], sample_rate


@pytest.mark.parametrize("num_frames, shift", [(192, 0.0), (192, 0.4), (192, -0.6), (120, 0.0), (130, 0.2)])
@torch.no_grad()
def test_desync_matches_av_benchmark(scorer, av_benchmark, num_frames, shift, tmp_path, monkeypatch):
    """(4) A frame pick, transform, segment boundary or mel setting off av-benchmark's changes what Synchformer sees,
    so the reward would no longer be the DeSync papers report."""
    monkeypatch.setattr(torchaudio, "load", _read_float_wav)
    frames, audio = _clip_tensors(num_frames, shift)
    video_path, audio_path = _write_lossless_files(frames, audio, tmp_path)
    duration = num_frames / _FPS
    model = scorer.model

    sync_video = av_benchmark["video_dataset"].VideoDataset([video_path], duration_sec=duration)[0]["sync_video"]
    waveform, _ = av_benchmark["audio_dataset"].SynchformerAudioDataset([audio_path], duration=duration)[0]
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, win_length=400, hop_length=160, n_fft=1024, n_mels=128
    ).cuda()
    video_features = _encode_video_with_sync(model, sync_video[None].cuda())
    audio_features = _encode_audio_with_sync(
        model, waveform[None].cuda(), mel, av_benchmark["audio_dataset"].pad_or_truncate
    )
    official_offsets = []
    # av-benchmark scores a clip of up to 9.6 s on its first and last 14 segments
    for window in (slice(None, 14), slice(-14, None)):
        logits = model.compare_v_a(video_features[:, window], audio_features[:, window])
        official_offsets.append(abs(float(av_benchmark["class_grid"][int(logits.argmax(dim=-1))])))

    media = _media(frames, audio)
    our_segments = scorer.video_segments(media.visual, _FPS)
    official_segments = torch.stack([sync_video[i * 8 : i * 8 + 16] for i in range(our_segments.shape[0])])
    assert torch.equal(our_segments, official_segments)
    assert scorer(media) == sum(official_offsets) / len(official_offsets)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
