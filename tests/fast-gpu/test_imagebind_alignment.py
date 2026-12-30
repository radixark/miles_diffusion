"""ImageBind on the real checkpoint: the scorer feeds the model exactly what the official file loaders feed it.

A clip is written as a lossless RGB mp4 and a float wav, loaded by ImageBind's own
``load_and_transform_video_data`` / ``load_and_transform_audio_data``, and compared with the scorer's clips built
from the same tensors; the reward is checked against the cosine similarity of the official embeddings.

Covered, for 2.4 s / 4 s / 5 s stereo clips: video clips equal the official ones bit for bit (1); audio clips equal
the official ones bit for bit (2); the reward equals the official cosine (3); the caller's waveform is unchanged,
although the official fbank subtracts the mean in place (4).
"""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=450, suite="stage-b-3-gpu-h200", labels=[])

from fractions import Fraction

import av
import numpy as np
import pytest
import scipy.io.wavfile
import torch

from miles.rollout.rm_hub.imagebind import ImageBindScorer
from miles.utils.types import GeneratedMedia

_FPS, _SAMPLE_RATE, _HEIGHT, _WIDTH = 24, 24000, 192, 320


@pytest.fixture(scope="module")
def scorer():
    return ImageBindScorer(device="cuda", checkpoint_path=None)


def _write_lossless_files(frames: torch.Tensor, audio: torch.Tensor, directory) -> tuple[str, str]:
    video_path, audio_path = str(directory / "clip.mp4"), str(directory / "clip.wav")
    container = av.open(video_path, "w")
    stream = container.add_stream("libx264rgb", rate=Fraction(_FPS))
    stream.width, stream.height, stream.pix_fmt, stream.options = _WIDTH, _HEIGHT, "rgb24", {"qp": "0"}
    for frame in frames:
        container.mux(stream.encode(av.VideoFrame.from_ndarray(frame.numpy(), format="rgb24")))
    container.mux(stream.encode())
    container.close()
    scipy.io.wavfile.write(audio_path, _SAMPLE_RATE, audio.T.numpy().astype(np.float32))
    return video_path, audio_path


def _read_float_wav(path: str) -> tuple[torch.Tensor, int]:
    """``torchaudio.load`` for the official audio loader: the float wav as written, without a codec backend."""
    sample_rate, data = scipy.io.wavfile.read(path)
    return torch.from_numpy(data).T.contiguous(), sample_rate


@pytest.mark.parametrize("num_frames", [57, 96, 120])
def test_scorer_matches_the_official_imagebind_loaders(scorer, num_frames, tmp_path, monkeypatch):
    """A wrong clip boundary, frame pick, resize or fbank setting changes the embeddings the reward compares."""
    from imagebind import data as imagebind_data
    from imagebind.models.imagebind_model import ModalityType

    monkeypatch.setattr(imagebind_data.torchaudio, "load", _read_float_wav)
    generator = torch.Generator().manual_seed(num_frames)
    frames = torch.randint(0, 256, (num_frames, _HEIGHT, _WIDTH, 3), generator=generator, dtype=torch.uint8)
    audio = 0.1 * torch.randn(2, round(num_frames / _FPS * _SAMPLE_RATE), generator=generator)
    video_path, audio_path = _write_lossless_files(frames, audio, tmp_path)
    media = GeneratedMedia(
        visual=frames.permute(3, 0, 1, 2).float() / 255.0,
        video_fps=_FPS,
        audio=audio.clone(),
        audio_sample_rate=_SAMPLE_RATE,
    )

    official_video = imagebind_data.load_and_transform_video_data([video_path], "cpu")
    official_audio = imagebind_data.load_and_transform_audio_data([audio_path], "cpu")
    assert torch.equal(scorer.video_clips(media.visual, media.video_fps)[None], official_video)
    assert torch.equal(scorer.audio_clips(media.audio, _SAMPLE_RATE)[None], official_audio)

    with torch.no_grad():
        official = scorer.model(
            {ModalityType.VISION: official_video.cuda(), ModalityType.AUDIO: official_audio.cuda()}
        )
    official_score = float(torch.cosine_similarity(official[ModalityType.VISION], official[ModalityType.AUDIO]))
    assert scorer([media])[0] == pytest.approx(official_score, abs=1e-6)
    assert torch.equal(media.audio, audio)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
