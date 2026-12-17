"""AudioBox Aesthetics on the real checkpoint: the vendored scorer matches the official model's forward.

The vendored ``_audiobox`` package is a byte-for-byte copy of facebookresearch/audiobox-aesthetics'
model code, so this loads the official ``config.json`` + ``model.safetensors`` and checks the reward
plumbing (16 kHz mono, 10 s windows, per-axis de-normalisation, weighted average, axis selection)
against an independent evaluation of the same official ``AesMultiOutput``.

Covered: windowing matches the official inference batch, including a partial last window (1);
all four axes de-normalise to the human 1-10 scale and differ from each other (2); the scorer's
``--audiobox-score-type`` picks exactly the corresponding official axis (3).
"""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=180, suite="stage-b-3-gpu-h200", labels=[])

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from miles.rollout.rm_hub._audiobox import AesMultiOutput, Normalize
from miles.rollout.rm_hub.audiobox import AudioboxScorer, _make_inference_batch
from miles.utils.types import GeneratedMedia

_SAMPLE_RATE = 16000
_WINDOW = 10 * _SAMPLE_RATE
_AXES = ("CE", "CU", "PC", "PQ")
_REPO = "facebook/audiobox-aesthetics"


def _wavs():
    torch.manual_seed(0)
    return [
        torch.randn(1, _SAMPLE_RATE) * 0.01,
        (0.1 * torch.sin(2 * torch.pi * 440 * torch.linspace(0, 1, _SAMPLE_RATE))).unsqueeze(0),
    ]


def _official_scores(model, wavs, device):
    """Official predictor's inference batch + per-axis de-normalisation, written independently."""
    windows, masks, weights, bids = [], [], [], []
    for i, wav in enumerate(wavs):
        for start in range(0, wav.shape[-1], _WINDOW):
            chunk = wav[..., start : start + _WINDOW]
            n = chunk.shape[-1]
            if n < _WINDOW:
                chunk = F.pad(chunk, (0, _WINDOW - n))
            mask = torch.zeros_like(chunk, dtype=torch.bool)
            mask[:, :n] = True
            windows.append(chunk)
            masks.append(mask)
            weights.append(n / _WINDOW)
            bids.append(i)
    preds_all = model({"wav": torch.stack(windows).to(device), "mask": torch.stack(masks).to(device)})
    transforms = {
        axis: Normalize(mean=model.target_transform[axis]["mean"], std=model.target_transform[axis]["std"])
        for axis in _AXES
    }
    w = torch.tensor(weights, device=device)
    b = torch.tensor(bids, device=device)
    rows = []
    for i in range(len(wavs)):
        row = {}
        for axis in _AXES:
            preds = transforms[axis].inverse(preds_all[axis])
            row[axis.lower()] = float((preds[b == i] * w[b == i]).sum() / w[b == i].sum())
        rows.append(row)
    return rows


@pytest.fixture(scope="module")
def checkpoint_dir():
    hf_hub_download(_REPO, "config.json")
    return Path(hf_hub_download(_REPO, "model.safetensors")).parent


def test_inference_batch_windows_like_official():
    wav = torch.randn(1, 12 * _SAMPLE_RATE)
    windows, masks, weights, bids = _make_inference_batch([wav])
    assert len(windows) == 2
    assert weights == pytest.approx([1.0, 0.2])
    assert bids == [0, 0]
    assert windows[0].shape[-1] == windows[1].shape[-1] == _WINDOW
    assert masks[1].sum().item() == 2 * _SAMPLE_RATE


def test_official_checkpoint_scores_all_axes(checkpoint_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AesMultiOutput.from_pretrained(str(checkpoint_dir)).to(device).eval()
    rows = _official_scores(model, _wavs(), device)
    assert len(rows) == 2
    for row in rows:
        assert 1.0 < min(row.values()) < max(row.values()) < 10.0
        assert len(set(round(v, 4) for v in row.values())) == 4


@pytest.mark.parametrize("axis", ["pq", "pc", "ce", "cu"])
def test_scorer_selects_the_official_axis(checkpoint_dir, axis):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wavs = _wavs()
    official = AesMultiOutput.from_pretrained(str(checkpoint_dir)).to(device).eval()
    expected = [row[axis] for row in _official_scores(official, wavs, device)]

    scorer = AudioboxScorer(device=device, checkpoint_path=str(checkpoint_dir), score_type=axis)
    media = [GeneratedMedia(audio=wav, audio_sample_rate=_SAMPLE_RATE) for wav in wavs]
    assert scorer(media) == pytest.approx(expected, rel=1e-5, abs=1e-5)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
