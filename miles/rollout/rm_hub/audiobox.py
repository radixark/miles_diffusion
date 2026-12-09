"""AudioBox Aesthetics reward (facebook/audiobox-aesthetics): perceptual audio quality.

Scores the generated audio track of a joint audio-video model (LTX-2.3 ``ltx_av``, MiniMax H3 ``t2va``)
on four axes introduced by Meta's Audiobox-Aesthetics predictor (arXiv 2502.05139):

* ``pq`` Production Quality  — acoustic fidelity / clarity
* ``pc`` Production Complexity — how involved the content is
* ``ce`` Content Enjoyment   — how pleasant the content is
* ``cu`` Content Usefulness  — how useful the content is

The predictor is a WavLM encoder plus one 5-layer MLP head per axis, released at
``facebook/audiobox-aesthetics``. The vendored model in ``_audiobox/`` is a faithful copy of the
official ``audiobox_aesthetics`` package, so scores match it bit-exact without a pip install.

``audiobox_rm`` returns a dict per sample ``{"pq", "pc", "ce", "cu", "overall"}``;
``overall = pq_weight*pq + pc_weight*pc + ce_weight*ce + cu_weight*cu``, and ``--reward-key``
picks the entry GRPO trains on (every key also gets its own ``rollout/reward/<name>_mean`` panel).
The model is no-reference: it scores the audio itself, not its alignment to the prompt.
"""

from __future__ import annotations

from collections.abc import Sequence

import ray
import torch
import torch.nn.functional as F

from miles.utils.misc import SingletonMeta
from miles.utils.types import GeneratedMedia, Sample

from .core import AsyncRewardActorPool, record_reward_queue_depth

# Model checkpoint and its target (reference) sample rate.
_AUDIOBOX_REPO = "facebook/audiobox-aesthetics"
_SAMPLE_RATE = 16000

# The four aesthetic axes, in the checkpoint's order; dict keys are lowercased for the panels.
_AXES = ("CE", "CU", "PC", "PQ")
_DIMENSIONS = tuple(axis.lower() for axis in _AXES)  # ("ce", "cu", "pc", "pq")

# The predictor windows the utterance into 10 s segments and averages them; a short clip is one window.
_WINDOW_SECONDS = 10.0
_HOP_SECONDS = 10.0


def _make_inference_batch(
    input_wavs: list[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float], list[int]]:
    """Window each mono 16 kHz waveform into ``_WINDOW_SECONDS`` chunks; port of the official
    ``make_inference_batch`` (hop == window, so chunks never overlap; the last chunk is zero-padded)."""
    offset = int(_HOP_SECONDS * _SAMPLE_RATE)
    winlen = int(_WINDOW_SECONDS * _SAMPLE_RATE)
    wavs, masks, weights, bids = [], [], [], []
    for bid, wav in enumerate(input_wavs):
        if wav.shape[-1] == 0:
            raise ValueError("AudioBox reward received an empty waveform")
        for ii in range(0, wav.shape[-1], offset):
            wav_ii = wav[..., ii : ii + winlen]
            wav_ii_len = wav_ii.shape[-1]
            if wav_ii_len < winlen:
                wav_ii = F.pad(wav_ii, (0, winlen - wav_ii_len))
            mask_ii = torch.zeros_like(wav_ii, dtype=torch.bool)
            mask_ii[:, :wav_ii_len] = True
            wavs.append(wav_ii)
            masks.append(mask_ii)
            weights.append(wav_ii_len / winlen)
            bids.append(bid)
    return wavs, masks, weights, bids


class AudioboxScorer(torch.nn.Module):
    """Audiobox-Aesthetics scorer for batches of ``GeneratedMedia.audio``; one dict per sample."""

    def __init__(
        self,
        *,
        device: str = "cuda",
        checkpoint_path: str | None = None,
        pq_weight: float = 1.0,
        pc_weight: float = 1.0,
        ce_weight: float = 1.0,
        cu_weight: float = 1.0,
    ) -> None:
        super().__init__()
        from ._audiobox import AesMultiOutput, Normalize

        self.device = torch.device(device)
        self.pq_weight = pq_weight
        self.pc_weight = pc_weight
        self.ce_weight = ce_weight
        self.cu_weight = cu_weight
        repo = checkpoint_path or _AUDIOBOX_REPO

        model = AesMultiOutput.from_pretrained(repo)
        model.to(self.device)
        model.eval()
        self.model = model
        # the checkpoint stores the per-axis (mean, std) used to de-normalise the raw head output
        self.target_transform = {
            axis: Normalize(mean=model.target_transform[axis]["mean"], std=model.target_transform[axis]["std"])
            for axis in _AXES
        }

    @torch.no_grad()
    def forward(self, outputs: Sequence[GeneratedMedia]) -> list[dict[str, float]]:
        import torchaudio

        # resample to the predictor's 16 kHz and mix to mono, as the official predictor does
        wavs = []
        for output in outputs:
            wav = torch.as_tensor(output.audio, dtype=torch.float32)
            sr = output.audio_sample_rate
            if sr != _SAMPLE_RATE:
                wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=_SAMPLE_RATE)
            wavs.append(wav.mean(dim=0, keepdim=True))

        windows, masks, weights, bids = _make_inference_batch(wavs)
        windows = torch.stack(windows).to(self.device)
        masks = torch.stack(masks).to(self.device)
        weights = torch.tensor(weights, device=self.device)
        bids = torch.tensor(bids, device=self.device)

        preds_all = self.model({"wav": windows, "mask": masks})
        rows = []
        for i in range(len(outputs)):
            row = {}
            for axis, dim in zip(_AXES, _DIMENSIONS, strict=True):
                preds = self.target_transform[axis].inverse(preds_all[axis])
                weights_ii = weights[bids == i]
                row[dim] = float((preds[bids == i] * weights_ii).sum() / weights_ii.sum().clamp(min=1e-9))
            row["overall"] = (
                self.pq_weight * row["pq"]
                + self.pc_weight * row["pc"]
                + self.ce_weight * row["ce"]
                + self.cu_weight * row["cu"]
            )
            rows.append(row)
        return rows


class AudioboxRewardActor:
    required_media = frozenset({"audio"})

    def __init__(self, **scorer_kwargs) -> None:
        use_cuda = bool(ray.get_gpu_ids()) and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(0)
        self.scorer = AudioboxScorer(device="cuda" if use_cuda else "cpu", **scorer_kwargs)

    def score_batch(self, outputs: list[GeneratedMedia], prompts: list[str]) -> list[dict[str, float]]:
        # the predictor is no-reference, so prompts go unused
        return self.scorer(outputs)


class AsyncAudioboxPool(AsyncRewardActorPool, metaclass=SingletonMeta):
    """Ray actor pool for AudioBox Aesthetics reward inference."""

    def __init__(self, args, placement_group=None, slots=None) -> None:
        super().__init__(
            args=args,
            actor_cls=AudioboxRewardActor,
            actor_kwargs={
                "checkpoint_path": args.audiobox_checkpoint_path,
                "pq_weight": args.audiobox_pq_weight,
                "pc_weight": args.audiobox_pc_weight,
                "ce_weight": args.audiobox_ce_weight,
                "cu_weight": args.audiobox_cu_weight,
            },
            num_workers=args.audiobox_num_workers,
            batch_size=args.audiobox_batch_size,
            num_gpus_per_worker=args.audiobox_num_gpus_per_worker,
            colocate=args.audiobox_reward_colocate,
            name="audiobox",
            placement_group=placement_group,
            slots=slots,
        )


async def audiobox_rm(args, samples: Sequence[Sample]) -> list[dict[str, float]]:
    pool = AsyncAudioboxPool(args)
    # the pool refuses a sample without a waveform, so a model that returns no audio fails here
    scores, max_queue_depth = await pool.score([s.generated_media for s in samples], [s.prompt for s in samples])
    record_reward_queue_depth(samples, "audiobox", max_queue_depth)
    return scores
