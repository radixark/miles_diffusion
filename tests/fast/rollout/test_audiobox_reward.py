"""AudioBox Aesthetics reward plumbing that does not need the checkpoint.

Mental model (one audio track scored by AudioBox):

    sample.generated_media (audio [C, L] at audio_sample_rate)
        -> audiobox_rm : one GeneratedMedia + prompt per sample to the pool
        -> AsyncRewardActorPool : requires audio, sends no video
        -> AudioboxRewardActor.score_batch -> AudioboxScorer : mono 16 kHz -> 10 s windows -> 4 heads
        -> reward is one float per sample (--audiobox-score-type picks a single axis or art-paper-style)

Covered: the actor returns one float per sample (1); audiobox_rm ships media and prompts and records its
backlog (2); the pool refuses a sample without audio (3); batched_async_rm takes the audiobox fast path
(4) and preserves order for mixed rm_types (5); the pool defaults to the HF repo and passes the score
type to its actors (6); the scorer returns only the selected axis (7) and combines denormalized axes for
art-paper-style (8); unknown score types fail before loading weights (9); CLI parses --audiobox-score-type (10).
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import shlex
import sys
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

import miles.rollout.rm_hub.audiobox as audiobox_module
import miles.rollout.rm_hub.core as core_module
from miles.rollout.rm_hub import batched_async_rm
from miles.rollout.rm_hub.audiobox import AudioboxRewardActor
from miles.utils.types import GeneratedMedia, Sample

_WAV = torch.zeros(2, 16000)  # one second of two-channel silence


def _sample_reward() -> float:
    return 7.0


def test_audiobox_actor_returns_one_float_per_sample():
    actor = AudioboxRewardActor.__new__(AudioboxRewardActor)
    seen = {}
    actor.scorer = lambda outputs: seen.setdefault("outputs", list(outputs)) and [_sample_reward() for _ in outputs]
    media = GeneratedMedia(audio=_WAV, audio_sample_rate=44100)

    assert actor.score_batch([media, media], ["a", "b"]) == [_sample_reward(), _sample_reward()]
    assert torch.equal(seen["outputs"][0].audio, _WAV)
    assert seen["outputs"][0].audio_sample_rate == 44100


async def test_audiobox_rm_ships_media_and_prompts_to_its_pool(monkeypatch):
    pool = AsyncMock()
    pool.score.return_value = ([_sample_reward()], 2)
    monkeypatch.setattr(audiobox_module, "AsyncAudioboxPool", lambda args: pool)
    sample = Sample(prompt="p", generated_audio=_WAV, audio_sample_rate=44100)

    assert await audiobox_module.audiobox_rm(Namespace(), [sample]) == [_sample_reward()]

    shipped, prompts = pool.score.await_args.args
    assert torch.equal(shipped[0].audio, _WAV)
    assert shipped[0].audio_sample_rate == 44100
    assert shipped[0].visual is None
    assert prompts == ["p"]
    assert sample.reward_max_queue_depth == {"audiobox": 2.0}


def test_audiobox_pool_refuses_samples_without_audio():
    pool = core_module.AsyncRewardActorPool.__new__(core_module.AsyncRewardActorPool)
    pool._requires_visual, pool._requires_audio, pool._name = False, True, "audiobox"

    with pytest.raises(ValueError, match="requires audio"):
        pool._only_required_fields(GeneratedMedia())


async def test_batched_async_rm_uses_audiobox_batch_fast_path(monkeypatch):
    audiobox_rm = AsyncMock(return_value=[_sample_reward(), _sample_reward()])
    monkeypatch.setattr(audiobox_module, "audiobox_rm", audiobox_rm)
    args = Namespace(
        custom_rm_path=None, rm_type="audiobox", reward_weights_by_stream_view={"visual": {"audiobox": 1.0}}
    )
    samples = [Sample(index=3), Sample(index=1)]

    s = _sample_reward()
    assert await batched_async_rm(args, samples) == [{"audiobox": s, "visual": s}, {"audiobox": s, "visual": s}]
    audiobox_rm.assert_awaited_once_with(args, samples)


async def test_batched_async_rm_preserves_order_for_mixed_reward_types(monkeypatch):
    monkeypatch.setattr(audiobox_module, "audiobox_rm", AsyncMock(return_value=[_sample_reward()]))
    from miles.rollout.rm_hub import hps as hps_module

    monkeypatch.setattr(hps_module, "hps_rm", AsyncMock(return_value=[10.0]))
    args = Namespace(custom_rm_path=None, rm_type=None, reward_weights_by_stream_view={"visual": {}})
    samples = [Sample(metadata={"rm_type": "audiobox"}), Sample(metadata={"rm_type": "hps"})]

    s = _sample_reward()
    assert await batched_async_rm(args, samples) == [{"audiobox": s, "visual": s}, {"hps": 10.0, "visual": 10.0}]


def test_audiobox_pool_defaults_to_hf_repo_when_checkpoint_path_is_none(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        audiobox_module.AsyncRewardActorPool, "__init__", lambda self, **kwargs: captured.update(kwargs)
    )
    pool = audiobox_module.AsyncAudioboxPool.__new__(audiobox_module.AsyncAudioboxPool)
    pool.__init__(
        Namespace(
            audiobox_checkpoint_path=None,
            audiobox_score_type="pq",
            audiobox_num_workers=1,
            audiobox_batch_size=8,
            audiobox_num_gpus_per_worker=1,
            audiobox_reward_colocate=False,
        )
    )
    assert captured["actor_kwargs"]["checkpoint_path"] is None
    assert captured["actor_kwargs"]["score_type"] == "pq"
    assert captured["actor_cls"].required_media == frozenset({"audio"})


def test_audiobox_scorer_returns_only_the_selected_axis():
    scorer = audiobox_module.AudioboxScorer.__new__(audiobox_module.AudioboxScorer)
    torch.nn.Module.__init__(scorer)
    scorer.device = torch.device("cpu")
    scorer.score_type = "pc"
    scorer.target_transform = {axis: SimpleNamespace(inverse=lambda preds: preds) for axis in audiobox_module._AXES}
    scorer.model = lambda batch: {
        "CE": torch.tensor([1.0, 2.0]),
        "CU": torch.tensor([3.0, 4.0]),
        "PC": torch.tensor([5.0, 6.0]),
        "PQ": torch.tensor([7.0, 8.0]),
    }
    media = [GeneratedMedia(audio=torch.ones(1, 16000), audio_sample_rate=16000) for _ in range(2)]

    assert scorer(media) == [5.0, 6.0]


def test_audiobox_scorer_art_paper_style_combines_denormalized_axes():
    """Each axis must be inverted with its own transform before forming (CE + CU + PQ - PC) / 40."""
    scorer = audiobox_module.AudioboxScorer.__new__(audiobox_module.AudioboxScorer)
    torch.nn.Module.__init__(scorer)
    scorer.device = torch.device("cpu")
    scorer.score_type = "art-paper-style"
    scales_by_axis = {"CE": (1.0, 2.0), "CU": (2.0, 3.0), "PC": (3.0, 4.0), "PQ": (4.0, 5.0)}
    scorer.target_transform = {
        axis: SimpleNamespace(inverse=lambda preds, m=mean, s=std: preds * s + m)
        for axis, (mean, std) in scales_by_axis.items()
    }
    scorer.model = lambda batch: {
        "CE": torch.tensor([1.0, 2.0]),  # -> [3.0, 5.0]
        "CU": torch.tensor([2.0, 1.0]),  # -> [8.0, 5.0]
        "PC": torch.tensor([1.0, 0.5]),  # -> [7.0, 5.0]
        "PQ": torch.tensor([2.0, 3.0]),  # -> [14.0, 19.0]
    }
    media = [GeneratedMedia(audio=torch.ones(1, 16000), audio_sample_rate=16000) for _ in range(2)]

    # (3 + 8 + 14 - 7) / 40 = 18 / 40 = 0.45; (5 + 5 + 19 - 5) / 40 = 24 / 40 = 0.60
    assert scorer(media) == pytest.approx([0.45, 0.60])


@pytest.mark.parametrize("score_type", ["unknown", "PQ", "ART-PAPER-STYLE"])
def test_audiobox_scorer_rejects_unknown_score_type_before_loading(score_type):
    """Invalid score types must fail immediately rather than after downloading and loading WavLM."""
    with pytest.raises(ValueError, match="Unknown --audiobox-score-type"):
        audiobox_module.AudioboxScorer(device="cpu", score_type=score_type)


def test_audiobox_score_type_parses_from_cli(monkeypatch):
    from miles.backends.fsdp_utils.arguments import load_fsdp_args
    from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args, set_default_diffusion_args

    base_argv = (
        "test --hf-checkpoint Lightricks/LTX-2.3 --diffusion-task t2v --prompt-data prompts.jsonl "
        "--rollout-batch-size 2 --n-samples-per-prompt 2 --global-batch-size 4 --num-rollout 1 "
        "--actor-num-gpus-per-node 2 --rollout-num-gpus 2 --rollout-num-gpus-per-engine 1 "
        "--micro-batch-size 1 --rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        "--diffusion-sde-type cps --diffusion-guidance-scale 1.0 "
        "--diffusion-model-family ltx_av --fsdp-supervised-streams visual,audio --rm-type audiobox"
    )
    for extra, expected in [("", "pq"), ("--audiobox-score-type art-paper-style", "art-paper-style")]:
        monkeypatch.setattr(sys, "argv", shlex.split(f"{base_argv} {extra}"))
        args = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
        set_default_diffusion_args(args)
        miles_validate_args(args)
        assert args.audiobox_score_type == expected
