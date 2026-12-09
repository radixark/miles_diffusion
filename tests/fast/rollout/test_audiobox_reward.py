"""AudioBox Aesthetics reward plumbing that does not need the checkpoint.

Mental model (one audio track scored by AudioBox):

    sample.generated_media (audio [C, L] at audio_sample_rate)
        -> audiobox_rm : one GeneratedMedia + prompt per sample to the pool
        -> AsyncRewardActorPool : requires audio, sends no video
        -> AudioboxRewardActor.score_batch -> AudioboxScorer : mono 16 kHz -> 10 s windows -> 4 heads
        -> reward is a dict {"pq", "pc", "ce", "cu", "overall"} per sample (--reward-key picks the scalar)

Covered: the actor returns one dict per sample (1); audiobox_rm ships media and prompts and records its
backlog (2); the pool refuses a sample without audio (3); batched_async_rm takes the audiobox fast path
(4) and preserves order for mixed rm_types (5); the pool defaults to the HF repo (6); the shared pool
passes dict rewards through (7).
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from unittest.mock import AsyncMock

import pytest
import torch

import miles.rollout.rm_hub.audiobox as audiobox_module
import miles.rollout.rm_hub.core as core_module
from miles.rollout.rm_hub import batched_async_rm
from miles.rollout.rm_hub.audiobox import AudioboxRewardActor
from miles.utils.types import GeneratedMedia, Sample

_WAV = torch.zeros(2, 16000)  # one second of two-channel silence


def _sample_reward() -> dict[str, float]:
    return {"pq": 7.0, "pc": 2.0, "ce": 5.0, "cu": 5.5, "overall": 19.5}


def test_audiobox_actor_returns_one_dict_per_sample():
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
    args = Namespace(custom_rm_path=None, rm_type="audiobox")
    samples = [Sample(index=3), Sample(index=1)]

    assert await batched_async_rm(args, samples) == [_sample_reward(), _sample_reward()]
    audiobox_rm.assert_awaited_once_with(args, samples)


async def test_batched_async_rm_preserves_order_for_mixed_reward_types(monkeypatch):
    monkeypatch.setattr(audiobox_module, "audiobox_rm", AsyncMock(return_value=[_sample_reward()]))
    from miles.rollout.rm_hub import hps as hps_module

    monkeypatch.setattr(hps_module, "hps_rm", AsyncMock(return_value=[10.0]))
    args = Namespace(custom_rm_path=None, rm_type=None)
    samples = [Sample(metadata={"rm_type": "audiobox"}), Sample(metadata={"rm_type": "hps"})]

    assert await batched_async_rm(args, samples) == [_sample_reward(), 10.0]


def test_audiobox_pool_defaults_to_hf_repo_when_checkpoint_path_is_none(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        audiobox_module.AsyncRewardActorPool, "__init__", lambda self, **kwargs: captured.update(kwargs)
    )
    pool = audiobox_module.AsyncAudioboxPool.__new__(audiobox_module.AsyncAudioboxPool)
    pool.__init__(
        Namespace(
            audiobox_checkpoint_path=None,
            audiobox_pq_weight=1.0,
            audiobox_pc_weight=1.0,
            audiobox_ce_weight=1.0,
            audiobox_cu_weight=1.0,
            audiobox_num_workers=1,
            audiobox_batch_size=8,
            audiobox_num_gpus_per_worker=1,
            audiobox_reward_colocate=False,
        )
    )
    assert captured["actor_kwargs"]["checkpoint_path"] is None
    assert captured["actor_cls"].required_media == frozenset({"audio"})


async def test_shared_pool_passes_dict_rewards_through(monkeypatch):
    """A dict reward keeps its components; --reward-key later picks one of them."""
    pool = core_module.AsyncRewardActorPool.__new__(core_module.AsyncRewardActorPool)
    pool._batch_size = 8
    pool._round_robin_index = 0
    pool._inflight = [0]
    pool._requires_visual, pool._requires_audio, pool._name = False, True, "fake"

    from types import SimpleNamespace

    actor = SimpleNamespace(score_batch=SimpleNamespace(remote=lambda outputs, prompts: None))
    pool._actors = [actor]
    monkeypatch.setattr(core_module, "ray", SimpleNamespace(get=lambda refs: [[_sample_reward(), _sample_reward()]]))
    pool._only_required_fields = lambda output: output
    media = [GeneratedMedia(audio=_WAV, audio_sample_rate=16000) for _ in range(2)]

    assert await pool.score(media, ["a", "b"]) == ([_sample_reward(), _sample_reward()], 0)
