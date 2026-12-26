"""Single RM registry, RewardSpec resolution, union routing into Sample.view_rewards, and per-view normalization.

    CLI flags (--rm-type, --reward-key, --eval-reward-key)
        │
        ▼
    resolve_reward_specs & resolve_eval_reward_specs ──► [1] test_resolve_reward_specs_and_validation
        │                                                    single / weighted / per-view / unknown view or RM rejected
        ▼
    requires_decoded_media ────────────────────────────► [2] test_requires_decoded_media_training_only
        │                                                    all-none skips decode; active scorer keeps decode
        ▼
    route_rewards ──► Sample.view_rewards & Sample.rm_scores (Sample.reward stays raw)
        ├── union deduplication & eval ────────────────► [3] test_union_routing_populates_view_rewards_and_rm_scores
        ├── rm_type=None metadata passthrough ─────────► [4] test_missing_rm_type_preserves_per_sample_metadata
        └── metadata.rm_type precedence guard ─────────► [5] test_metadata_rm_type_rejected_on_extended_rm_type
        │
        ▼
    compute_advantages_by_view & check_reward_nonzero_std & transpose_view_advantages_and_rewards
        └──────────────────────────────────────────────► [6] test_always_dict_advantages_filter_and_custom_post_process
        │
        ▼
    Rollout / eval logging & mixture RM
        ├── component & per-view stats ────────────────► [7] test_rollout_and_eval_logging_with_rm_scores_and_mixed_eval
        ├── custom dict RM + zero-std ─────────────────► [8] test_custom_dict_rm_populates_view_rewards_without_aliasing
        └── weighted_mixture_rm per-view keys ─────────► [9] test_weighted_mixture_rm_accepts_per_view_reward_keys
"""

from __future__ import annotations

import asyncio
from argparse import Namespace

import pytest
from tests.ci.ci_register import register_cpu_ci

from miles.ray.data_conversion_hub.streams import transpose_view_advantages_and_rewards
from miles.ray.rollout import (
    RolloutManager,
    _compute_zero_std_metrics,
    _log_eval_rollout_data,
    _log_rollout_reward_stats,
)
from miles.rollout.filter_hub.dynamic_sampling_filters import check_reward_nonzero_std
from miles.rollout.rm_hub import BUILTIN_RM_SPECS, BUILTIN_RM_TYPES, _resolve_rm_type
from miles.rollout.rm_hub.router import compute_advantages_by_view, route_rewards
from miles.rollout.rm_hub.spec import (
    RewardSpec,
    requires_decoded_media,
    resolve_eval_reward_specs,
    resolve_reward_specs,
)
from miles.utils.types import Sample

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])


def _args(**overrides) -> Namespace:
    base = dict(
        loss_type="policy_loss",
        primary_stream="visual",
        rm_type=None,
        custom_rm_path=None,
        reward_key=None,
        eval_reward_key=None,
        reward_specs={},
        eval_reward_specs=None,
        n_samples_per_prompt=2,
        advantage_estimator="grpo",
        grpo_std_normalization=True,
        globalize_reward_mean=False,
        globalize_reward_std=False,
        custom_eval_rollout_log_function_path=None,
        stream_filter_policy="any",
        num_steps_per_rollout=1,
        rollout_batch_size=2,
        global_batch_size=2,
    )
    base.update(overrides)
    return Namespace(**base)


def test_resolve_reward_specs_and_validation():
    """Catches drift between RM registries or silent acceptance of unknown views / unknown reward names."""
    assert BUILTIN_RM_TYPES == frozenset({"none", *BUILTIN_RM_SPECS})

    specs = resolve_reward_specs(
        _args(rm_type="visual=pickscore,audio=0.7*clap+0.3*audiobox", reward_key="audio=ce"),
        ("visual", "audio"),
    )
    assert specs["visual"] == RewardSpec(weights=(("pickscore", 1.0),), reward_key=None)
    assert specs["audio"] == RewardSpec(weights=(("clap", 0.7), ("audiobox", 0.3)), reward_key="ce")

    joint_specs = resolve_reward_specs(_args(rm_type="0.6*pickscore+0.4*clap"), ("joint",))
    assert joint_specs == {"joint": RewardSpec(weights=(("pickscore", 0.6), ("clap", 0.4)), reward_key=None)}

    with pytest.raises(ValueError, match="unknown stream view"):
        resolve_reward_specs(_args(rm_type="visual=pickscore,other=clap"), ("visual", "audio"))

    with pytest.raises(ValueError, match="missing reward assignment"):
        resolve_reward_specs(_args(rm_type="visual=pickscore"), ("visual", "audio"))

    with pytest.raises(ValueError, match="Unknown reward 'clip'"):
        resolve_reward_specs(_args(rm_type="clip"), ("visual",))


def test_requires_decoded_media_training_only():
    """Catches unnecessary VAE decode on all-none training runs or skipped decode when a scorer is active."""
    assert requires_decoded_media(_args(loss_type="dmd2", rm_type="none")) is False

    dmd2_scored_args = _args(loss_type="dmd2", rm_type="pickscore")
    dmd2_specs = resolve_reward_specs(dmd2_scored_args, ("visual",))
    assert requires_decoded_media(dmd2_scored_args) is True

    async def fake_rm(rm_args, sample_list, *, rm_type=None):
        return [2.0 for _ in sample_list]

    sample = Sample(prompt="p")
    assert asyncio.run(route_rewards(dmd2_scored_args, [sample], dmd2_specs, batched_rm_fn=fake_rm)) == [2.0]
    assert sample.view_rewards == {"visual": 2.0}

    assert requires_decoded_media(_args(rm_type="visual=pickscore,audio=none")) is True
    assert requires_decoded_media(_args(rm_type="visual=none,audio=none")) is False


def test_union_routing_populates_view_rewards_and_rm_scores():
    """Catches duplicate RM evaluations across views or missing Sample.view_rewards / Sample.rm_scores."""
    calls: list[str] = []

    async def fake_rm(rm_args, samples, *, rm_type=None):
        resolved = rm_type if rm_type is not None else rm_args.rm_type
        calls.append(resolved)
        if resolved == "pickscore":
            return [2.0 + 0.5 * i for i in range(len(samples))]
        if resolved == "clap":
            return [{"score": 1.0 + 0.2 * i} for i in range(len(samples))]
        raise AssertionError(f"unexpected rm_type={resolved}")

    args = _args(rm_type="visual=pickscore,audio=0.2*pickscore+0.8*clap", reward_key="audio=score")
    specs = resolve_reward_specs(args, ("visual", "audio"))
    samples = [Sample(prompt="p0"), Sample(prompt="p1")]

    routed = asyncio.run(route_rewards(args, samples, specs, batched_rm_fn=fake_rm))
    assert calls == ["pickscore", "clap"]
    assert samples[0].view_rewards == {"visual": pytest.approx(2.0), "audio": pytest.approx(0.2 * 2.0 + 0.8 * 1.0)}
    assert samples[1].view_rewards == {"visual": pytest.approx(2.5), "audio": pytest.approx(0.2 * 2.5 + 0.8 * 1.2)}
    assert samples[0].rm_scores == {"pickscore": 2.0}
    assert routed[0] == samples[0].view_rewards

    calls.clear()
    eval_args = _args(loss_type="dmd2", rm_type="0.5*pickscore+0.5*clap", eval_reward_key="score")
    eval_args.eval_reward_specs = resolve_eval_reward_specs(eval_args)
    eval_scores = asyncio.run(route_rewards(eval_args, samples, evaluation=True, batched_rm_fn=fake_rm))
    assert calls == ["pickscore", "clap"]
    assert eval_scores == pytest.approx([1.5, 1.85])


def test_missing_rm_type_preserves_per_sample_metadata():
    """Catches silent zeroing or skipped decode when --rm-type is unset and samples rely on metadata.rm_type."""
    seen: list[str | None] = []

    async def fake_rm(rm_args, samples, *, rm_type=None):
        seen.append(rm_type if rm_type is not None else rm_args.rm_type)
        return [1.5 for _ in samples]

    args = _args(rm_type=None)
    specs = resolve_reward_specs(args, ("visual",))
    assert requires_decoded_media(args) is True
    samples = [Sample(prompt="p", metadata={"rm_type": "hps"})]
    assert asyncio.run(route_rewards(args, samples, specs, batched_rm_fn=fake_rm)) == [1.5]
    assert seen == [None]
    assert samples[0].view_rewards == {"visual": 1.5}


def test_metadata_rm_type_rejected_on_extended_rm_type():
    """Catches silent ignoring of per-sample metadata.rm_type when --rm-type uses weighted or per-view syntax."""
    calls: list[str] = []

    async def fake_rm(rm_args, samples, *, rm_type=None):
        resolved = [_resolve_rm_type(rm_args, sample, rm_type=rm_type) for sample in samples]
        calls.extend(resolved)
        return [1.0 for _ in resolved]

    sample_with_meta = Sample(prompt="p0", metadata={"rm_type": "hps"})
    weighted_args = _args(rm_type="0.6*pickscore+0.4*clap")
    weighted_specs = resolve_reward_specs(weighted_args, ("visual",))
    with pytest.raises(ValueError, match="metadata.rm_type='hps' cannot override weighted or per-view"):
        asyncio.run(route_rewards(weighted_args, [sample_with_meta], weighted_specs, batched_rm_fn=fake_rm))

    scalar_args = _args(rm_type="pickscore")
    scalar_specs = resolve_reward_specs(scalar_args, ("visual",))
    assert asyncio.run(route_rewards(scalar_args, [sample_with_meta], scalar_specs, batched_rm_fn=fake_rm)) == [1.0]
    assert calls == ["hps"]


def test_always_dict_advantages_filter_and_custom_post_process():
    """Catches accidental len==1 scalar folding in compute_advantages_by_view, custom post-process, or transpose."""
    specs = {
        "visual": RewardSpec(weights=(("pickscore", 1.0),)),
        "audio": RewardSpec(weights=(("clap", 1.0),)),
    }
    args = _args(reward_specs=specs)
    samples = [
        Sample(prompt="p", view_rewards={"visual": 1.0, "audio": 0.5}),
        Sample(prompt="p", view_rewards={"visual": 3.0, "audio": 0.5}),
    ]
    assert check_reward_nonzero_std(args, samples).keep is True

    rewards_by_view, advantages_by_view = compute_advantages_by_view(args, samples)
    assert rewards_by_view == {"visual": [1.0, 3.0], "audio": [0.5, 0.5]}
    assert advantages_by_view["visual"][0] < 0.0 < advantages_by_view["visual"][1]
    assert advantages_by_view["audio"] == pytest.approx([0.0, 0.0])

    single_args = _args(reward_specs={"joint": RewardSpec(reward_key="weighted")})
    single_samples = [
        Sample(prompt="p", view_rewards={"joint": 0.5}),
        Sample(prompt="p", view_rewards={"joint": 0.5}),
    ]
    single_rewards, single_advantages = compute_advantages_by_view(single_args, single_samples)
    assert single_rewards == {"joint": [0.5, 0.5]}
    assert single_advantages == {"joint": [0.0, 0.0]}
    tied_out = check_reward_nonzero_std(single_args, single_samples)
    assert tied_out.keep is False and tied_out.reason == "zero_std_0.5"

    custom_mgr = Namespace(
        args=single_args,
        custom_reward_post_process_func=lambda a, s: ({"joint": [0.2, 0.8]}, {"joint": [-0.5, 0.5]}),
    )
    raw_cls = RolloutManager.__ray_metadata__.modified_class
    assert raw_cls._post_process_rewards(custom_mgr, single_samples) == (
        {"joint": [0.2, 0.8]},
        {"joint": [-0.5, 0.5]},
    )

    adv_dicts, rew_dicts = transpose_view_advantages_and_rewards(
        2, "joint", {"joint": [-1.0, 1.0]}, {"joint": [0.2, 0.9]}
    )
    assert adv_dicts == [{"joint": -1.0}, {"joint": 1.0}]
    assert rew_dicts == [{"joint": 0.2}, {"joint": 0.9}]


def test_rollout_and_eval_logging_with_rm_scores_and_mixed_eval(monkeypatch):
    """Catches missing per-RM raw_mean observability or crashes on mixed scalar/dict eval datasets."""
    from miles.ray import rollout as rollout_mod

    logged: dict = {}
    monkeypatch.setattr(rollout_mod.tracking_utils, "log", lambda args, d, step_key: logged.update(d))

    samples = [
        Sample(prompt="p0", reward=1.6, view_rewards={"visual": 1.6}, rm_scores={"pickscore": 2.0, "clap": 1.0}),
        Sample(prompt="p1", reward=2.4, view_rewards={"visual": 2.4}, rm_scores={"pickscore": 3.0, "clap": 1.5}),
    ]
    _log_rollout_reward_stats(
        _args(),
        rollout_id=0,
        samples=samples,
        rewards_by_view={"visual": [1.6, 2.4]},
        advantages_by_view={"visual": [-0.7, 0.7]},
    )
    assert logged["rollout/reward/pickscore_raw_mean"] == pytest.approx(2.5)
    assert logged["rollout/reward/clap_raw_mean"] == pytest.approx(1.25)
    assert logged["rollout/reward/raw_mean"] == pytest.approx(2.0)

    for rows in ([{"visual": 2.0, "audio": 4.0}, 6.0], [6.0, {"visual": 2.0, "audio": 4.0}]):
        logged.clear()
        out = _log_eval_rollout_data(0, _args(), {"mixed": {"rewards": rows}})
        assert out["eval/mixed"] == 6.0
        assert out["eval/mixed/visual"] == 2.0
        assert out["eval/mixed/audio"] == 4.0


def test_custom_dict_rm_populates_view_rewards_without_aliasing():
    """Catches aliasing between raw custom RM dict keys and view names in Sample.view_rewards."""

    async def fake_custom_rm(rm_args, samples):
        return [
            {"visual": 0.1, "k1": 1.0, "k2": 0.5},
            {"visual": 0.1, "k1": 1.0, "k2": 0.9},
        ]

    args = _args(custom_rm_path="pkg.rm", reward_key="visual=k1,audio=k2")
    specs = resolve_reward_specs(args, ("visual", "audio"))
    args.reward_specs = specs
    samples = [Sample(prompt="p", group_index=0), Sample(prompt="p", group_index=0)]

    raw_out = asyncio.run(route_rewards(args, samples, specs, batched_rm_fn=fake_custom_rm))
    for sample, raw in zip(samples, raw_out, strict=True):
        sample.reward = raw

    assert samples[0].reward == {"visual": 0.1, "k1": 1.0, "k2": 0.5}
    assert samples[0].view_rewards == {"visual": 1.0, "audio": 0.5}
    assert samples[1].view_rewards == {"visual": 1.0, "audio": 0.9}
    assert _compute_zero_std_metrics(args, samples) == {"zero_std/visual/count_1.0": 1}


def test_weighted_mixture_rm_accepts_per_view_reward_keys(monkeypatch):
    """Catches rejection of valid per-view --reward-key strings or acceptance of unknown keys in weighted_mixture_rm."""
    from miles.rollout.rm_hub import weighted_mixture_rm as wmr

    async def fake_pickscore(args, samples):
        return [2.0 for _ in samples]

    async def fake_clap(args, samples):
        return [4.0 for _ in samples]

    monkeypatch.setitem(wmr._REWARDS, "pickscore", fake_pickscore)
    monkeypatch.setitem(wmr._REWARDS, "clap", fake_clap)

    args = Namespace(custom_rm_args="pickscore=0.6,clap=0.4", reward_key="visual=pickscore,audio=clap")
    out = asyncio.run(wmr.weighted_mixture_rm(args, [Sample(prompt="p")]))
    assert out == [{"pickscore": 2.0, "clap": 4.0, "weighted": pytest.approx(2.8)}]

    bad_args = Namespace(custom_rm_args="pickscore=0.6,clap=0.4", reward_key="visual=pickscore,audio=missing")
    with pytest.raises(ValueError, match="weighted_mixture_rm returns a dict"):
        asyncio.run(wmr.weighted_mixture_rm(bad_args, [Sample(prompt="p")]))
