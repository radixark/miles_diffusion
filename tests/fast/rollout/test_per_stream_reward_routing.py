"""Single RM registry, RewardSpec linear-combination parsing, and two-step union reward routing.

    CLI flags (--rm-type, --reward-key, --eval-reward-key)
        │
        ▼
    resolve_reward_specs ──────────────────────────────► [1] test_resolve_reward_specs_real_weights_subkeys_and_validation
        │                                                    w in R (+ / - / 0.0 / sci), rm:key, sft empty, unknown rejected
        ▼
    requires_decoded_media ────────────────────────────► [2] test_requires_decoded_media_training_only
        │                                                    all-none skips decode; active / 0-weight monitor keeps decode
        ▼
    route_rewards (Step 1: RM union -> sample.reward; Step 2: linear comb -> sample.view_rewards)
        ├── union dedup, 0/neg weights, rm:key, eval ──► [3] test_two_step_union_scoring_and_linear_combination
        ├── per-sample metadata.rm_type batching ──────► [4] test_per_sample_metadata_rm_type_batches_by_rm_and_rejects_extended
        └── custom multi-metric dict linear comb ──────► [5] test_custom_rm_dict_supports_per_view_linear_combination
        │
        ▼
    compute_advantages_by_view & filter & logging
        ├── always-dict advantages + custom hook ──────► [6] test_always_dict_advantages_filter_and_custom_post_process
        ├── component & eval logging from sample.reward► [7] test_rollout_and_eval_component_logging_from_sample_reward
        └── weighted_mixture_rm per-view keys ─────────► [8] test_weighted_mixture_rm_accepts_per_view_reward_keys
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
from miles.rollout.rm_hub import BUILTIN_RM_SPECS, BUILTIN_RM_TYPES
from miles.rollout.rm_hub.router import compute_advantages_by_view, route_rewards
from miles.rollout.rm_hub.spec import RewardSpec, requires_decoded_media, resolve_reward_specs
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


def test_resolve_reward_specs_real_weights_subkeys_and_validation():
    """Catches rejection of 0/negative weights or rm:key subkeys, or silent acceptance of unknown views/RMs."""
    assert BUILTIN_RM_TYPES == frozenset({"none", *BUILTIN_RM_SPECS})

    specs = resolve_reward_specs(
        _args(rm_type="visual=1.0*pickscore-0.25*ocr+0.0*hps,audio=1e-1*audiobox:ce+9e-1*audiobox:pq"),
        ("visual", "audio"),
    )
    assert specs["visual"] == RewardSpec(weights=(("pickscore", 1.0), ("ocr", -0.25), ("hps", 0.0)))
    assert specs["audio"] == RewardSpec(weights=(("audiobox:ce", 0.1), ("audiobox:pq", 0.9)))

    assert resolve_reward_specs(_args(loss_type="sft_loss", rm_type="pickscore"), ("visual",)) == {
        "visual": RewardSpec()
    }

    with pytest.raises(ValueError, match="unknown stream view"):
        resolve_reward_specs(_args(rm_type="visual=pickscore,other=clap"), ("visual", "audio"))
    with pytest.raises(ValueError, match="missing reward assignment"):
        resolve_reward_specs(_args(rm_type="visual=pickscore"), ("visual", "audio"))
    with pytest.raises(ValueError, match="Unknown reward 'clip'"):
        resolve_reward_specs(_args(rm_type="clip"), ("visual",))
    with pytest.raises(ValueError, match="Reward weight must be finite"):
        resolve_reward_specs(_args(rm_type="inf*pickscore"), ("visual",))


def test_requires_decoded_media_training_only():
    """Catches unnecessary VAE decode on all-none runs or skipped decode when an active/monitor scorer runs."""
    assert requires_decoded_media(_args(loss_type="dmd2", rm_type="none")) is False
    assert requires_decoded_media(_args(rm_type="visual=none,audio=none")) is False
    assert requires_decoded_media(_args(rm_type="none+0.0*hps")) is True
    assert requires_decoded_media(_args(loss_type="dmd2", rm_type="pickscore")) is True


def test_two_step_union_scoring_and_linear_combination():
    """Catches duplicate RM calls, view values leaking into sample.reward, or wrong 0/negative/subkey linear sums."""
    calls: list[str] = []

    async def fake_rm(rm_args, samples, *, rm_type=None):
        calls.append(rm_type)
        scores = {
            "pickscore": [2.0, 3.0],
            "ocr": [0.4, 0.8],
            "audiobox": [{"ce": 4.0, "pq": 6.0}, {"ce": 5.0, "pq": 7.0}],
            "hps": [0.3, 0.5],
        }
        return scores[rm_type][: len(samples)]

    args = _args(rm_type="visual=1.0*pickscore-0.5*ocr+0.0*hps,audio=0.25*pickscore+0.5*audiobox:ce+0.25*audiobox:pq")
    args.reward_specs = resolve_reward_specs(args, ("visual", "audio"))
    samples = [Sample(prompt="p0"), Sample(prompt="p1")]
    assert "rm_scores" not in Sample.__dataclass_fields__

    raw_rewards = asyncio.run(route_rewards(args, samples, batched_rm_fn=fake_rm))
    for sample, raw in zip(samples, raw_rewards, strict=True):
        sample.reward = raw

    assert calls == ["pickscore", "ocr", "hps", "audiobox"]
    assert samples[0].reward == {"pickscore": 2.0, "ocr": 0.4, "hps": 0.3, "audiobox": {"ce": 4.0, "pq": 6.0}}
    assert samples[0].view_rewards == {
        "visual": pytest.approx(2.0 - 0.5 * 0.4),
        "audio": pytest.approx(0.25 * 2.0 + 0.5 * 4.0 + 0.25 * 6.0),
    }

    calls.clear()
    eval_args = _args(loss_type="dmd2", rm_type="0.5*pickscore+0.5*audiobox:ce")
    eval_samples = [Sample(prompt="e0"), Sample(prompt="e1")]
    eval_raw = asyncio.run(route_rewards(eval_args, eval_samples, evaluation=True, batched_rm_fn=fake_rm))
    assert calls == ["pickscore", "audiobox"]
    assert eval_raw[0] == {"pickscore": 2.0, "audiobox": {"ce": 4.0, "pq": 6.0}}
    assert eval_samples[0].view_rewards == {"visual": pytest.approx(3.0)}


def test_per_sample_metadata_rm_type_batches_by_rm_and_rejects_extended():
    """Catches broken metadata.rm_type routing on scalar/unset --rm-type or silent override on extended --rm-type."""
    seen: list[tuple[str | None, list[str]]] = []

    async def fake_rm(rm_args, samples, *, rm_type=None):
        seen.append((rm_type, [s.prompt for s in samples]))
        return [1.0 if rm_type == "pickscore" else 2.5 for _ in samples]

    scalar_args = _args(rm_type="pickscore")
    scalar_args.reward_specs = resolve_reward_specs(scalar_args, ("visual",))
    mixed = [
        Sample(prompt="p0"),
        Sample(prompt="p1", metadata={"rm_type": "hps"}),
        Sample(prompt="p2"),
    ]
    raw_out = asyncio.run(route_rewards(scalar_args, mixed, batched_rm_fn=fake_rm))
    assert seen == [("pickscore", ["p0", "p2"]), ("hps", ["p1"])]
    assert raw_out == [1.0, 2.5, 1.0]
    assert [s.view_rewards["visual"] for s in mixed] == [1.0, 2.5, 1.0]

    ext_args = _args(rm_type="0.6*pickscore+0.4*hps")
    ext_args.reward_specs = resolve_reward_specs(ext_args, ("visual",))
    with pytest.raises(ValueError, match="metadata.rm_type='hps' cannot override extended"):
        asyncio.run(route_rewards(ext_args, mixed, batched_rm_fn=fake_rm))


def test_custom_rm_dict_supports_per_view_linear_combination():
    """Catches custom multi-metric RMs being blocked from per-view --rm-type weighting or aliasing raw keys."""

    async def fake_custom_rm(rm_args, samples):
        return [
            {"visual": 0.1, "aes": 2.0, "ocr": 0.5, "sync": 0.4},
            {"visual": 0.1, "aes": 2.0, "ocr": 0.5, "sync": 0.9},
        ]

    args = _args(custom_rm_path="pkg.rm", rm_type="visual=1.0*aes-0.4*ocr,audio=sync")
    args.reward_specs = resolve_reward_specs(args, ("visual", "audio"))
    samples = [Sample(prompt="p", group_index=0), Sample(prompt="p", group_index=0)]

    raw_out = asyncio.run(route_rewards(args, samples, batched_rm_fn=fake_custom_rm))
    for sample, raw in zip(samples, raw_out, strict=True):
        sample.reward = raw

    assert samples[0].reward == {"visual": 0.1, "aes": 2.0, "ocr": 0.5, "sync": 0.4}
    assert samples[0].view_rewards == {"visual": pytest.approx(1.8), "audio": pytest.approx(0.4)}
    assert samples[1].view_rewards == {"visual": pytest.approx(1.8), "audio": pytest.approx(0.9)}
    assert _compute_zero_std_metrics(args, samples) == {"zero_std/visual/count_1.8": 1}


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


def test_rollout_and_eval_component_logging_from_sample_reward(monkeypatch):
    """Catches missing per-RM / subkey component panels from dict sample.reward on train and eval."""
    from miles.ray import rollout as rollout_mod

    logged: dict = {}
    monkeypatch.setattr(rollout_mod.tracking_utils, "log", lambda args, d, step_key: logged.update(d))

    samples = [
        Sample(prompt="p0", reward={"pickscore": 2.0, "audiobox": {"ce": 4.0}}, view_rewards={"visual": 1.6}),
        Sample(prompt="p1", reward={"pickscore": 3.0, "audiobox": {"ce": 6.0}}, view_rewards={"visual": 2.4}),
    ]
    _log_rollout_reward_stats(
        _args(),
        rollout_id=0,
        samples=samples,
        rewards_by_view={"visual": [1.6, 2.4]},
        advantages_by_view={"visual": [-0.7, 0.7]},
    )
    assert logged["rollout/reward/pickscore_mean"] == pytest.approx(2.5)
    assert logged["rollout/reward/audiobox:ce_mean"] == pytest.approx(5.0)
    assert logged["rollout/reward/raw_mean"] == pytest.approx(2.0)

    logged.clear()
    out = _log_eval_rollout_data(0, _args(), {"ds": {"rewards": [1.6, 2.4], "samples": samples}})
    assert out["eval/ds"] == pytest.approx(2.0)
    assert out["eval/ds/pickscore"] == pytest.approx(2.5)
    assert out["eval/ds/audiobox:ce"] == pytest.approx(5.0)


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
