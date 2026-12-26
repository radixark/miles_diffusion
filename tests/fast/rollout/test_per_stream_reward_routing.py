"""Single RM registry, per-stream-view reward weight parsing, and `batched_async_rm` union routing.

    CLI flags (--rm-type)
        │
        ▼
    resolve_reward_weights_by_stream_view ─────────────► [1] test_resolve_reward_weights_real_weights_and_validation
        │                                                    w in R (+ / - / 0.0 / sci), eval_reward_key, unknown rejected
        ▼
    requires_decoded_media ────────────────────────────► [2] test_requires_decoded_media_training_only
        │                                                    all-none skips decode; active / 0-weight monitor keeps decode
        ▼
    batched_async_rm -> sample.reward (scalar for plain single RM; flat dict of raw RMs + per-view entries otherwise)
        ├── union dedup, 0/neg weights, eval key ──────► [3] test_batched_async_rm_union_scoring_and_linear_combination
        ├── per-sample metadata.rm_type batching ──────► [4] test_per_sample_metadata_rm_type_batches_by_rm_and_rejects_extended
        └── custom RM replaces --rm-type dispatch ─────► [5] test_custom_rm_replaces_rm_type_and_supports_per_view_dicts
        │
        ▼
    RolloutManager._post_process_rewards & filter & logging
        ├── always-dict normalization + custom hook ───► [6] test_always_dict_normalization_filter_and_custom_post_process
        └── component & eval logging from sample.reward► [7] test_rollout_and_eval_component_logging_from_sample_reward
"""

from __future__ import annotations

import asyncio
from argparse import Namespace

import pytest
from tests.ci.ci_register import register_cpu_ci

from miles.ray.data_conversion_hub.streams import transpose_stream_view_rewards
from miles.ray.rollout import (
    RolloutManager,
    _compute_zero_std_metrics,
    _log_eval_rollout_data,
    _log_rollout_reward_stats,
)
from miles.rollout import rm_hub
from miles.rollout.filter_hub.dynamic_sampling_filters import check_reward_nonzero_std
from miles.rollout.rm_hub import (
    BUILTIN_RM_TYPES,
    BUILTIN_RMS,
    batched_async_rm,
    requires_decoded_media,
    resolve_reward_weights_by_stream_view,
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
        eval_datasets=(),
        reward_weights_by_stream_view={},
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
    ns = Namespace(**base)
    if not ns.reward_weights_by_stream_view and ns.rm_type and "=" not in ns.rm_type and ns.loss_type != "sft_loss":
        ns.reward_weights_by_stream_view = resolve_reward_weights_by_stream_view(ns, (ns.primary_stream,))
    return ns


def test_resolve_reward_weights_real_weights_and_validation():
    """Catches rejection of 0/negative weights or valid --eval-reward-key, or silent acceptance of invalid flags."""
    assert BUILTIN_RM_TYPES == frozenset({"none", *BUILTIN_RMS})
    assert "stream_view_rewards" not in Sample.__dataclass_fields__

    weights_by_view = resolve_reward_weights_by_stream_view(
        _args(rm_type="visual=1.0*pickscore-0.25*ocr+0.0*hps,audio=1e-1*clap+9e-1*audiobox", eval_reward_key="audio"),
        ("visual", "audio"),
    )
    assert weights_by_view["visual"] == {"pickscore": 1.0, "ocr": -0.25, "hps": 0.0}
    assert weights_by_view["audio"] == {"clap": 0.1, "audiobox": 0.9}

    assert resolve_reward_weights_by_stream_view(_args(loss_type="sft_loss", rm_type="pickscore"), ("visual",)) == {
        "visual": {}
    }

    with pytest.raises(ValueError, match="unknown stream view"):
        resolve_reward_weights_by_stream_view(_args(rm_type="visual=pickscore,other=clap"), ("visual", "audio"))
    with pytest.raises(ValueError, match="missing reward assignment"):
        resolve_reward_weights_by_stream_view(_args(rm_type="visual=pickscore"), ("visual", "audio"))
    with pytest.raises(ValueError, match="require explicit per-view"):
        resolve_reward_weights_by_stream_view(_args(rm_type="pickscore"), ("visual", "audio"))
    with pytest.raises(ValueError, match="Empty entry in --rm-type"):
        resolve_reward_weights_by_stream_view(_args(rm_type="visual=pickscore,"), ("visual",))
    with pytest.raises(ValueError, match="Unknown reward 'clip'"):
        resolve_reward_weights_by_stream_view(_args(rm_type="clip"), ("visual",))
    with pytest.raises(ValueError, match="Malformed reward expression"):
        resolve_reward_weights_by_stream_view(_args(rm_type="audiobox:ce"), ("visual",))
    with pytest.raises(ValueError, match="Reward weight must be finite"):
        resolve_reward_weights_by_stream_view(_args(rm_type="inf*pickscore"), ("visual",))

    with pytest.raises(
        ValueError, match="--reward-key='weighted' is only valid with a dict-returning --custom-rm-path"
    ):
        resolve_reward_weights_by_stream_view(_args(rm_type="pickscore", reward_key="weighted"), ("visual",))
    with pytest.raises(ValueError, match="--eval-reward-key='weighted' requires a dict-valued reward"):
        resolve_reward_weights_by_stream_view(_args(rm_type="pickscore", eval_reward_key="weighted"), ("visual",))
    with pytest.raises(ValueError, match="--eval-reward-key='unknown' not in active stream views"):
        resolve_reward_weights_by_stream_view(
            _args(rm_type="0.5*pickscore+0.5*clap", eval_reward_key="unknown"), ("visual",)
        )
    with pytest.raises(ValueError, match="selects one scalar across all views"):
        resolve_reward_weights_by_stream_view(
            _args(custom_rm_path="pkg.rm", reward_key="weighted"), ("visual", "audio")
        )
    with pytest.raises(ValueError, match="Eval dataset 'gen' sets rm_type='geneval'"):
        resolve_reward_weights_by_stream_view(
            _args(
                rm_type="0.5*pickscore+0.5*hps",
                eval_datasets=[Namespace(name="gen", rm_type="geneval", metadata_overrides={})],
            ),
            ("visual",),
        )
    with pytest.raises(ValueError, match="is ignored when --custom-rm-path"):
        resolve_reward_weights_by_stream_view(
            _args(
                custom_rm_path="pkg.rm",
                eval_datasets=[Namespace(name="gen", rm_type="geneval", metadata_overrides={})],
            ),
            ("visual",),
        )


def test_requires_decoded_media_training_only():
    """Catches unnecessary VAE decode on all-none runs or skipped decode when an active/monitor scorer runs."""
    none_multi = _args(rm_type="visual=none,audio=none")
    none_multi.reward_weights_by_stream_view = resolve_reward_weights_by_stream_view(none_multi, ("visual", "audio"))
    assert requires_decoded_media(_args(loss_type="dmd2", rm_type="none")) is False
    assert requires_decoded_media(none_multi) is False
    assert requires_decoded_media(_args(rm_type="none+0.0*hps")) is True
    assert requires_decoded_media(_args(loss_type="dmd2", rm_type="pickscore")) is True


def test_batched_async_rm_union_scoring_and_linear_combination(monkeypatch):
    """Catches duplicate RM calls, missing monitor entries in sample.reward, or wrong 0/negative sums."""
    calls: list[str] = []
    scores = {
        "pickscore": [2.0, 3.0],
        "ocr": [0.4, 0.8],
        "clap": [4.0, 5.0],
        "audiobox": [6.0, 7.0],
        "hps": [0.3, 0.5],
    }

    def fake_load_builtin_rm(rm_type: str):
        async def scorer(rm_args, samples):
            calls.append(rm_type)
            return scores[rm_type][: len(samples)]

        return scorer

    monkeypatch.setattr(rm_hub, "load_builtin_rm", fake_load_builtin_rm)

    args = _args(rm_type="visual=1.0*pickscore-0.5*ocr+0.0*hps,audio=0.25*pickscore+0.5*clap+0.25*audiobox")
    args.reward_weights_by_stream_view = resolve_reward_weights_by_stream_view(args, ("visual", "audio"))
    samples = [Sample(prompt="p0"), Sample(prompt="p1")]

    routed = asyncio.run(batched_async_rm(args, samples))
    for sample, reward in zip(samples, routed, strict=True):
        sample.reward = reward

    assert calls == ["pickscore", "ocr", "hps", "clap", "audiobox"]
    assert samples[0].reward == {
        "pickscore": 2.0,
        "ocr": 0.4,
        "hps": 0.3,
        "clap": 4.0,
        "audiobox": 6.0,
        "visual": pytest.approx(2.0 - 0.5 * 0.4),
        "audio": pytest.approx(0.25 * 2.0 + 0.5 * 4.0 + 0.25 * 6.0),
    }
    assert samples[0].get_reward_value(args, "visual") == pytest.approx(1.8)
    assert samples[0].get_reward_value(args, "audio") == pytest.approx(4.0)

    calls.clear()
    eval_args = _args(loss_type="dmd2", rm_type="0.5*pickscore+0.5*audiobox", eval_reward_key="audiobox")
    eval_samples = [Sample(prompt="e0"), Sample(prompt="e1")]
    eval_routed = asyncio.run(batched_async_rm(eval_args, eval_samples))
    for sample, reward in zip(eval_samples, eval_routed, strict=True):
        sample.reward = reward
    assert calls == ["pickscore", "audiobox"]
    assert eval_samples[0].reward == {
        "pickscore": 2.0,
        "audiobox": 6.0,
        "visual": pytest.approx(4.0),
    }
    assert eval_samples[0].get_reward_value(eval_args, "visual", evaluation=True) == pytest.approx(6.0)


def test_per_sample_metadata_rm_type_batches_by_rm_and_rejects_extended(monkeypatch):
    """Catches broken metadata.rm_type routing on scalar/unset --rm-type or silent override on extended --rm-type."""
    seen: list[tuple[str, list[str]]] = []

    def fake_load_builtin_rm(rm_type: str):
        async def scorer(rm_args, samples):
            seen.append((rm_type, [s.prompt for s in samples]))
            return [1.0 if rm_type == "pickscore" else 2.5 for _ in samples]

        return scorer

    monkeypatch.setattr(rm_hub, "load_builtin_rm", fake_load_builtin_rm)

    scalar_args = _args(rm_type="pickscore")
    scalar_args.reward_weights_by_stream_view = resolve_reward_weights_by_stream_view(scalar_args, ("visual",))
    mixed = [
        Sample(prompt="p0"),
        Sample(prompt="p1", metadata={"rm_type": "hps"}),
        Sample(prompt="p2"),
    ]
    raw_out = asyncio.run(batched_async_rm(scalar_args, mixed))
    for sample, reward in zip(mixed, raw_out, strict=True):
        sample.reward = reward
    assert seen == [("pickscore", ["p0", "p2"]), ("hps", ["p1"])]
    assert raw_out == [1.0, 2.5, 1.0]
    assert [s.get_reward_value(scalar_args, "visual") for s in mixed] == [1.0, 2.5, 1.0]

    ext_args = _args(rm_type="0.6*pickscore+0.4*hps")
    ext_args.reward_weights_by_stream_view = resolve_reward_weights_by_stream_view(ext_args, ("visual",))
    with pytest.raises(ValueError, match="metadata.rm_type='hps' cannot override"):
        asyncio.run(batched_async_rm(ext_args, mixed))


def test_custom_rm_replaces_rm_type_and_supports_per_view_dicts(monkeypatch):
    """Catches --custom-rm-path failing to override --rm-type or silent ignore of --reward-key on scalar rewards."""

    async def fake_custom_rm(rm_args, samples):
        return [
            {"aes": 2.0, "ocr": 0.5, "sync": 0.4, "visual": 1.8, "audio": 0.4},
            {"aes": 2.0, "ocr": 0.5, "sync": 0.9, "visual": 1.8, "audio": 0.9},
        ]

    monkeypatch.setattr(rm_hub, "load_function", lambda path: fake_custom_rm)

    args = _args(custom_rm_path="pkg.rm", rm_type="0.5*pickscore+0.5*clap")
    args.reward_weights_by_stream_view = resolve_reward_weights_by_stream_view(args, ("visual", "audio"))
    samples = [Sample(prompt="p", group_index=0), Sample(prompt="p", group_index=0)]

    routed = asyncio.run(batched_async_rm(args, samples))
    for sample, reward in zip(samples, routed, strict=True):
        sample.reward = reward

    assert samples[0].reward == {"aes": 2.0, "ocr": 0.5, "sync": 0.4, "visual": 1.8, "audio": 0.4}
    assert _compute_zero_std_metrics(args, samples) == {"zero_std/visual/count_1.8": 1}
    eval_key_args = _args(
        custom_rm_path="pkg.rm",
        eval_reward_key="aes",
        reward_weights_by_stream_view={"visual": {}, "audio": {}},
    )
    assert _compute_zero_std_metrics(eval_key_args, samples, evaluation=True) == {"zero_std/count_2.0": 1}

    scalar_multi = Sample(prompt="p", reward=0.75)
    with pytest.raises(TypeError, match="Expected dict sample.reward keyed by active stream views"):
        scalar_multi.get_reward_value(_args(reward_weights_by_stream_view={"visual": {}, "audio": {}}), "visual")

    async def scalar_custom_rm(rm_args, batch):
        return [0.75 for _ in batch]

    monkeypatch.setattr(rm_hub, "load_function", lambda path: scalar_custom_rm)
    for inherited_rm in ("none", "ocr", "0.5*pickscore+0.5*clap"):
        plain_custom = _args(custom_rm_path="pkg.scalar_rm", rm_type=inherited_rm)
        assert asyncio.run(batched_async_rm(plain_custom, [Sample(prompt="p")])) == [0.75]

    scalar_sample = Sample(prompt="p", reward=0.75)
    with pytest.raises(TypeError, match="Expected dict sample.reward for reward key 'weighted'"):
        scalar_sample.get_reward_value(_args(custom_rm_path="pkg.scalar_rm", reward_key="weighted"), "visual")


def test_always_dict_normalization_filter_and_custom_post_process():
    """Catches accidental len==1 scalar folding in _post_process_rewards, custom post-process, or transpose."""
    raw_cls = RolloutManager.__ray_metadata__.modified_class
    weights_by_view = {"visual": {"pickscore": 1.0}, "audio": {"clap": 1.0}}
    args = _args(reward_weights_by_stream_view=weights_by_view)
    samples = [
        Sample(prompt="p", reward={"pickscore": 1.0, "clap": 0.5, "visual": 1.0, "audio": 0.5}),
        Sample(prompt="p", reward={"pickscore": 3.0, "clap": 0.5, "visual": 3.0, "audio": 0.5}),
    ]
    assert check_reward_nonzero_std(args, samples).keep is True

    raw_rewards, rewards = raw_cls._post_process_rewards(
        Namespace(args=args, custom_reward_post_process_func=None), samples
    )
    assert raw_rewards == {"visual": [1.0, 3.0], "audio": [0.5, 0.5]}
    assert rewards["visual"][0] < 0.0 < rewards["visual"][1]
    assert rewards["audio"] == pytest.approx([0.0, 0.0])

    single_args = _args(reward_weights_by_stream_view={"joint": {}})
    single_samples = [
        Sample(prompt="p", reward={"joint": 0.5}),
        Sample(prompt="p", reward={"joint": 0.5}),
    ]
    single_raw_rewards, single_rewards = raw_cls._post_process_rewards(
        Namespace(args=single_args, custom_reward_post_process_func=None), single_samples
    )
    assert single_raw_rewards == {"joint": [0.5, 0.5]}
    assert single_rewards == {"joint": [0.0, 0.0]}
    tied_out = check_reward_nonzero_std(single_args, single_samples)
    assert tied_out.keep is False and tied_out.reason == "zero_std_0.5"

    custom_mgr = Namespace(
        args=single_args,
        custom_reward_post_process_func=lambda a, s: ({"joint": [0.2, 0.8]}, {"joint": [-0.5, 0.5]}),
    )
    assert raw_cls._post_process_rewards(custom_mgr, single_samples) == (
        {"joint": [0.2, 0.8]},
        {"joint": [-0.5, 0.5]},
    )
    bad_mgr = Namespace(
        args=single_args,
        custom_reward_post_process_func=lambda a, s: ({"wrong": [0.2, 0.8]}, {"wrong": [-0.5, 0.5]}),
    )
    with pytest.raises(ValueError, match="keyed by active stream views"):
        raw_cls._post_process_rewards(bad_mgr, single_samples)

    adv_dicts, raw_dicts = transpose_stream_view_rewards(2, {"joint": [-1.0, 1.0]}, {"joint": [0.2, 0.9]})
    assert adv_dicts == [{"joint": -1.0}, {"joint": 1.0}]
    assert raw_dicts == [{"joint": 0.2}, {"joint": 0.9}]


def test_rollout_and_eval_component_logging_from_sample_reward(monkeypatch):
    """Catches missing per-RM / subkey component panels from dict sample.reward on train and eval."""
    from miles.ray import rollout as rollout_mod

    logged: dict = {}
    monkeypatch.setattr(rollout_mod.tracking_utils, "log", lambda args, d, step_key: logged.update(d))
    log_args = _args(reward_weights_by_stream_view={"visual": {}})

    samples = [
        Sample(prompt="p0", group_index=0, reward={"pickscore": 2.0, "hps": 0.3, "audiobox": 4.0, "visual": 1.6}),
        Sample(prompt="p1", group_index=0, reward={"pickscore": 3.0, "hps": 0.5, "audiobox": 6.0, "visual": 2.4}),
    ]
    _log_rollout_reward_stats(
        log_args,
        rollout_id=0,
        samples=samples,
        raw_rewards={"visual": [1.6, 2.4]},
        rewards={"visual": [-0.7, 0.7]},
    )
    assert logged["rollout/reward/pickscore_mean"] == pytest.approx(2.5)
    assert logged["rollout/reward/hps_mean"] == pytest.approx(0.4)
    assert logged["rollout/reward/audiobox_mean"] == pytest.approx(5.0)
    assert logged["rollout/reward/visual_mean"] == pytest.approx(2.0)
    assert logged["rollout/reward/raw_mean"] == pytest.approx(2.0)

    logged.clear()
    out = _log_eval_rollout_data(0, log_args, {"ds": {"rewards": [1.6, 2.4], "samples": samples}})
    assert out["eval/ds"] == pytest.approx(2.0)
    assert out["eval/ds/pickscore"] == pytest.approx(2.5)
    assert out["eval/ds/hps"] == pytest.approx(0.4)
    assert out["eval/ds/audiobox"] == pytest.approx(5.0)
    assert out["eval/ds/visual"] == pytest.approx(2.0)
