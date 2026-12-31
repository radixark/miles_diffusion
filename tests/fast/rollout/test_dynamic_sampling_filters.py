import warnings
from types import SimpleNamespace

import pytest
from tests.ci.ci_register import register_cpu_ci

from miles.rollout.filter_hub.dynamic_sampling_filters import check_reward_nonzero_std
from miles.utils.types import Sample

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])


def _make_args(**overrides) -> SimpleNamespace:
    base = dict(
        primary_stream="visual",
        reward_key=None,
        reward_weights_by_stream_view={"visual": {}},
        stream_filter_policy="any",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_check_reward_nonzero_std_keeps_single_sample_without_warning():
    args = _make_args()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = check_reward_nonzero_std(args, [Sample(reward=5.0)])

    assert out.keep is True
    assert out.reason is None
    assert not caught


@pytest.mark.parametrize("policy", ["any", "all", "primary"])
def test_check_reward_nonzero_std_keeps_single_sample_across_multi_stream_policies(policy: str):
    args = _make_args(
        reward_weights_by_stream_view={"visual": {}, "audio": {}},
        stream_filter_policy=policy,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = check_reward_nonzero_std(args, [Sample(reward={"visual": 1.5, "audio": 0.5})])

    assert out.keep is True
    assert out.reason is None
    assert not caught


def test_check_reward_nonzero_std_drops_empty_group():
    args = _make_args()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = check_reward_nonzero_std(args, [])

    assert out.keep is False
    assert out.reason == "empty_group"
    assert not caught


def test_check_reward_nonzero_std_filters_constant_and_keeps_varying_groups():
    args = _make_args()

    constant = check_reward_nonzero_std(args, [Sample(reward=2.5), Sample(reward=2.5)])
    assert constant.keep is False
    assert constant.reason == "zero_std_2.5"

    varying = check_reward_nonzero_std(args, [Sample(reward=0.0), Sample(reward=1.0)])
    assert varying.keep is True
    assert varying.reason is None


def test_check_reward_nonzero_std_respects_reward_key():
    args = _make_args(reward_key="score")

    single = check_reward_nonzero_std(args, [Sample(reward={"score": 3.0})])
    assert single.keep is True
    assert single.reason is None

    varying = check_reward_nonzero_std(args, [Sample(reward={"score": 1.0}), Sample(reward={"score": 2.0})])
    assert varying.keep is True
    assert varying.reason is None
