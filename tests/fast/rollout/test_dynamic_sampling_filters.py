from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import warnings
from types import SimpleNamespace

from miles.rollout.filter_hub.dynamic_sampling_filters import check_reward_nonzero_std
from miles.utils.types import Sample


def test_check_reward_nonzero_std_keeps_single_sample_without_warning():
    args = SimpleNamespace(reward_key=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = check_reward_nonzero_std(args, [Sample(reward=5.0)])

    assert out.keep is True
    assert out.reason is None
    assert not caught


def test_check_reward_nonzero_std_drops_empty_group():
    args = SimpleNamespace(reward_key=None)
    out = check_reward_nonzero_std(args, [])

    assert out.keep is False
    assert out.reason == "empty_group"


def test_check_reward_nonzero_std_filters_constant_and_keeps_varying_groups():
    args = SimpleNamespace(reward_key=None)

    constant = check_reward_nonzero_std(args, [Sample(reward=2.5), Sample(reward=2.5)])
    assert constant.keep is False
    assert constant.reason == "zero_std_2.5"

    varying = check_reward_nonzero_std(args, [Sample(reward=0.0), Sample(reward=1.0)])
    assert varying.keep is True
    assert varying.reason is None


def test_check_reward_nonzero_std_respects_reward_key():
    args = SimpleNamespace(reward_key="score")

    single = check_reward_nonzero_std(args, [Sample(reward={"score": 3.0})])
    assert single.keep is True
    assert single.reason is None

    varying = check_reward_nonzero_std(args, [Sample(reward={"score": 1.0}), Sample(reward={"score": 2.0})])
    assert varying.keep is True
    assert varying.reason is None
