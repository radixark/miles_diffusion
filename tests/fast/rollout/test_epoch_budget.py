"""Epoch budgets count full prompt batches. Explicit rollout counts bypass the dataset query."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from unittest.mock import Mock

import pytest

from miles.ray import placement_group
from miles.ray.rollout import RolloutManager


@pytest.fixture
def manager(monkeypatch):
    actor = Mock()
    remote_class = Mock()
    remote_class.options.return_value.remote.return_value = actor
    monkeypatch.setattr(placement_group, "RolloutManager", remote_class)
    monkeypatch.setattr(placement_group.ray, "get", lambda ref: ref)
    return actor


@pytest.mark.parametrize("rows, expected", [(5, 0), (12, 1), (17, 1), (24, 2)])
def test_epoch_counts_full_prompt_batches(manager, rows, expected):
    args = Namespace(
        num_rollout=None, num_epoch=3, rollout_global_dataset=True, rollout_batch_size=12, offload_rollout=False
    )
    state = Namespace(args=args, data_source=Namespace(dataset=range(rows)))
    manager.get_num_rollout_per_epoch.remote.return_value = (
        RolloutManager.__ray_metadata__.modified_class.get_num_rollout_per_epoch(state)
    )

    if not expected:
        with pytest.raises(ValueError, match="--num-epoch.*--rollout-batch-size.*--num-rollout"):
            placement_group.create_rollout_manager(args, None)
        assert args.num_rollout is None
        return

    _, per_epoch = placement_group.create_rollout_manager(args, None)
    assert per_epoch == expected
    assert args.num_rollout == expected * 3


@pytest.mark.parametrize("explicit", [0, 2])
def test_explicit_rollout_count_takes_priority(manager, explicit):
    args = Namespace(num_rollout=explicit, num_epoch=3, offload_rollout=False)
    _, per_epoch = placement_group.create_rollout_manager(args, None)
    assert args.num_rollout == explicit
    assert per_epoch is None
    manager.get_num_rollout_per_epoch.remote.assert_not_called()
