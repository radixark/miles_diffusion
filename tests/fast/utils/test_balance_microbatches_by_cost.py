"""--train-balance-microbatches-by-length: each optimizer step keeps its samples, and the ranks' micro-batch positions
take them in order of cost.

    shards[r] = [step 0 window | step 1 window | ...]   (the train actor cuts each rank's shard into equal windows)
    step k's pairs, across the ranks ──► sorted by cost, most expensive first
                                    ──► position j of every rank takes run j of dp_size * micro_batch_size of them

The cost is the family's train sequence length (H3: the packed rows before the padding tail); validation rejects a
run the flag cannot deal: another loss than DMD2, 2D tiles, the output store, a family that reports no length.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import random
from argparse import Namespace

import pytest
import torch

from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig
from miles.backends.fsdp_utils.configs.sd3 import SD3TrainPipelineConfig
from miles.utils.arguments import validate_train_balance_args
from miles.utils.train_data_utils import balance_microbatches_by_cost
from miles.utils.types import CondKwargs


def _shards(costs_by_rank: list[list[int]]) -> list[list[dict]]:
    index = 0
    shards = []
    for costs in costs_by_rank:
        shard = []
        for cost in costs:
            shard.append({"sample_index": index, "cost": cost})
            index += 1
        shards.append(shard)
    return shards


def _cost(pair: dict) -> int:
    return pair["cost"]


def _windows(shard: list[dict], num_steps: int) -> list[list[dict]]:
    window = len(shard) // num_steps
    return [shard[step * window : (step + 1) * window] for step in range(num_steps)]


def _lockstep_cost(shards: list[list[dict]], micro_batch_size: int) -> int:
    """Sum over micro-batch positions of the costliest rank's micro-batch: the wall time FSDP's lockstep gives."""
    positions = range(0, len(shards[0]), micro_batch_size)
    return sum(
        max(sum(_cost(pair) for pair in shard[pos : pos + micro_batch_size]) for shard in shards) for pos in positions
    )


def test_each_step_keeps_its_samples_and_positions_take_runs_of_the_sorted_costs():
    # 2 ranks x 2 steps x 3 positions
    shards = _shards([[5, 1, 9, 4, 4, 2], [7, 3, 8, 6, 0, 1]])
    balanced = balance_microbatches_by_cost(shards, num_optim_steps_per_rollout=2, micro_batch_size=1, cost=_cost)

    for step in range(2):
        before = {pair["sample_index"] for shard in shards for pair in _windows(shard, 2)[step]}
        after = {pair["sample_index"] for shard in balanced for pair in _windows(shard, 2)[step]}
        assert after == before
    # step 0 costs {5, 1, 9, 7, 3, 8} -> positions (9, 8), (7, 5), (3, 1); step 1 {4, 4, 2, 6, 0, 1} -> (6, 4), (4, 2), (1, 0)
    assert [[_cost(pair) for pair in shard] for shard in balanced] == [[9, 7, 3, 6, 4, 1], [8, 5, 1, 4, 2, 0]]


def test_ties_keep_their_order():
    shards = _shards([[2, 2], [2, 2]])
    balanced = balance_microbatches_by_cost(shards, num_optim_steps_per_rollout=1, micro_batch_size=1, cost=_cost)
    assert [[pair["sample_index"] for pair in shard] for shard in balanced] == [[0, 2], [1, 3]]


def test_a_micro_batch_of_two_takes_two_neighbours_in_cost():
    shards = _shards([[1, 8, 3, 6], [2, 7, 4, 5]])
    balanced = balance_microbatches_by_cost(shards, num_optim_steps_per_rollout=1, micro_batch_size=2, cost=_cost)
    assert [[_cost(pair) for pair in shard] for shard in balanced] == [[8, 7, 4, 3], [6, 5, 2, 1]]


@pytest.mark.parametrize("dp_size,num_steps,per_step", [(4, 5, 2), (8, 5, 4), (16, 5, 2), (3, 2, 3)])
def test_never_costs_more_lockstep_time_than_the_given_order(dp_size, num_steps, per_step):
    rng = random.Random(dp_size * 100 + num_steps * 10 + per_step)
    for _ in range(50):
        shards = _shards([[rng.randint(40_000, 135_000) for _ in range(num_steps * per_step)] for _ in range(dp_size)])
        balanced = balance_microbatches_by_cost(
            shards, num_optim_steps_per_rollout=num_steps, micro_batch_size=1, cost=_cost
        )
        assert sorted(pair["sample_index"] for shard in balanced for pair in shard) == list(
            range(dp_size * num_steps * per_step)
        )
        assert _lockstep_cost(balanced, 1) <= _lockstep_cost(shards, 1)


def test_rejects_what_it_cannot_deal():
    with pytest.raises(ValueError, match="differ in size"):
        balance_microbatches_by_cost(
            _shards([[1, 2], [3]]), num_optim_steps_per_rollout=1, micro_batch_size=1, cost=_cost
        )
    with pytest.raises(ValueError, match="one train pair per sample"):
        shards = _shards([[1, 2], [3, 4]])
        shards[1][0]["sample_index"] = 0
        balance_microbatches_by_cost(shards, num_optim_steps_per_rollout=1, micro_batch_size=1, cost=_cost)
    with pytest.raises(ValueError, match="optimizer steps"):
        balance_microbatches_by_cost(
            _shards([[1, 2, 3]] * 2), num_optim_steps_per_rollout=2, micro_batch_size=1, cost=_cost
        )
    with pytest.raises(ValueError, match="micro-batches"):
        balance_microbatches_by_cost(
            _shards([[1, 2, 3]] * 2), num_optim_steps_per_rollout=1, micro_batch_size=2, cost=_cost
        )


def test_h3_sorts_by_the_packed_rows_before_the_padding_tail():
    cond = CondKwargs(h3_packed_layout={"cu_seqlens": torch.tensor([0, 70_000, 70_016], dtype=torch.int32)})
    assert H3TrainPipelineConfig.train_sequence_length(cond) == 70_000


def _balance_args(**overrides):
    values = dict(
        train_balance_microbatches_by_length=True,
        loss_type="dmd2",
        micro_batch_size_sample=None,
        use_output_store=False,
    )
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize(
    ("overrides", "cfg_cls", "message"),
    [
        ({"loss_type": "sft_loss"}, H3TrainPipelineConfig, "untested with --loss-type sft_loss"),
        ({"micro_batch_size_sample": 2}, H3TrainPipelineConfig, "tiles it would scatter"),
        ({"use_output_store": True}, H3TrainPipelineConfig, "--use-output-store leaves in the store"),
        ({}, SD3TrainPipelineConfig, "SD3TrainPipelineConfig does not report a sample's train sequence length"),
    ],
)
def test_validation_rejects_what_the_flag_cannot_deal(overrides, cfg_cls, message):
    with pytest.raises(ValueError, match=message):
        validate_train_balance_args(_balance_args(**overrides), cfg_cls)


def test_validation_passes_h3_dmd2_and_everything_without_the_flag():
    validate_train_balance_args(_balance_args(), H3TrainPipelineConfig)
    validate_train_balance_args(
        _balance_args(train_balance_microbatches_by_length=False, loss_type="sft_loss", use_output_store=True),
        SD3TrainPipelineConfig,
    )
