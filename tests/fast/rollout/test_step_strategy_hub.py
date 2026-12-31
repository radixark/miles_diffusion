"""Step strategies own both halves of the rollout request: the SDE step subset
and the return latents its trainer consumes."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.rollout.shape_strategy_hub import balanced_resolution
from miles.rollout.step_strategy_hub import (
    epoch_global_random_choice,
    ode_and_return_last,
    sde_window,
    stop_at_balanced_step,
    stop_at_random_step,
)
from miles.utils.types import Sample


def test_sde_window_returns_window_plus_boundary():
    args = Namespace(diffusion_num_sde_steps=3, diffusion_sde_window_range="0,10")
    sde, ret, stop = sde_window(args, Sample(), num_steps=10, seed=7)

    assert sde == list(range(sde[0], sde[0] + 3))
    assert ret == sorted(set(sde) | {i + 1 for i in sde})
    assert stop is None


def test_epoch_global_random_choice_returns_subset_plus_boundary():
    args = Namespace(
        diffusion_sde_candidate_steps="1,3,5,7",
        diffusion_num_sde_steps=2,
        rollout_batch_size=4,
        rollout_seed=0,
    )
    sde, ret, stop = epoch_global_random_choice(args, Sample(group_index=0), num_steps=10, seed=7)

    assert len(sde) == 2 and set(sde) <= {1, 3, 5, 7}
    assert ret == sorted(set(sde) | {i + 1 for i in sde})
    assert stop is None


def test_ode_and_return_last_requests_only_x0():
    assert ode_and_return_last(Namespace(), Sample(), num_steps=10, seed=7) == (None, [10], None)


def test_stop_at_random_step_ships_x_i_and_its_x0_prediction():
    stops = set()
    for seed in range(32):
        sde, ret, stop = stop_at_random_step(Namespace(), Sample(), num_steps=4, seed=seed)
        assert sde is None
        assert ret == [stop, stop + 1]
        stops.add(stop)
    assert stops == set(range(4))


def test_stop_at_balanced_step_covers_each_step_once_per_cycle_and_resumes_deterministically():
    """Each cycle of num_steps prompt groups must hit every stop step once and resume identically."""
    args = Namespace(rollout_seed=42)
    num_steps = 4
    first_pass = []
    for group_index in range(20):
        sde, ret, stop = stop_at_balanced_step(
            args, Sample(group_index=group_index), num_steps=num_steps, seed=group_index
        )
        assert sde is None
        assert ret == [stop, stop + 1]
        first_pass.append(stop)

    for cycle_start in range(0, 20, num_steps):
        assert sorted(first_pass[cycle_start : cycle_start + num_steps]) == list(range(num_steps))

    # Resuming mid-run with a different request seed reproduces the exact same stop steps.
    resumed = [
        stop_at_balanced_step(args, Sample(group_index=g), num_steps=num_steps, seed=999 + g)[2] for g in range(10, 20)
    ]
    assert resumed == first_pass[10:20]

    with pytest.raises(ValueError, match="num_steps > 0"):
        stop_at_balanced_step(args, Sample(group_index=0), num_steps=0, seed=0)
    with pytest.raises(ValueError, match="non-negative sample.group_index"):
        stop_at_balanced_step(args, Sample(group_index=None), num_steps=num_steps, seed=0)
    with pytest.raises(ValueError, match="non-negative sample.group_index"):
        stop_at_balanced_step(args, Sample(group_index=-1), num_steps=num_steps, seed=0)


def test_stop_at_balanced_step_shuffles_cycles_so_fixed_dmd2_positions_cover_all_steps():
    """Fixed in-rollout student positions must not be pinned to a subset of stop steps across rollouts."""
    args = Namespace(rollout_seed=7)
    num_steps = 4
    rollout_batch_size = 20
    # Under contiguous DP=4 and critic_steps=5, DMD2's student trains only on slots [4, 9, 14, 19].
    student_slots = (4, 9, 14, 19)
    seen_on_slot_4 = set()
    seen_across_student = set()
    for rollout_id in range(12):
        base = rollout_id * rollout_batch_size
        for slot in student_slots:
            stop = stop_at_balanced_step(args, Sample(group_index=base + slot), num_steps=num_steps, seed=0)[2]
            seen_across_student.add(stop)
            if slot == 4:
                seen_on_slot_4.add(stop)
    assert seen_on_slot_4 == set(range(num_steps))
    assert seen_across_student == set(range(num_steps))


def test_stop_at_balanced_step_is_uncorrelated_with_balanced_shape_cycle():
    """Step cycles and shape cycles must use distinct hash tags so bucket k is not locked to step k."""
    buckets = [(512, 512), (672, 384), (384, 672), (768, 512)]
    args = Namespace(rollout_seed=42, diffusion_resolution_bucket_list=buckets)
    pairs = {
        (
            buckets.index(balanced_resolution(args, Sample(group_index=g), seed=0)),
            stop_at_balanced_step(args, Sample(group_index=g), num_steps=len(buckets), seed=0)[2],
        )
        for g in range(64)
    }
    # If both strategies reused the same hash tag, only len(buckets) diagonal pairs would ever occur.
    assert len(pairs) > len(buckets)
