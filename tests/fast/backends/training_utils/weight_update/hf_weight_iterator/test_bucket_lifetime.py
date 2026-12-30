"""The weight sync holds a unit's tensors no longer than their sending takes.

    unit made ──► assemble_atomic_update_groups ──► pack_units_by_size ──► bucket sent ──► next unit made
                                                     a unit of the buffer's size or more is sent alone, at once

A layer of MAGI-2's experts is a 16 GiB tensor: each copy still held while the next is made costs that much again.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import weakref

import torch

from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import (
    assemble_atomic_update_groups,
    pack_units_by_size,
)


def test_a_large_unit_is_sent_and_freed_before_the_next_is_made():
    made = []

    def units():
        for index in range(3):
            tensor = torch.zeros(4 if index == 1 else 1)  # 16 bytes, the buffer, for the second
            made.append(weakref.ref(tensor))
            yield [(f"w{index}", tensor)]
            del tensor

    buckets = pack_units_by_size(assemble_atomic_update_groups(units(), []), max_bytes=16)
    first = next(buckets)
    assert [name for name, _ in first] == ["w0"]
    del first
    second = next(buckets)
    assert [name for name, _ in second] == ["w1"] and len(made) == 2
    del second
    third = next(buckets)
    assert [name for name, _ in third] == ["w2"] and made[1]() is None
