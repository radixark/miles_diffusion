"""run_forwards_in_lockstep: ranks whose hooks run different numbers of forwards still issue the same collectives.

    each round: every rank all-reduces (MAX) whether it has a forward, then, while any has one, every rank forwards:
        a rank with a forward left runs the hook's; a rank whose hook returned repeats its last one, discarded
    the round where no rank has one ends it, so every rank runs max(forwards) forwards and one more all-reduce

The ranks are threads here; a barrier-backed MAX all-reduce stands in for the trainer group's.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import threading

import pytest

from miles.backends.fsdp_utils.lockstep import run_forwards_in_lockstep


class _MaxAllReduce:
    def __init__(self, num_ranks):
        self._barrier = threading.Barrier(num_ranks, timeout=10)
        self._values = [0] * num_ranks

    def __call__(self, rank, value):
        self._values[rank] = int(value)
        self._barrier.wait()
        result = max(self._values)
        self._barrier.wait()
        return bool(result)


def _run_ranks(forwards_per_rank):
    """Each rank's hook forwards its own batches 0..n-1; returns per rank its hook output and its event log."""
    all_reduce = _MaxAllReduce(len(forwards_per_rank))
    results, errors = {}, []

    def rank_main(rank, num_forwards):
        events = []

        def compute_noise_pred(model, batch):
            events.append(("forward", batch))
            return {"visual": batch}

        def any_rank_forwarding(forwarding):
            events.append(("all_reduce", forwarding))
            return all_reduce(rank, forwarding)

        def hook(forward):
            return [forward("model", (rank, index))["visual"] for index in range(num_forwards)]

        try:
            output = run_forwards_in_lockstep(hook, compute_noise_pred, any_rank_forwarding)
            results[rank] = (output, events)
        except Exception as error:  # the raising rank stops; the others must not hang on it
            errors.append((rank, error))
            all_reduce._barrier.abort()

    threads = [threading.Thread(target=rank_main, args=args) for args in enumerate(forwards_per_rank)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    return results, errors


def test_every_rank_runs_as_many_forwards_as_the_busiest_rank():
    results, errors = _run_ranks([3, 5, 1])

    assert not errors
    for rank, num_forwards in enumerate([3, 5, 1]):
        output, events = results[rank]
        # The hook saw only its own forwards.
        assert output == [(rank, index) for index in range(num_forwards)]
        forwards = [batch for kind, batch in events if kind == "forward"]
        # Its own, then its last one repeated up to the busiest rank's count.
        assert forwards == [(rank, index) for index in range(num_forwards)] + [(rank, num_forwards - 1)] * (
            5 - num_forwards
        )
        # One all-reduce before each of the five forwards, and the one that ends the loop.
        assert [kind for kind, _ in events] == ["all_reduce", "forward"] * 5 + ["all_reduce"]


def test_equal_counts_add_no_forward():
    results, errors = _run_ranks([2, 2])

    assert not errors
    for rank in range(2):
        assert [kind for kind, _ in results[rank][1]] == ["all_reduce", "forward"] * 2 + ["all_reduce"]


def test_a_rank_without_a_forward_to_repeat_fails():
    _, errors = _run_ranks([0, 2])

    # Rank 0 raises; the barrier it aborts then breaks rank 1's wait.
    raised = dict(errors)
    with pytest.raises(RuntimeError, match="ran none it could repeat"):
        raise raised[0]
    assert isinstance(raised[1], threading.BrokenBarrierError)
