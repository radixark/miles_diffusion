"""Forwards whose count differs across ranks, run so that every rank's FSDP collectives still line up."""

from collections.abc import Callable
from typing import Any

import torch


def run_forwards_in_lockstep(
    run_hook: Callable[[Callable], Any],
    compute_noise_pred: Callable[[torch.nn.Module, Any], dict[str, torch.Tensor]],
    any_rank_forwarding: Callable[[bool], bool],
) -> Any:
    """``run_hook(forward)``, with every rank running as many forwards as the rank that runs the most.

    Each forward gathers FSDP parameters with collectives, so a rank that ran fewer would leave the others waiting in
    a gather. Before each of its forwards a rank tells the others it has one to run (``any_rank_forwarding(True)``,
    a MAX all-reduce over the ranks); once its hook returns, it repeats its last forward and discards the result for
    as long as any other rank still has one.
    """
    last_forward = None

    def forward(model, batch_in):
        nonlocal last_forward
        last_forward = (model, batch_in)
        any_rank_forwarding(True)
        return compute_noise_pred(model, batch_in)

    output = run_hook(forward)
    while any_rank_forwarding(False):
        if last_forward is None:
            raise RuntimeError("another rank runs forwards, and this rank ran none it could repeat")
        compute_noise_pred(*last_forward)
    return output
