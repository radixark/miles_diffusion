from __future__ import annotations

import weakref
from collections.abc import Iterator
from itertools import chain

import torch
from torch.cuda._pin_memory_utils import pin_memory, unpin_memory

_CHUNK_BYTES = 256 * 2**20
# AdamW keeps its third state tensor, the step count, on the CPU itself.
_MOMENTS = ("exp_avg", "exp_avg_sq")


def _pinned_empty_like(tensor: torch.Tensor) -> torch.Tensor:
    host_tensor = torch.empty_like(tensor, device="cpu")
    local_tensor = host_tensor.to_local()
    # A rank can hold no row of a small parameter, and CUDA cannot pin zero bytes.
    if local_tensor.nbytes:
        # torch's own pinned allocator rounds every size up to a power of two, up to twice the state.
        pin_memory(local_tensor.data_ptr(), local_tensor.nbytes)
        weakref.finalize(host_tensor, unpin_memory, local_tensor.data_ptr())
    return host_tensor


def _chunks(parameters: list[torch.nn.Parameter]) -> Iterator[list[torch.nn.Parameter]]:
    """Consecutive parameters whose moments fit in ``_CHUNK_BYTES``; a larger parameter is a chunk of its own."""
    chunk, chunk_bytes = [], 0
    for parameter in parameters:
        moment_bytes = len(_MOMENTS) * parameter.to_local().nbytes
        if chunk and chunk_bytes + moment_bytes > _CHUNK_BYTES:
            yield chunk
            chunk, chunk_bytes = [], 0
        chunk.append(parameter)
        chunk_bytes += moment_bytes
    if chunk:
        yield chunk


class OffloadedAdamW(torch.optim.AdamW):
    """AdamW whose moments live in pinned host memory and visit the GPU one chunk of parameters at a time.

    Each chunk is updated by AdamW itself, so the results are bitwise those of ``torch.optim.AdamW``.
    """

    def step(self, closure: None = None) -> None:
        assert closure is None, "OffloadedAdamW takes no closure: every chunk would evaluate it again"
        param_groups = self.param_groups
        try:
            for group in param_groups:
                for chunk in _chunks([parameter for parameter in group["params"] if parameter.grad is not None]):
                    self.param_groups = [{**group, "params": chunk}]
                    self._step_chunk(chunk)
        finally:
            # Training goes on after a failed checkpoint load, whose first act is a step.
            self.param_groups = param_groups
        # A checkpoint load writes the host copies from the CPU right after such a step.
        torch.cuda.synchronize()

    def _step_chunk(self, chunk: list[torch.nn.Parameter]) -> None:
        host_states = {parameter: self.state[parameter] for parameter in chunk}
        for parameter, host_state in host_states.items():
            self.state[parameter] = {
                key: value.to(parameter.device, non_blocking=True) if key in _MOMENTS else value
                for key, value in host_state.items()
            }
        super().step()
        for parameter, host_state in host_states.items():
            device_state = self.state[parameter]
            for key in _MOMENTS:
                if key not in host_state:
                    host_state[key] = _pinned_empty_like(device_state[key])
                host_state[key].copy_(device_state[key], non_blocking=True)
            host_state["step"] = device_state["step"]
            self.state[parameter] = host_state

    def load_state_dict(self, state_dict: dict) -> None:
        """Take over ``state_dict``'s tensors: a distributed checkpoint is read into this optimizer's own host copies."""
        # The base class would first put the whole loaded state on the GPU.
        super().load_state_dict({**state_dict, "state": {}})
        saved_ids = chain.from_iterable(group["params"] for group in state_dict["param_groups"])
        parameters = chain.from_iterable(group["params"] for group in self.param_groups)
        for saved_id, parameter in zip(saved_ids, parameters, strict=True):
            self.state[parameter] = state_dict["state"].get(saved_id, {})
