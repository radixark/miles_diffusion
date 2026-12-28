"""LoRA of a native model family: a module merges its adapters into a weight before it uses it.

The forward and the weight sync merge alike, so a rollout engine that receives merged weights computes what the trainer does.
"""

from __future__ import annotations

import torch
from torch import nn

# Bytes of the widened weight slices ``Adapted.merged`` merges at a time.
_MERGE_CHUNK_NBYTES = 1 << 30


class Adapted(nn.Module):
    """Base of a module whose weights may carry adapters: ``lora_A_<weight>`` and ``lora_B_<weight>``."""

    lora_scaling: float | None = None
    lora_enabled = True

    def adapter_shapes(self) -> dict[str, tuple[int, int, int]]:
        """[N, out, in] of every weight that can take an adapter."""
        raise NotImplementedError

    def merged(self, weight_name: str, weight: torch.Tensor, gather) -> torch.Tensor:
        """``weight``, whole or this rank's experts of it, as the forward uses it; ``gather`` completes an adapter
        as ``weight`` was completed.

        A few adapters at a time: the float32 copies of a whole layer of experts take tens of GiB.
        """
        lora_A, lora_B = (gather(getattr(self, f"lora_{half}_{weight_name}")) for half in "AB")
        by_adapter = weight.reshape(lora_B.shape[0], lora_B.shape[1], lora_A.shape[2])
        merged = torch.empty_like(by_adapter)
        widened_itemsize = torch.promote_types(by_adapter.dtype, torch.float32).itemsize
        adapters_per_chunk = max(1, _MERGE_CHUNK_NBYTES // (by_adapter[0].numel() * widened_itemsize))
        for start in range(0, by_adapter.shape[0], adapters_per_chunk):
            chunk = slice(start, start + adapters_per_chunk)
            merged[chunk] = merge(by_adapter[chunk], lora_A[chunk], lora_B[chunk], self.lora_scaling)
        return merged.reshape(weight.shape)

    def adapter(self, weight_name: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``(lora_A, lora_B)`` of a weight while the adapters are on."""
        if self.lora_scaling is None or not self.lora_enabled:
            return None
        return getattr(self, f"lora_A_{weight_name}"), getattr(self, f"lora_B_{weight_name}")


def merge(weight: torch.Tensor, lora_A: torch.Tensor, lora_B: torch.Tensor, scaling: float) -> torch.Tensor:
    """``weight`` [N, out, in] with its adapters' delta, computed in float32 or wider and rounded once to its dtype."""
    wide = torch.promote_types(weight.dtype, torch.float32)
    return (weight.to(wide) + scaling * (lora_B.to(wide) @ lora_A.to(wide))).to(weight.dtype)
