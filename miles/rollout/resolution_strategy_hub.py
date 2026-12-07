"""Functions that pick the output resolution of one rollout prompt group.

Each has signature ``(args, sample, seed) -> (height, width)``, in the style of
``miles.rollout.step_strategy_hub``; ``--diffusion-resolution-strategy-path`` names one.
"""

from __future__ import annotations

import math
from argparse import Namespace

import numpy as np

from miles.utils.types import Sample

__all__ = [
    "RESOLUTION_GRANULARITY",
    "check_resolution",
    "parse_resolution_buckets",
    "parse_resolution_weights",
    "weighted_buckets",
]

# 8x VAE downsample x 2x2 DiT patch packing for qwen_image; sgl-d silently floors off-grid sizes.
# TODO: declare per family on TrainPipelineConfig when another family opts in (e.g. 32 for qwen_image21).
RESOLUTION_GRANULARITY = 16


def check_resolution(height: int, width: int, *, source: str) -> None:
    """Reject a size sgl-d would silently floor to the latent grid."""
    for name, value in (("height", height), ("width", width)):
        if value <= 0 or value % RESOLUTION_GRANULARITY != 0:
            raise ValueError(
                f"{source} gives {name} {value}; each side must be a positive multiple of {RESOLUTION_GRANULARITY}"
            )


def parse_resolution_buckets(raw: str) -> list[tuple[int, int]]:
    """Parse ``--diffusion-resolution-buckets`` ('512x512,672x384') into ``[(height, width)]``."""
    if not raw.strip():
        raise ValueError("--diffusion-resolution-buckets is required: 'HxW[,HxW...]', e.g. '512x512,672x384'")
    buckets: list[tuple[int, int]] = []
    for part in raw.split(","):
        token = part.strip()
        dims = token.lower().split("x")
        if len(dims) != 2:
            raise ValueError(f"--diffusion-resolution-buckets entry must be 'HxW', got {token!r}")
        try:
            height, width = (int(dim) for dim in dims)
        except ValueError:
            raise ValueError(f"--diffusion-resolution-buckets entry must be 'HxW' integers, got {token!r}") from None
        check_resolution(height, width, source=f"--diffusion-resolution-buckets {token!r}")
        buckets.append((height, width))
    if len(set(buckets)) != len(buckets):
        raise ValueError(
            f"--diffusion-resolution-buckets {raw!r} repeats a bucket; use --diffusion-resolution-weights"
        )
    return buckets


def parse_resolution_weights(raw: str | None, num_buckets: int) -> list[float] | None:
    """Parse ``--diffusion-resolution-weights`` ('2,1,1') into probabilities, or None when unset."""
    if raw is None or not raw.strip():
        return None
    try:
        weights = [float(part) for part in raw.split(",")]
    except ValueError:
        raise ValueError(f"--diffusion-resolution-weights must be comma-separated numbers, got {raw!r}") from None
    if len(weights) != num_buckets:
        raise ValueError(
            f"--diffusion-resolution-weights has {len(weights)} entries for {num_buckets} "
            "--diffusion-resolution-buckets; pass one weight per bucket or none at all"
        )
    if any(not math.isfinite(weight) for weight in weights):
        raise ValueError(f"--diffusion-resolution-weights must all be finite, got {raw!r}")
    if any(weight < 0 for weight in weights):
        raise ValueError(f"--diffusion-resolution-weights must be non-negative, got {raw!r}")
    total = sum(weights)
    if total <= 0:
        raise ValueError(f"--diffusion-resolution-weights must not sum to 0, got {raw!r}")
    return [weight / total for weight in weights]


def weighted_buckets(args: Namespace, sample: Sample, seed: int) -> tuple[int, int]:
    """Draw one of the buckets arg validation parsed, by the weights it normalized."""
    buckets = args.diffusion_resolution_bucket_list
    probabilities = args.diffusion_resolution_bucket_weights
    index = int(np.random.default_rng(seed).choice(len(buckets), p=probabilities))
    return buckets[index]
