"""Functions that pick the output shape of one rollout prompt group.

A strategy has signature ``(args, sample, seed) -> (height, width)``, or ``(height, width, num_frames)`` to set a
video's length too (a RolloutShape is either), in the style of ``miles.rollout.step_strategy_hub``;
``--diffusion-shape-strategy-path`` names one. The built-ins pick from the buckets arg validation parsed,
either at random by their weights, or balanced: every bucket once per cycle of prompt groups, in a shuffled order:

    weighted_resolution / balanced_resolution  a canvas of --diffusion-resolution-buckets; the length stays fixed
    weighted_num_frames / balanced_num_frames  a length of --diffusion-num-frames-buckets; the canvas stays fixed
    weighted_product / balanced_product        a canvas and a length: every canvas meets every length
    weighted_paired / balanced_paired          the i-th canvas with the i-th length

and metadata_shape takes the shape a dataset row names in its metadata.
"""

from __future__ import annotations

import math
from argparse import Namespace
from typing import NamedTuple

import numpy as np

from miles.utils.hash_utils import stable_hash
from miles.utils.types import Sample

__all__ = [
    "RolloutShape",
    "balanced_num_frames",
    "balanced_paired",
    "balanced_product",
    "balanced_resolution",
    "check_resolution",
    "metadata_shape",
    "parse_num_frames_buckets",
    "parse_num_frames_weights",
    "parse_resolution_buckets",
    "parse_resolution_weights",
    "weighted_num_frames",
    "weighted_paired",
    "weighted_product",
    "weighted_resolution",
]


class RolloutShape(NamedTuple):
    """What a strategy draws for one prompt group; ``num_frames`` None keeps --diffusion-output-num-frames."""

    height: int
    width: int
    num_frames: int | None = None


def check_resolution(height: int, width: int, *, granularity: int, source: str) -> None:
    """Reject a size sgl-d would silently floor to the latent grid."""
    for name, value in (("height", height), ("width", width)):
        if value <= 0 or value % granularity != 0:
            raise ValueError(f"{source} gives {name} {value}; each side must be a positive multiple of {granularity}")


def parse_resolution_buckets(raw: str, *, granularity: int) -> list[tuple[int, int]]:
    """Parse ``--diffusion-resolution-buckets`` ('512x512,672x384') into ``[(height, width)]``, repeats kept: whether
    a canvas may repeat is the strategy's to say (arg validation)."""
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
        check_resolution(height, width, granularity=granularity, source=f"--diffusion-resolution-buckets {token!r}")
        buckets.append((height, width))
    return buckets


def parse_resolution_weights(raw: str | None, num_buckets: int) -> list[float] | None:
    """Parse ``--diffusion-resolution-weights`` ('2,1,1') into probabilities, or None when unset."""
    return _parse_bucket_weights(raw, num_buckets, flag="--diffusion-resolution")


def parse_num_frames_buckets(raw: str) -> list[int]:
    """Parse ``--diffusion-num-frames-buckets`` ('96,120,192') into frame counts, repeats kept, as for the canvases."""
    if not raw.strip():
        raise ValueError("--diffusion-num-frames-buckets is required: 'F[,F...]', e.g. '96,120,192'")
    buckets: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        try:
            num_frames = int(token)
        except ValueError:
            raise ValueError(f"--diffusion-num-frames-buckets entry must be an integer, got {token!r}") from None
        if num_frames <= 0:
            raise ValueError(f"--diffusion-num-frames-buckets entry must be positive, got {token!r}")
        buckets.append(num_frames)
    return buckets


def parse_num_frames_weights(raw: str | None, num_buckets: int) -> list[float] | None:
    """Parse ``--diffusion-num-frames-weights`` ('2,1,1') into probabilities, or None when unset."""
    return _parse_bucket_weights(raw, num_buckets, flag="--diffusion-num-frames")


def _parse_bucket_weights(raw: str | None, num_buckets: int, *, flag: str) -> list[float] | None:
    if raw is None or not raw.strip():
        return None
    try:
        weights = [float(part) for part in raw.split(",")]
    except ValueError:
        raise ValueError(f"{flag}-weights must be comma-separated numbers, got {raw!r}") from None
    if len(weights) != num_buckets:
        raise ValueError(
            f"{flag}-weights has {len(weights)} entries for {num_buckets} "
            f"{flag}-buckets; pass one weight per bucket or none at all"
        )
    if any(not math.isfinite(weight) for weight in weights):
        raise ValueError(f"{flag}-weights must all be finite, got {raw!r}")
    if any(weight < 0 for weight in weights):
        raise ValueError(f"{flag}-weights must be non-negative, got {raw!r}")
    total = sum(weights)
    if total <= 0:
        raise ValueError(f"{flag}-weights must not sum to 0, got {raw!r}")
    return [weight / total for weight in weights]


# ---------------------------------------------------------------------------
# At random, by the buckets' weights
# ---------------------------------------------------------------------------


def weighted_resolution(args: Namespace, sample: Sample, seed: int) -> tuple[int, int]:
    """A canvas of the resolution buckets, drawn by their weights; the length stays fixed."""
    return _draw_resolution(args, np.random.default_rng(seed))


def weighted_num_frames(args: Namespace, sample: Sample, seed: int) -> RolloutShape:
    """The run's --diffusion-height / --diffusion-width canvas, at a length of the frame-count buckets drawn by their
    weights."""
    return RolloutShape(
        args.diffusion_height, args.diffusion_width, _draw_num_frames(args, np.random.default_rng(seed))
    )


def weighted_product(args: Namespace, sample: Sample, seed: int) -> RolloutShape:
    """A canvas and a length drawn independently, so a shape's probability is its canvas weight times its length
    weight. The canvas is the one weighted_resolution draws from the same seed."""
    rng = np.random.default_rng(seed)
    height, width = _draw_resolution(args, rng)
    return RolloutShape(height, width, _draw_num_frames(args, rng))


def weighted_paired(args: Namespace, sample: Sample, seed: int) -> RolloutShape:
    """The i-th resolution bucket with the i-th frame-count bucket, drawn by --diffusion-resolution-weights: the
    shapes are listed one by one, a canvas or a length in as many as need it, e.g. to keep a long video on a small
    canvas."""
    canvases = args.diffusion_resolution_bucket_list
    index = _draw_index(canvases, args.diffusion_resolution_bucket_weights, np.random.default_rng(seed))
    return RolloutShape(*canvases[index], args.diffusion_num_frames_bucket_list[index])


def _draw_resolution(args: Namespace, rng: np.random.Generator) -> tuple[int, int]:
    buckets = args.diffusion_resolution_bucket_list
    return buckets[_draw_index(buckets, args.diffusion_resolution_bucket_weights, rng)]


def _draw_num_frames(args: Namespace, rng: np.random.Generator) -> int:
    buckets = args.diffusion_num_frames_bucket_list
    return buckets[_draw_index(buckets, args.diffusion_num_frames_bucket_weights, rng)]


def _draw_index(buckets, probabilities, rng: np.random.Generator) -> int:
    return int(rng.choice(len(buckets), p=probabilities))


# ---------------------------------------------------------------------------
# Every bucket once per cycle, by prompt group
# ---------------------------------------------------------------------------
# The data source numbers prompt groups across the whole run (and checkpoints the count). Each run of len(buckets)
# consecutive groups is one cycle and takes every bucket exactly once, so a rollout of k * len(buckets) groups trains
# each k times and a resumed run carries on where it stopped. The order inside a cycle is shuffled: a fixed order
# would line up with a fixed train layout, e.g. DMD2's student steps only on the last critic chunk, which under a
# contiguous DP split is the same in-cycle positions every rollout, so the student would never see the other buckets.
# The shuffle is seeded by --rollout-seed and the cycle, and draws no weights.


def balanced_resolution(args: Namespace, sample: Sample, seed: int) -> tuple[int, int]:
    """Every resolution bucket once per cycle; the length stays fixed."""
    return _balanced(args, args.diffusion_resolution_bucket_list, sample)


def balanced_num_frames(args: Namespace, sample: Sample, seed: int) -> RolloutShape:
    """The run's canvas, at every frame-count bucket once per cycle."""
    return RolloutShape(
        args.diffusion_height, args.diffusion_width, _balanced(args, args.diffusion_num_frames_bucket_list, sample)
    )


def balanced_product(args: Namespace, sample: Sample, seed: int) -> RolloutShape:
    """Every (canvas, length) combination once per cycle."""
    shapes = [
        RolloutShape(height, width, num_frames)
        for height, width in args.diffusion_resolution_bucket_list
        for num_frames in args.diffusion_num_frames_bucket_list
    ]
    return _balanced(args, shapes, sample)


def balanced_paired(args: Namespace, sample: Sample, seed: int) -> RolloutShape:
    """Every (i-th canvas, i-th length) pair once per cycle."""
    shapes = [
        RolloutShape(height, width, num_frames)
        for (height, width), num_frames in zip(
            args.diffusion_resolution_bucket_list, args.diffusion_num_frames_bucket_list, strict=True
        )
    ]
    return _balanced(args, shapes, sample)


def _balanced(args: Namespace, buckets, sample: Sample):
    cycle, position = divmod(int(sample.group_index or 0), len(buckets))
    order = np.random.default_rng(stable_hash("shape_cycle", args.rollout_seed, cycle)).permutation(len(buckets))
    return buckets[int(order[position])]


# ---------------------------------------------------------------------------
# From the data
# ---------------------------------------------------------------------------


def metadata_shape(args: Namespace, sample: Sample, seed: int) -> RolloutShape:
    """The shape a dataset row names in its ``metadata``: ``height``, ``width`` and ``num_frames``, each optional.

    A missing canvas side keeps --diffusion-height / --diffusion-width, a missing length the run's length. The family
    checks the shape before the request, as for any strategy; buckets, if given, only name the per-bucket metrics.
    """
    metadata = sample.metadata or {}
    return RolloutShape(
        metadata.get("height", args.diffusion_height),
        metadata.get("width", args.diffusion_width),
        metadata.get("num_frames"),
    )
