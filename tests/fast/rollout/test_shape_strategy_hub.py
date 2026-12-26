"""A shape strategy draws one resolution per prompt group, and the whole group
-- every microgroup of it -- renders at that resolution.

    --diffusion-resolution-buckets 512x512,672x384  ─► parsed once, height first
    --diffusion-resolution-weights 2,1              ─► normalized draw weights
    weighted_resolution(args, group[0], seed_base)     ─► reproducible from the group's seed
    apply_shape_strategy(...)                  ─► request body + every sample in the group
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import asyncio
import contextlib
from argparse import Namespace
from types import SimpleNamespace

import pytest

import miles.rollout.sglang_diffusion_rollout as rollout_module
from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.rollout.sglang_diffusion_rollout import apply_shape_strategy
from miles.rollout.shape_strategy_hub import parse_resolution_buckets, parse_resolution_weights, weighted_resolution
from miles.utils.types import Sample


class _Grid16(TrainPipelineConfig):
    supports_mixed_resolution = True
    resolution_granularity = 16


class _Grid32(TrainPipelineConfig):
    supports_mixed_resolution = True
    resolution_granularity = 32


def _args(buckets=((512, 512), (672, 384), (384, 672)), weights=None, **overrides):
    """What arg validation leaves on args: parsed buckets and normalized probabilities."""
    values = dict(diffusion_resolution_bucket_list=buckets, diffusion_resolution_bucket_weights=weights)
    values.update(overrides)
    return Namespace(**values)


# ---------------------------------------------------------------------------
# Bucket / weight parsing
# ---------------------------------------------------------------------------


def test_buckets_parse_height_first():
    assert parse_resolution_buckets(" 512x512, 672x384 ", granularity=16) == [(512, 512), (672, 384)]


def test_a_repeated_bucket_parses_as_listed():
    # whether a canvas may repeat is the strategy's to say: a paired one may list it in several pairs
    assert parse_resolution_buckets("512x512,672x384,512x512", granularity=16) == [(512, 512), (672, 384), (512, 512)]


@pytest.mark.parametrize(
    "raw, match",
    [
        ("", "is required"),
        ("512", "must be 'HxW'"),
        ("512x512,,672x384", "must be 'HxW'"),
        ("512xfoo", "integers"),
        ("512x500", "multiple of 16"),
        ("512x0", "multiple of 16"),
    ],
)
def test_malformed_buckets_are_rejected(raw, match):
    with pytest.raises(ValueError, match=match):
        parse_resolution_buckets(raw, granularity=16)


def test_bucket_granularity_is_enforced_per_family():
    assert parse_resolution_buckets("512x512,640x384", granularity=32) == [(512, 512), (640, 384)]
    with pytest.raises(ValueError, match="multiple of 32"):
        parse_resolution_buckets("512x496", granularity=32)


def test_unset_weights_mean_uniform():
    assert parse_resolution_weights(None, 3) is None


def test_weights_are_normalized_to_probabilities():
    assert parse_resolution_weights("2,1,1", 3) == [0.5, 0.25, 0.25]


@pytest.mark.parametrize(
    "raw, match",
    [
        ("nan,1,1", "must all be finite"),
        ("inf,1,1", "must all be finite"),
        ("1,1", "one weight per bucket"),
        ("1,-1,1", "non-negative"),
        ("0,0,0", "must not sum to 0"),
        ("1,x,1", "comma-separated numbers"),
    ],
)
def test_malformed_weights_are_rejected(raw, match):
    with pytest.raises(ValueError, match=match):
        parse_resolution_weights(raw, 3)


# ---------------------------------------------------------------------------
# weighted_resolution
# ---------------------------------------------------------------------------


def test_draw_is_a_bucket_and_reproducible_from_the_seed():
    args = _args()
    drawn = weighted_resolution(args, Sample(), seed=7)

    assert drawn in args.diffusion_resolution_bucket_list
    assert weighted_resolution(args, Sample(), seed=7) == drawn


def test_a_zero_weight_bucket_is_never_drawn():
    args = _args(weights=(1.0, 0.0, 0.0))

    assert {weighted_resolution(args, Sample(), seed=seed) for seed in range(32)} == {(512, 512)}


# ---------------------------------------------------------------------------
# One resolution for the whole group
# ---------------------------------------------------------------------------


def test_group_shares_one_resolution_on_request_and_samples():
    group = [Sample(prompt="p") for _ in range(4)]
    sampling_params = {"height": 512, "width": 512}

    height, width, num_frames = apply_shape_strategy(
        _args(),
        group,
        sampling_params,
        shape_strategy_fn=lambda args, sample, seed: (384, 672),
        train_pipeline_config_cls=_Grid16,
        seed=11,
    )

    # a (height, width) strategy keeps the run's length
    assert (height, width, num_frames) == (384, 672, None)
    # every microgroup copies this body, so one draw covers the group
    assert (sampling_params["height"], sampling_params["width"]) == (384, 672)
    assert [(s.height, s.width) for s in group] == [(384, 672)] * 4


def test_an_off_grid_custom_strategy_is_rejected_before_the_request():
    # sgl-d would floor 496 to 480 silently on a 32px grid; catch it before generation runs
    group = [Sample(prompt="p") for _ in range(2)]
    sampling_params = {"height": 512, "width": 512}

    with pytest.raises(ValueError, match="multiple of 32"):
        apply_shape_strategy(
            _args(),
            group,
            sampling_params,
            shape_strategy_fn=lambda args, sample, seed: (512, 496),
            train_pipeline_config_cls=_Grid32,
            seed=0,
        )
    assert (sampling_params["height"], sampling_params["width"]) == (512, 512)
    assert all(s.height is None for s in group)


# ---------------------------------------------------------------------------
# The resolution draw gets its own stream
# ---------------------------------------------------------------------------


async def test_the_draw_is_seeded_apart_from_the_request(monkeypatch):
    """seed_base is microgroup 0's request seed, which the step strategy draws its SDE window
    from, and the first draw off a seeded Generator is a function of the seed alone. Seeding
    the resolution with it too pins each bucket to one window start, so a group of one
    microgroup would train that bucket at one timestep and never the other.

    Driven through generate_and_rm_group rather than by re-deriving the seed here, so that
    going back to the shared one fails this.
    """
    seen = {}

    def strategy(args, sample, seed):
        seen["resolution"] = seed
        return (512, 512)

    async def generate(args, microgroup, sampling_params, evaluation=False):
        seen.setdefault("request", sampling_params["seed"])
        return microgroup

    async def reward(args, samples):
        return [1.0] * len(samples)

    state = SimpleNamespace(
        semaphore=asyncio.Semaphore(1),
        dp_rank_context=contextlib.nullcontext,
        shape_strategy_fn=strategy,
        train_pipeline_config_cls=_Grid16,
    )
    monkeypatch.setattr(rollout_module, "GenerateState", lambda args: state)
    monkeypatch.setattr(rollout_module, "generate_microgroup", generate)
    monkeypatch.setattr(rollout_module, "batched_async_rm", reward)
    monkeypatch.setattr(rollout_module.hooks, "record_trajectory", lambda sample: None)

    args = Namespace(
        custom_generate_function_path=None,
        group_rm=False,
        n_samples_per_prompt=2,
        rollout_seed=7,
        rollout_microgroup_size=2,
        custom_rm_path=None,
        loss_type="policy_loss",
        primary_stream="visual",
        rm_type=None,
        reward_key=None,
        eval_reward_key=None,
        reward_specs={},
        eval_reward_specs=None,
    )
    await rollout_module.generate_and_rm_group(args, [Sample(index=i, group_index=3) for i in (0, 1)], {})

    assert seen["resolution"] != seen["request"]


@pytest.mark.parametrize("drawn", [(512.9, 384), (512.0, 384), ("512", 384)])
def test_a_strategy_must_return_integers(drawn):
    with pytest.raises(TypeError):
        apply_shape_strategy(
            _args(),
            [Sample()],
            {},
            shape_strategy_fn=lambda args, sample, seed: drawn,
            train_pipeline_config_cls=_Grid16,
            seed=0,
        )


def test_numpy_integers_are_fine():
    # what a sampling strategy naturally returns
    import numpy as np

    drawn = apply_shape_strategy(
        _args(),
        [Sample()],
        {},
        shape_strategy_fn=lambda args, sample, seed: (np.int64(672), np.int64(384)),
        train_pipeline_config_cls=_Grid16,
        seed=0,
    )
    assert drawn == (672, 384, None)
