"""A shape strategy picks one shape per prompt group: a canvas, and for a video optionally a length.

    strategy(args, group[0], seed) -> (h, w) | (h, w, f)   ─► RolloutShape, checked by the family before the request
    weighted_* / balanced_*: at random by the buckets' weights, or every bucket once per cycle of prompt groups
        *_resolution   (h, w)            from --diffusion-resolution-buckets
        *_num_frames   (H, W, f)         the run's canvas, f from --diffusion-num-frames-buckets
        *_product      (h, w, f)         every canvas with every length
        *_paired       (h_i, w_i, f_i)   the i-th canvas with the i-th length
    metadata_shape     the height / width / num_frames a dataset row names, else the run's
    a family with lengths alone          ─► the run's canvas is no draw (not checked, written or labeled); another fails
        a group that drew no length      ─► unlabeled pairs without a rollout log-prob, which Flow-GRPO still trains
    check_generated_num_frames(...)      ─► a decoded output of another length fails before its reward
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import asyncio
import contextlib
from argparse import Namespace
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import miles.rollout.sglang_diffusion_rollout as rollout_module
from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.backends.fsdp_utils.loss_hub.flow_grpo import flow_grpo_batch, flow_grpo_loss_formula
from miles.backends.fsdp_utils.metrics import new_metric_buffer
from miles.backends.fsdp_utils.sde_step_backend import SdeStepOutput
from miles.ray.data_conversion_hub.flow_grpo import expand_samples_to_train_pairs
from miles.rollout.sglang_diffusion_rollout import apply_shape_strategy, check_generated_num_frames
from miles.rollout.shape_strategy_hub import (
    RolloutShape,
    balanced_num_frames,
    balanced_paired,
    balanced_product,
    balanced_resolution,
    metadata_shape,
    parse_num_frames_buckets,
    parse_num_frames_weights,
    weighted_num_frames,
    weighted_paired,
    weighted_product,
    weighted_resolution,
)
from miles.utils.train_data_utils import check_single_shape
from miles.utils.types import DenoisingEnv, DiTTrajectory, Sample

CANVASES = ((768, 1344), (768, 768))
LENGTHS = (96, 192)


class _Image(TrainPipelineConfig):
    """An image family that renders any canvas on its 16-pixel grid, as qwen_image does."""

    supports_mixed_resolution = True
    resolution_granularity = 16


class _Video(_Image):
    supports_mixed_num_frames = True


class _LengthsAlone(TrainPipelineConfig):
    """A video family that trains at the run's canvas but reads each sample's length."""

    supports_mixed_num_frames = True


class _AlignsUp(TrainPipelineConfig):
    """An engine that snaps a request up to its own frame grid, as H3's does."""

    @classmethod
    def rendered_num_frames(cls, num_frames: int) -> int:
        return num_frames + (5 - num_frames) % 17


def _args(canvases=CANVASES, canvas_weights=None, lengths=LENGTHS, length_weights=None, rollout_seed=0):
    """What arg validation leaves on args, and the run's own 16:9 canvas."""
    return Namespace(
        rollout_seed=rollout_seed,
        diffusion_height=768,
        diffusion_width=1344,
        diffusion_resolution_bucket_list=canvases,
        diffusion_resolution_bucket_weights=canvas_weights,
        diffusion_num_frames_bucket_list=lengths,
        diffusion_num_frames_bucket_weights=length_weights,
    )


def _draws(strategy, args, num=2000):
    return Counter(tuple(strategy(args, Sample(), seed)) for seed in range(num))


# ---------------------------------------------------------------------------
# Frame-count bucket parsing
# ---------------------------------------------------------------------------


def test_frame_buckets_parse_in_order():
    assert parse_num_frames_buckets(" 96, 120 ,192") == [96, 120, 192]
    # repeats are kept for the strategy to judge (arg validation)
    assert parse_num_frames_buckets("120,120,192") == [120, 120, 192]


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("", "is required"),
        ("96,abc", "must be an integer"),
        ("96,0", "must be positive"),
    ],
)
def test_bad_frame_buckets_are_rejected(raw, match):
    with pytest.raises(ValueError, match=match):
        parse_num_frames_buckets(raw)


def test_frame_weights_are_normalized_and_name_their_flag():
    assert parse_num_frames_weights("2,1,1", 3) == [0.5, 0.25, 0.25]
    assert parse_num_frames_weights(None, 3) is None
    with pytest.raises(ValueError, match="--diffusion-num-frames-weights has 2 entries for 3"):
        parse_num_frames_weights("1,1", 3)


# ---------------------------------------------------------------------------
# The built-ins
# ---------------------------------------------------------------------------


def test_weighted_num_frames_keeps_the_runs_canvas():
    draws = _draws(weighted_num_frames, _args(length_weights=(0.0, 1.0)))
    assert set(draws) == {(768, 1344, 192)}
    assert set(_draws(weighted_num_frames, _args())) == {(768, 1344, 96), (768, 1344, 192)}


def test_the_product_meets_every_canvas_with_every_length_by_the_weights_product():
    draws = _draws(weighted_product, _args(canvas_weights=(0.75, 0.25), length_weights=(0.5, 0.5)), 4000)

    assert set(draws) == {(*canvas, length) for canvas in CANVASES for length in LENGTHS}
    for (height, width, _length), count in draws.items():
        expected = (0.75 if (height, width) == CANVASES[0] else 0.25) * 0.5
        assert count / 4000 == pytest.approx(expected, abs=0.03)


def test_the_product_draws_the_canvas_weighted_resolution_draws():
    # switching a run from weighted_resolution to the product keeps every group's canvas
    args = _args()
    for seed in range(64):
        assert weighted_product(args, Sample(), seed)[:2] == weighted_resolution(args, Sample(), seed)


def test_pairs_keep_their_canvas_and_length_together():
    draws = _draws(weighted_paired, _args(canvas_weights=(0.25, 0.75)), 4000)

    assert set(draws) == {(768, 1344, 96), (768, 768, 192)}
    assert draws[(768, 768, 192)] / 4000 == pytest.approx(0.75, abs=0.03)


# h3.md's example: 5 s on both wide canvases, 8 s on the square one
SHARED_LENGTH = dict(canvases=((768, 1344), (1344, 768), (768, 768)), lengths=(120, 120, 192))
SHARED_LENGTH_SHAPES = {(768, 1344, 120), (1344, 768, 120), (768, 768, 192)}


def test_pairs_may_share_a_canvas_or_a_length():
    assert set(_draws(weighted_paired, _args(**SHARED_LENGTH))) == SHARED_LENGTH_SHAPES
    taken = _by_group(balanced_paired, _args(**SHARED_LENGTH), 4 * 3)
    assert all(set(taken[start : start + 3]) == SHARED_LENGTH_SHAPES for start in range(0, len(taken), 3))


@pytest.mark.parametrize("strategy", [weighted_num_frames, weighted_product, weighted_paired])
def test_a_built_in_draw_is_reproducible(strategy):
    args = _args()
    assert [strategy(args, Sample(), seed) for seed in range(16)] == [
        strategy(args, Sample(), seed) for seed in range(16)
    ]


def _by_group(strategy, args, num_groups):
    """What consecutive prompt groups take, numbered as the data source numbers them across the run."""
    return [tuple(strategy(args, Sample(group_index=index), seed=index)) for index in range(num_groups)]


PRODUCT = [(768, 1344, 96), (768, 1344, 192), (768, 768, 96), (768, 768, 192)]


@pytest.mark.parametrize(
    ("strategy", "buckets"),
    [
        (balanced_resolution, [(768, 1344), (768, 768)]),
        (balanced_num_frames, [(768, 1344, 96), (768, 1344, 192)]),
        (balanced_product, PRODUCT),
        (balanced_paired, [(768, 1344, 96), (768, 768, 192)]),
    ],
)
def test_balanced_takes_every_bucket_once_per_cycle(strategy, buckets):
    taken = _by_group(strategy, _args(), 8 * len(buckets))
    cycles = [taken[start : start + len(buckets)] for start in range(0, len(taken), len(buckets))]
    assert all(sorted(cycle) == sorted(buckets) for cycle in cycles)


def test_balanced_shuffles_each_cycle_and_reproduces_it():
    taken = _by_group(balanced_product, _args(), 8 * len(PRODUCT))
    orders = {tuple(taken[start : start + len(PRODUCT)]) for start in range(0, len(taken), len(PRODUCT))}
    assert len(orders) > 1
    # the order follows --rollout-seed and the group index alone: a resumed run carries on, the group seed is unused
    assert taken == _by_group(balanced_product, _args(), 8 * len(PRODUCT))
    assert balanced_product(_args(), Sample(group_index=6), seed=0) == balanced_product(
        _args(), Sample(group_index=6), seed=99
    )
    assert taken != _by_group(balanced_product, _args(rollout_seed=1), 8 * len(PRODUCT))


def test_balanced_does_not_line_up_with_a_fixed_train_layout():
    """The H3 DMD2 smoke: 8 single-sample groups per rollout over 4 ranks and 2 critic steps, so the student steps on
    the odd groups of each rollout only. A fixed order over these 4 shapes gave the student 192 frames alone."""
    taken = _by_group(balanced_product, _args(), 8 * 16)
    student = {shape for index, shape in enumerate(taken) if index % 2 == 1}
    assert student == set(PRODUCT)


@pytest.mark.parametrize(
    ("metadata", "shape"),
    [
        ({"height": 768, "width": 768, "num_frames": 192}, RolloutShape(768, 768, 192)),
        # a missing length keeps the run's; a missing canvas side keeps --diffusion-height / --diffusion-width
        ({"height": 1344, "width": 768}, RolloutShape(1344, 768, None)),
        ({"num_frames": 96}, RolloutShape(768, 1344, 96)),
        ({}, RolloutShape(768, 1344, None)),
    ],
)
def test_metadata_shape_reads_the_dataset_row(metadata, shape):
    assert metadata_shape(_args(), Sample(metadata=metadata), seed=0) == shape


def test_a_metadata_shape_the_family_rejects_fails_before_the_request():
    # the row's values pass through as they are, so a float side fails the integer check, not a silent floor
    sample = Sample(prompt="p", metadata={"height": 768.5})
    with pytest.raises(TypeError):
        apply_shape_strategy(
            _args(),
            [sample],
            {},
            shape_strategy_fn=metadata_shape,
            train_pipeline_config_cls=_Video,
            seed=0,
        )


# ---------------------------------------------------------------------------
# One shape for the whole group
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("drawn", "shape"),
    [
        ((768, 768, 192), RolloutShape(768, 768, 192)),
        (RolloutShape(768, 768, 192), RolloutShape(768, 768, 192)),
        ((np.int64(768), np.int64(768), np.int64(192)), RolloutShape(768, 768, 192)),
        # a strategy may name the fields and keep the run's length
        (RolloutShape(768, 768), RolloutShape(768, 768, None)),
        ((768, 768), RolloutShape(768, 768, None)),
    ],
)
def test_a_drawn_shape_reaches_the_request_and_every_sample(drawn, shape):
    group = [Sample(prompt="p") for _ in range(3)]
    sampling_params = {"height": 768, "width": 1344, "num_frames": 120}

    result = apply_shape_strategy(
        Namespace(),
        group,
        sampling_params,
        shape_strategy_fn=lambda args, sample, seed: drawn,
        train_pipeline_config_cls=_Video,
        seed=0,
    )

    assert result == shape
    expected_frames = 120 if shape.num_frames is None else shape.num_frames
    assert (sampling_params["height"], sampling_params["width"], sampling_params["num_frames"]) == (
        768,
        768,
        expected_frames,
    )
    assert [(sample.height, sample.width, sample.num_frames) for sample in group] == [tuple(shape)] * 3


@pytest.mark.parametrize("drawn", [(768, 768, 120.5), (768, 768, "120")])
def test_a_length_must_be_an_integer(drawn):
    with pytest.raises(TypeError):
        apply_shape_strategy(
            Namespace(),
            [Sample()],
            {},
            shape_strategy_fn=lambda args, sample, seed: drawn,
            train_pipeline_config_cls=_Video,
            seed=0,
        )


@pytest.mark.parametrize("drawn", [(768,), (768, 768, 120, 1)])
def test_a_shape_has_two_or_three_fields(drawn):
    with pytest.raises(ValueError, match=r"a shape is \(height, width\) or \(height, width, num_frames\)"):
        apply_shape_strategy(
            Namespace(),
            [Sample()],
            {},
            shape_strategy_fn=lambda args, sample, seed: drawn,
            train_pipeline_config_cls=_Video,
            seed=0,
        )


@pytest.mark.parametrize(
    ("config", "num_frames", "match"),
    [
        # an image family trains at one frame count
        (_Image, 120, "trains at one frame count"),
        # the family's own check: the default takes any positive count
        (_Video, 0, "gives 0 frames"),
    ],
)
def test_a_length_the_family_rejects_fails_before_the_request(config, num_frames, match):
    group = [Sample(prompt="p")]
    sampling_params = {"height": 768, "width": 1344, "num_frames": 120}

    def custom(args, sample, seed):
        return (768, 768, num_frames)

    with pytest.raises(ValueError, match=f"shape strategy custom .*{match}"):
        apply_shape_strategy(
            Namespace(),
            group,
            sampling_params,
            shape_strategy_fn=custom,
            train_pipeline_config_cls=config,
            seed=0,
        )
    # the canvas passed its check, but nothing was written
    assert sampling_params == {"height": 768, "width": 1344, "num_frames": 120}
    assert (group[0].height, group[0].num_frames) == (None, None)


# ---------------------------------------------------------------------------
# A family with lengths alone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", [weighted_num_frames, balanced_num_frames])
def test_a_family_with_lengths_alone_takes_the_runs_canvas_as_no_draw(strategy):
    group = [Sample(prompt="p") for _ in range(2)]
    sampling_params = {"height": 768, "width": 1344, "num_frames": 120}

    shape = apply_shape_strategy(
        _args(),
        group,
        sampling_params,
        shape_strategy_fn=strategy,
        train_pipeline_config_cls=_LengthsAlone,
        seed=0,
    )

    # the canvas is not checked (the family has no resolution_granularity), written or labeled
    assert shape.num_frames in LENGTHS
    assert sampling_params == {"height": 768, "width": 1344, "num_frames": shape.num_frames}
    assert [(sample.height, sample.width, sample.num_frames) for sample in group] == [
        (None, None, shape.num_frames)
    ] * 2


def test_a_mixed_resolution_family_still_labels_the_runs_canvas():
    group = [Sample(prompt="p")]

    shape = apply_shape_strategy(
        _args(),
        group,
        {},
        shape_strategy_fn=weighted_num_frames,
        train_pipeline_config_cls=_Video,
        seed=0,
    )

    assert (group[0].height, group[0].width, group[0].num_frames) == (768, 1344, shape.num_frames)


def test_a_family_with_lengths_alone_rejects_another_canvas_before_the_request():
    group = [Sample(prompt="p")]
    sampling_params = {"height": 768, "width": 1344, "num_frames": 120}

    def custom(args, sample, seed):
        return (768, 768, 96)

    with pytest.raises(
        ValueError,
        match=r"shape strategy custom returned 768x768, but _LengthsAlone trains at the run's 768x1344 "
        r"\(supports_mixed_resolution=False\)",
    ):
        apply_shape_strategy(
            _args(),
            group,
            sampling_params,
            shape_strategy_fn=custom,
            train_pipeline_config_cls=_LengthsAlone,
            seed=0,
        )
    assert sampling_params == {"height": 768, "width": 1344, "num_frames": 120}
    assert (group[0].height, group[0].width, group[0].num_frames) == (None, None, None)


class _LogProbIsThePrediction:
    """sde_step_logprob stub: a pair's new log-prob is the first element of its prediction."""

    def sde_step_logprob(self, pred, latents, *, prev_sample, noise_level, sigmas, next_sigmas, sigma_max):
        log_prob = pred.reshape(pred.shape[0], -1)[:, 0]
        ones = torch.ones_like(log_prob)
        return SdeStepOutput(
            prev_sample=prev_sample, log_prob=log_prob, prev_mean=pred, std_dev_t=ones, noise_std=ones
        )


@pytest.mark.parametrize("metadata", [{}, {"num_frames": 96}])
def test_a_family_with_lengths_alone_trains_a_group_that_drew_no_length(metadata):
    """metadata_shape at a row without num_frames draws nothing on a family with lengths alone, so its pairs carry no
    label and no rollout log-prob. A Flow-GRPO micro-batch of them prepares and scores although the run declares length
    buckets; a row that names one still feeds its bucket's drift."""
    num_steps, sde_steps = 4, [1, 2]
    sample = Sample(
        index=0,
        prompt="p",
        metadata=metadata,
        rollout_log_probs=torch.linspace(-1.0, -2.0, num_steps),
        denoising_env=DenoisingEnv(),
        dit_trajectory=DiTTrajectory(
            latents=torch.randn(num_steps + 1, 2, 3),
            timesteps=torch.linspace(900.0, 0.0, num_steps + 1),
            sigmas=torch.linspace(0.9, 0.0, num_steps + 1),
        ),
        train_metadata={"sde_step_indices": sde_steps},
    )
    apply_shape_strategy(
        _args(),
        [sample],
        {"height": 768, "width": 1344, "num_frames": 120},
        shape_strategy_fn=metadata_shape,
        train_pipeline_config_cls=_LengthsAlone,
        seed=0,
    )
    pairs = expand_samples_to_train_pairs(
        SimpleNamespace(primary_stream="visual", forward_extra_streams=[]), [sample], [0.5], [0.5]
    )["train_data"]
    drawn = "num_frames" in metadata
    assert all(("log_prob_rollout" in pair) == drawn for pair in pairs)
    check_single_shape(pairs)

    args = SimpleNamespace(
        # prepare
        diffusion_adv_clip_max=5.0,
        diffusion_guidance_scale=1.0,
        diffusion_true_cfg_scale=None,
        # what arg validation leaves for a family with lengths alone
        diffusion_resolution_bucket_list=(),
        diffusion_num_frames_bucket_list=LENGTHS,
        # loss
        diffusion_clip_range=1e-4,
        diffusion_noise_level={"visual": 1.0},
        sde_step_backend_path={"visual": "a backend"},
        diffusion_kl_beta={"visual": 0.0},
        diffusion_log_prob_weight=None,
        diffusion_score_centering=False,
    )
    config = SimpleNamespace(
        cfg_batching=False,
        process_timestep_as_input=lambda timesteps: timesteps / 1000.0,
        prepare_cond_kwargs=lambda cond, device: {},
        collate_cond_for_sample_batch=lambda conds, device, pad_to_len=None: {},
    )
    ctx = SimpleNamespace(
        args=args,
        device=torch.device("cpu"),
        train_pipeline_config=config,
        models={"dit": object()},
        sde_backends={"visual": _LogProbIsThePrediction()},
    )

    prepared = flow_grpo_batch(ctx, pairs, microbatch_id=0, optim_step_idx=0)
    assert (prepared.extras["log_prob_rollout"] is not None) == drawn

    metrics = new_metric_buffer(None, torch.device("cpu"), ["dit"], num_frames=LENGTHS)
    flow_grpo_loss_formula(
        ctx,
        pairs,
        prepared,
        new_pred={"visual": torch.zeros_like(prepared.latents["visual"])},
        old_pred=None,
        ref_pred=None,
        metrics=metrics,
        optim_step_idx=0,
        train_output_inputs=[],
    )
    out = metrics.reduce()

    # the new log-prob is 0, so each drift is the mean |rollout log-prob| over the SDE steps
    rollout_drift = sample.rollout_log_probs[sde_steps].abs().mean().item()
    assert out["log_prob_mean_abs_diff"] == pytest.approx(rollout_drift)
    if drawn:
        assert out["log_prob_mean_abs_diff_frames_96"] == pytest.approx(rollout_drift)
    else:
        assert not [key for key in out if "_frames_" in key]


# ---------------------------------------------------------------------------
# The decoded media is checked
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "num_frames", "rendered", "ok"),
    [
        (_Video, 120, 120, True),
        (_Video, 120, 96, False),
        # 120 frames snap up to 124 on a 17n+5 grid
        (_AlignsUp, 120, 124, True),
        (_AlignsUp, 120, 120, False),
    ],
)
def test_a_decoded_output_must_have_the_drawn_length(config, num_frames, rendered, ok):
    sample = Sample(prompt="p", generated_output=torch.zeros(3, rendered, 8, 16))
    sample.num_frames = num_frames
    if ok:
        check_generated_num_frames([sample], config)
    else:
        with pytest.raises(ValueError, match=f"returned {rendered} frames for a {num_frames}-frame request"):
            check_generated_num_frames([sample], config)


def test_an_undrawn_or_undecoded_sample_is_not_checked():
    # a fixed-length run, and an engine that skipped the decode (no reward reads the media)
    fixed = Sample(prompt="p", generated_output=torch.zeros(3, 7, 8, 16))
    undecoded = Sample(prompt="p")
    undecoded.num_frames = 120
    check_generated_num_frames([fixed, undecoded], None)


async def test_a_training_group_draws_its_shape_and_eval_does_not(monkeypatch):
    seen = []

    def budget(args, sample, seed):
        # one function trades canvas against length: the square canvas runs longer
        return (768, 768, 192) if sample.group_index == 3 else (768, 1344, 96)

    async def generate(args, microgroup, sampling_params, evaluation=False):
        seen.append(
            (
                evaluation,
                (sampling_params["height"], sampling_params["width"], sampling_params["num_frames"]),
                [sample.num_frames for sample in microgroup],
            )
        )
        return microgroup

    async def reward(args, samples):
        return [1.0] * len(samples)

    state = SimpleNamespace(
        semaphore=asyncio.Semaphore(1),
        dp_rank_context=contextlib.nullcontext,
        shape_strategy_fn=budget,
        train_pipeline_config_cls=_Video,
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
        rollout_microgroup_size=1,
        custom_rm_path=None,
        loss_type="policy_loss",
        primary_stream="visual",
        rm_type=None,
        reward_key=None,
        eval_reward_key=None,
        reward_specs={},
        eval_reward_specs=None,
    )
    run_shape = {"height": 768, "width": 1344, "num_frames": 120}

    await rollout_module.generate_and_rm_group(args, [Sample(index=i, group_index=3) for i in (0, 1)], dict(run_shape))
    await rollout_module.generate_and_rm_group(args, [Sample(index=i, group_index=5) for i in (0, 1)], dict(run_shape))
    await rollout_module.generate_and_rm_group(
        args, [Sample(index=i, group_index=4) for i in (0, 1)], dict(run_shape), evaluation=True
    )

    # every microgroup of a training group takes the one draw; eval keeps the run's shape
    assert seen == [
        (False, (768, 768, 192), [192]),
        (False, (768, 768, 192), [192]),
        (False, (768, 1344, 96), [96]),
        (False, (768, 1344, 96), [96]),
        (True, (768, 1344, 120), [None]),
        (True, (768, 1344, 120), [None]),
    ]
