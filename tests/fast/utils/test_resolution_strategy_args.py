"""A mixed-resolution rollout is only accepted where the training side can replay it."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import logging
import sys
from argparse import Namespace

import pytest

from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig, _warn_unverified_canvas
from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.utils.arguments import validate_resolution_strategy

WEIGHTED_BUCKETS = "miles.rollout.resolution_strategy_hub.weighted_buckets"
SDE_WINDOW = "miles.rollout.step_strategy_hub.sde_window"
EPOCH_CHOICE = "miles.rollout.step_strategy_hub.epoch_global_random_choice"
DMD2 = "miles.ray.data_conversion_hub.dmd2.expand_samples_to_train_pairs"
H3_BUCKETS = "768x1344,1344x768,768x768"


class _MixedResolutionConfig(TrainPipelineConfig):
    supports_mixed_resolution = True
    resolution_granularity = 16


class _MixedResolution32Config(TrainPipelineConfig):
    supports_mixed_resolution = True
    resolution_granularity = 32


class _MissingGranularityConfig(TrainPipelineConfig):
    supports_mixed_resolution = True
    resolution_granularity = None


class _FixedResolutionConfig(TrainPipelineConfig):
    supports_mixed_resolution = False
    resolution_granularity = None


def _args(**overrides):
    # Default mirrors the 5-GPU recipe: 32 groups x 16 samples, 4 DP ranks, 2 optim steps, 2 SDE steps -> 8 pairs/group/rank.
    values = dict(
        custom_expand_samples_to_train_pairs_path=None,
        custom_convert_samples_to_train_data_path=None,
        diffusion_resolution_strategy_path=WEIGHTED_BUCKETS,
        diffusion_resolution_buckets="512x512,672x384,384x672",
        diffusion_resolution_weights=None,
        diffusion_step_strategy_path=SDE_WINDOW,
        diffusion_num_sde_steps=2,
        diffusion_sde_candidate_steps=None,
        rollout_batch_size=32,
        n_samples_per_prompt=16,
        global_batch_size=256,
        num_steps_per_rollout=2,
        actor_num_gpus_per_node=4,
        actor_num_nodes=1,
        sequence_parallel_size=1,
        train_dp_split_mode="stride",
        micro_batch_size=1,
        micro_batch_size_sample=None,
        micro_batch_size_tstep=None,
    )
    values.update(overrides)
    return Namespace(**values)


def test_accepts_a_family_that_declares_mixed_resolution():
    validate_resolution_strategy(_args(), _MixedResolutionConfig)


def test_no_strategy_checks_nothing():
    # a fixed-resolution family with a wide micro-batch stays valid
    validate_resolution_strategy(
        _args(diffusion_resolution_strategy_path=None, micro_batch_size=8), _FixedResolutionConfig
    )


@pytest.mark.parametrize(
    "overrides, cfg_cls, match",
    [
        (dict(), _FixedResolutionConfig, "supports_mixed_resolution=False"),
        (dict(), _MissingGranularityConfig, "positive resolution_granularity"),
        (dict(diffusion_resolution_buckets="512x496"), _MixedResolution32Config, "multiple of 32"),
        (dict(micro_batch_size=16), _MixedResolutionConfig, "divide the 8 train pairs"),
        (dict(micro_batch_size=3), _MixedResolutionConfig, "divide the 8 train pairs"),
        (
            dict(micro_batch_size=8, micro_batch_size_sample=8, micro_batch_size_tstep=1),
            _MixedResolutionConfig,
            "divide the 4 samples",
        ),
        (
            dict(micro_batch_size=3, micro_batch_size_sample=3, micro_batch_size_tstep=1),
            _MixedResolutionConfig,
            "divide the 4 samples",
        ),
        (
            dict(train_dp_split_mode="contiguous", micro_batch_size=64),
            _MixedResolutionConfig,
            "divide the 32 train pairs",
        ),
        (
            dict(
                rollout_batch_size=4,
                n_samples_per_prompt=6,
                global_batch_size=24,
                num_steps_per_rollout=1,
                micro_batch_size=4,
            ),
            _MixedResolutionConfig,
            "divide the 2 train pairs",
        ),
        (dict(diffusion_resolution_buckets=None), _MixedResolutionConfig, "needs --diffusion-resolution-buckets"),
        (dict(diffusion_resolution_buckets="512x500"), _MixedResolutionConfig, "multiple of 16"),
        (dict(diffusion_resolution_weights="1,1"), _MixedResolutionConfig, "one weight per bucket"),
    ],
)
def test_rejects_rollouts_training_cannot_replay(overrides, cfg_cls, match):
    with pytest.raises(ValueError, match=match):
        validate_resolution_strategy(_args(**overrides), cfg_cls)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(micro_batch_size=8),
        dict(micro_batch_size=4),
        dict(micro_batch_size=8, micro_batch_size_sample=4, micro_batch_size_tstep=2),
        dict(micro_batch_size=4, micro_batch_size_sample=2, micro_batch_size_tstep=2),
        dict(train_dp_split_mode="contiguous", micro_batch_size=32),
        dict(
            train_dp_split_mode="contiguous", micro_batch_size=16, micro_batch_size_sample=8, micro_batch_size_tstep=2
        ),
        dict(
            diffusion_step_strategy_path=EPOCH_CHOICE,
            diffusion_num_sde_steps=4,
            diffusion_sde_candidate_steps="1,2",
            micro_batch_size=8,
        ),
        # Custom step strategy: pair count per sample is unknown up front, so the runtime check guards it.
        dict(diffusion_step_strategy_path="miles.utils.misc.load_function", micro_batch_size=16),
    ],
)
def test_aligned_micro_batches_are_accepted(overrides):
    validate_resolution_strategy(_args(**overrides), _MixedResolutionConfig)


def test_a_custom_strategy_needs_no_buckets():
    # buckets belong to weighted_buckets; another strategy may read the resolution off the sample
    validate_resolution_strategy(
        _args(diffusion_resolution_strategy_path="miles.utils.misc.load_function", diffusion_resolution_buckets=None),
        _MixedResolutionConfig,
    )  # the conversion stays the declaring default


def test_weights_without_buckets_are_rejected():
    with pytest.raises(ValueError, match="which is unset"):
        validate_resolution_strategy(
            _args(
                diffusion_resolution_strategy_path="miles.utils.misc.load_function",
                diffusion_resolution_buckets=None,
                diffusion_resolution_weights="2,1,1",
            ),
            _MixedResolutionConfig,
        )


def test_validation_derives_the_declared_buckets():
    args = _args()

    validate_resolution_strategy(args, _MixedResolutionConfig)

    assert args.diffusion_resolution_bucket_list == ((512, 512), (672, 384), (384, 672))


@pytest.mark.parametrize(
    "overrides",
    [
        dict(diffusion_resolution_strategy_path=None),  # fixed resolution
        # a custom strategy free to pick any size declares nothing
        dict(
            diffusion_resolution_strategy_path="miles.utils.misc.load_function",
            diffusion_resolution_buckets=None,
        ),
    ],
)
def test_nothing_is_declared_without_a_bucket_list(overrides):
    args = _args(**overrides)

    validate_resolution_strategy(args, _MixedResolutionConfig)

    assert args.diffusion_resolution_bucket_list == ()


def test_the_default_conversion_labels_its_pairs():
    # unset means Flow-GRPO, which declares it
    validate_resolution_strategy(_args(), _MixedResolutionConfig)


def test_a_conversion_that_does_not_declare_labelling_is_rejected():
    # --loss-type nft selects this; its pairs carry no resolution, which would leave the
    # train-side micro-batch check vacuous
    nft = "miles.ray.data_conversion_hub.nft.expand_samples_to_train_pairs"
    with pytest.raises(ValueError, match="does not label train pairs"):
        validate_resolution_strategy(_args(custom_expand_samples_to_train_pairs_path=nft), _MixedResolutionConfig)


def _dmd2_args(**overrides):
    # The H3 DMD2 recipe: 64 single-sample groups per rollout over 16 DP ranks, 4 pairs per rank.
    values = dict(
        custom_expand_samples_to_train_pairs_path=DMD2,
        diffusion_resolution_buckets=H3_BUCKETS,
        diffusion_step_strategy_path="miles.rollout.step_strategy_hub.stop_at_random_step",
        rollout_batch_size=64,
        n_samples_per_prompt=1,
        global_batch_size=64,
        num_steps_per_rollout=1,
        actor_num_gpus_per_node=8,
        actor_num_nodes=2,
        train_dp_split_mode="contiguous",
    )
    values.update(overrides)
    return _args(**values)


def test_h3_dmd2_takes_h3_canvases():
    args = _dmd2_args()

    validate_resolution_strategy(args, H3TrainPipelineConfig)

    assert args.diffusion_resolution_bucket_list == ((768, 1344), (1344, 768), (768, 768))


def test_an_h3_bucket_off_the_verified_canvases_warns(caplog):
    _warn_unverified_canvas.cache_clear()
    args = _dmd2_args(diffusion_resolution_buckets="768x1344,384x672")

    with caplog.at_level(logging.WARNING):
        validate_resolution_strategy(args, H3TrainPipelineConfig)

    assert args.diffusion_resolution_bucket_list == ((768, 1344), (384, 672))
    assert "384x672 is not an H3 canvas MiniMax verifies; the rollout renders 16:9 at short edge 384" in caplog.text
    assert "768x1344" not in caplog.text


@pytest.mark.parametrize(
    ("bucket", "reason"),
    [
        # on the 16-px grid, so only H3's own 32-px granularity refuses it
        ("720x1280", "multiple of 32"),
        # on the 32-px grid, but no aspect ratio renders it
        ("1344x800", "--diffusion-resolution-buckets 1344x800 gives 1344x800; no H3 aspect ratio renders it"),
    ],
)
def test_a_bucket_h3_does_not_render_is_rejected_at_startup(bucket, reason):
    with pytest.raises(ValueError, match=reason):
        validate_resolution_strategy(
            _dmd2_args(diffusion_resolution_buckets=f"768x768,{bucket}"), H3TrainPipelineConfig
        )


@pytest.mark.parametrize(
    ("overrides", "pairs_per_group"),
    [
        # one sample per prompt: every pair draws its own resolution
        (dict(micro_batch_size=4), 1),
        # four samples per prompt that stride splits over 16 ranks: one per rank again
        (dict(rollout_batch_size=16, n_samples_per_prompt=4, micro_batch_size=4, train_dp_split_mode="stride"), 1),
    ],
)
def test_dmd2_micro_batches_stay_inside_a_group(overrides, pairs_per_group):
    with pytest.raises(ValueError, match=f"divide the {pairs_per_group} train pairs"):
        validate_resolution_strategy(
            _dmd2_args(diffusion_resolution_buckets="512x512,672x384", **overrides), _MixedResolutionConfig
        )


def test_dmd2_micro_batches_of_one_group_are_accepted():
    # contiguous keeps a group's four samples on one rank, so a 4-pair micro-batch is one draw
    validate_resolution_strategy(
        _dmd2_args(
            diffusion_resolution_buckets="512x512,672x384",
            rollout_batch_size=16,
            n_samples_per_prompt=4,
            micro_batch_size=4,
        ),
        _MixedResolutionConfig,
    )


def test_a_conversion_is_unsupported_until_it_declares_itself():
    # the safe default: a conversion that has not thought about resolution is rejected, rather
    # than silently making the train-side check vacuous
    with pytest.raises(ValueError, match="does not label train pairs"):
        validate_resolution_strategy(
            _args(custom_expand_samples_to_train_pairs_path="miles.utils.misc.load_function"),
            _MixedResolutionConfig,
        )


def test_a_declaring_conversion_is_accepted():
    from miles.ray.data_conversion_hub import labels_rollout_resolution

    @labels_rollout_resolution
    def convert(args, samples, rewards, raw_rewards):
        raise NotImplementedError

    sys.modules[__name__].convert = convert
    validate_resolution_strategy(
        _args(custom_expand_samples_to_train_pairs_path=f"{__name__}.convert"), _MixedResolutionConfig
    )


# ---------------------------------------------------------------------------
# Validation must resolve the conversion the way the run will
# ---------------------------------------------------------------------------

FULL_OVERRIDE = "custom_convert_samples_to_train_data_path"
EXPAND_HOOK = "custom_expand_samples_to_train_pairs_path"
NFT = "miles.ray.data_conversion_hub.nft.expand_samples_to_train_pairs"


def test_the_full_override_is_what_gets_checked():
    """RolloutManager returns from --custom-convert-samples-to-train-data-path and never reaches
    the expand hook, so an undeclared full override must be rejected even next to a declared
    one -- and a declared full override must not be rejected for an expand hook that is dead."""
    from miles.ray.data_conversion_hub import labels_rollout_resolution

    @labels_rollout_resolution
    def declared(args, samples):
        raise NotImplementedError

    def undeclared(args, samples):
        raise NotImplementedError

    sys.modules[__name__].declared = declared
    sys.modules[__name__].undeclared = undeclared

    # the dead expand hook does not save an undeclared override, nor condemn a declared one
    with pytest.raises(ValueError, match="does not label train pairs"):
        validate_resolution_strategy(_args(**{FULL_OVERRIDE: f"{__name__}.undeclared"}), _MixedResolutionConfig)
    validate_resolution_strategy(
        _args(**{FULL_OVERRIDE: f"{__name__}.declared", EXPAND_HOOK: NFT}), _MixedResolutionConfig
    )


def test_the_expand_hook_is_checked_when_no_full_override_is_set():
    with pytest.raises(ValueError, match="does not label train pairs"):
        validate_resolution_strategy(_args(**{EXPAND_HOOK: NFT}), _MixedResolutionConfig)
