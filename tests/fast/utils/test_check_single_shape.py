"""A labeled train micro-batch holds pairs of one rollout resolution and one frame count."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import pytest

from miles.utils.train_data_utils import check_single_shape


def test_one_resolution_is_accepted():
    check_single_shape([{"resolution": (672, 384)}] * 4)


def test_unlabeled_pairs_are_accepted():
    check_single_shape([{"latent": None}, {"latent": None}])


def test_a_transposed_resolution_is_rejected():
    with pytest.raises(ValueError, match="mixes rollout resolutions"):
        check_single_shape([{"resolution": (672, 384)}, {"resolution": (384, 672)}])


def test_mixed_frame_counts_are_rejected():
    batch = [{"resolution": (768, 1344), "num_frames": 120}, {"resolution": (768, 1344), "num_frames": 192}]
    with pytest.raises(ValueError, match=r"mixes rollout frame counts \[120, 192\]"):
        check_single_shape(batch)


def test_an_unlabeled_length_beside_a_drawn_one_is_rejected():
    """A pair without num_frames keeps the run's length, which the check does not resolve: it never shares a
    micro-batch with a drawn length, whatever that one names."""
    batch = [{"resolution": (768, 1344)}, {"resolution": (768, 1344), "num_frames": 144}]
    with pytest.raises(ValueError, match=r"mixes rollout frame counts \[144, None\]"):
        check_single_shape(batch)


def test_one_frame_count_is_accepted():
    check_single_shape([{"resolution": (768, 1344), "num_frames": 120}] * 2)


def test_a_fixed_resolution_run_writes_no_labels():
    """The two labels only exist while a strategy draws, so a fixed-resolution run does not
    carry a field per train pair that nothing reads."""
    from types import SimpleNamespace

    import torch

    from miles.ray.data_conversion_hub.flow_grpo import expand_samples_to_train_pairs

    args = SimpleNamespace(primary_stream="visual", forward_extra_streams=[])

    def sample(height=None, width=None, num_frames=None):
        traj = SimpleNamespace(
            latents=torch.zeros(4, 2), timesteps=torch.zeros(4), sigmas=torch.ones(4), latent_step_indices=None
        )
        return SimpleNamespace(
            index=0,
            prompt="p",
            height=height,
            width=width,
            num_frames=num_frames,
            dit_trajectory=traj,
            denoising_env=SimpleNamespace(tag=0),
            rollout_log_probs=torch.zeros(3),
            rollout_debug_tensors=None,
            train_metadata={"sde_step_indices": [0, 1]},
            extra_streams={},
        )

    fixed = expand_samples_to_train_pairs(args, [sample()], {"visual": [1.0]}, {"visual": [1.0]})["train_data"][0]
    assert "resolution" not in fixed and "log_prob_rollout" not in fixed

    drawn = expand_samples_to_train_pairs(args, [sample(672, 384)], {"visual": [1.0]}, {"visual": [1.0]})[
        "train_data"
    ][0]
    assert drawn["resolution"] == (672, 384) and "log_prob_rollout" in drawn

    # a drawn length alone labels the pair and keeps the rollout log-prob its metric reads
    long = expand_samples_to_train_pairs(args, [sample(num_frames=192)], {"visual": [1.0]}, {"visual": [1.0]})[
        "train_data"
    ][0]
    assert long["num_frames"] == 192 and "resolution" not in long and "log_prob_rollout" in long
