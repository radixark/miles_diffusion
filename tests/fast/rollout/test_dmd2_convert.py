"""DMD2 rollout samples -> train pairs.

    stop_at_random_step request (stop = i, return [i, i+1]) ──► engine runs steps 0..i, step i goes to sigma 0
      dit_trajectory.latents             [x_i, x0_i]   (x0_i = the student's x0 prediction at step i)
      dit_trajectory.latent_step_indices [i, i+1]
      dit_trajectory.sigmas              [sigma_0 .. sigma_i, 0]
                │
    expand_samples_to_train_pairs ──► one pair per sample:
      latent = x_i, x0 = x0_i, timestep = timesteps[i], sigma = sigma_i, each keyed by latent stream and read from
      that stream's own trajectory; step_index = i, denoising_env, sample_index, prompt; rewards are ignored
    A trajectory that did not stop at its first returned step is rejected, and so are streams stopped at different
    steps or a stream of the run the response lacks.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest
import torch

from miles.ray.data_conversion_hub.dmd2 import expand_samples_to_train_pairs
from miles.utils.types import DenoisingEnv, DiTTrajectory, RolloutStreamData, Sample

FULL_SIGMAS = [1.0, 0.75, 0.5, 0.25, 0.0]
FULL_TIMESTEPS = [1000.0, 750.0, 500.0, 250.0]
# The side stream runs its own grid over the same steps.
SIDE_SIGMAS = [1.0, 0.6, 0.3, 0.1, 0.0]
ARGS = Namespace(primary_stream="main", extra_streams=[])
TWO_STREAM_ARGS = Namespace(primary_stream="main", extra_streams=["side"])


def _stopped_sample(index, step):
    return Sample(
        index=index,
        prompt=f"prompt {index}",
        denoising_env=DenoisingEnv(),
        dit_trajectory=DiTTrajectory(
            latents=torch.stack([torch.full((2, 3), float(index)), torch.full((2, 3), -float(index))]),
            timesteps=torch.tensor(FULL_TIMESTEPS[: step + 1]),
            sigmas=torch.tensor(FULL_SIGMAS[: step + 1] + [0.0]),
            latent_step_indices=torch.tensor([step, step + 1]),
        ),
    )


def test_each_stopped_sample_becomes_one_pair():
    samples = [_stopped_sample(10, 0), _stopped_sample(11, 2)]

    pairs = expand_samples_to_train_pairs(ARGS, samples, [0.0, 0.0], [0.0, 0.0])["train_data"]

    assert [pair["sample_index"] for pair in pairs] == [10, 11]
    assert [pair["step_index"] for pair in pairs] == [0, 2]
    assert [pair["sigma"] for pair in pairs] == [{"main": 1.0}, {"main": 0.5}]
    assert [pair["timestep"] for pair in pairs] == [{"main": 1000.0}, {"main": 500.0}]
    assert torch.equal(pairs[1]["latent"]["main"], torch.full((2, 3), 11.0))
    assert torch.equal(pairs[1]["x0"]["main"], torch.full((2, 3), -11.0))
    # A view of the trajectory would pickle the whole two-row block into each field.
    for key in ("latent", "x0"):
        own = pairs[1][key]["main"].untyped_storage()
        assert own.data_ptr() != samples[1].dit_trajectory.latents.untyped_storage().data_ptr()
        assert own.nbytes() == pairs[1][key]["main"].numel() * 4
    assert pairs[1]["denoising_env"] is samples[1].denoising_env
    assert pairs[1]["prompt"] == "prompt 11"


def test_full_trajectory_is_rejected():
    sample = _stopped_sample(10, 1)
    sample.dit_trajectory.latent_step_indices = None
    with pytest.raises(ValueError, match="stop_at_random_step"):
        expand_samples_to_train_pairs(ARGS, [sample], [0.0], [0.0])


def test_trajectory_that_runs_past_its_returned_step_is_rejected():
    sample = _stopped_sample(10, 1)
    sample.dit_trajectory.sigmas = torch.tensor(FULL_SIGMAS)
    with pytest.raises(ValueError, match="stopped at its first returned step"):
        expand_samples_to_train_pairs(ARGS, [sample], [0.0], [0.0])


def _two_stream_sample(index, step, side_step=None):
    side_step = step if side_step is None else side_step
    sample = _stopped_sample(index, step)
    sample.extra_streams["side"] = RolloutStreamData(
        dit_trajectory=DiTTrajectory(
            latents=torch.stack([torch.full((5,), 100.0 + index), torch.full((5,), -100.0 - index)]),
            timesteps=torch.tensor([1000.0 * sigma for sigma in SIDE_SIGMAS[: side_step + 1]]),
            sigmas=torch.tensor(SIDE_SIGMAS[: side_step + 1] + [0.0]),
            latent_step_indices=torch.tensor([side_step, side_step + 1]),
        )
    )
    return sample


def test_every_stream_of_the_run_enters_the_pair_from_its_own_trajectory():
    [pair] = expand_samples_to_train_pairs(TWO_STREAM_ARGS, [_two_stream_sample(11, 2)], [0.0], [0.0])["train_data"]

    assert pair["step_index"] == 2
    assert {name: float(sigma) for name, sigma in pair["sigma"].items()} == pytest.approx({"main": 0.5, "side": 0.3})
    assert {name: float(t) for name, t in pair["timestep"].items()} == pytest.approx({"main": 500.0, "side": 300.0})
    assert torch.equal(pair["latent"]["side"], torch.full((5,), 111.0))
    assert torch.equal(pair["x0"]["side"], torch.full((5,), -111.0))
    assert torch.equal(pair["x0"]["main"], torch.full((2, 3), -11.0))


def test_streams_stopped_at_different_steps_are_rejected():
    with pytest.raises(ValueError, match="another stream at step 2"):
        expand_samples_to_train_pairs(TWO_STREAM_ARGS, [_two_stream_sample(11, 2, side_step=1)], [0.0], [0.0])


def test_a_stream_of_the_run_the_response_lacks_is_rejected():
    with pytest.raises(ValueError, match="no rollout data for the extra streams"):
        expand_samples_to_train_pairs(TWO_STREAM_ARGS, [_stopped_sample(11, 2)], [0.0], [0.0])
