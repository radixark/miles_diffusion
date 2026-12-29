"""DMD2 rollout samples -> train pairs.

    stop_at_random_step request (stop = i, return [i, i+1]) ──► engine runs steps 0..i, step i goes to sigma 0
      per rolled-out stream (the primary one at the sample's top level, the others in sample.extra_streams):
      dit_trajectory.latents             [x_i, x0_i]   (x0_i = the student's x0 prediction at step i)
      dit_trajectory.latent_step_indices [i, i+1]
      dit_trajectory.sigmas              [sigma_0 .. sigma_i, 0]
                │
    expand_samples_to_train_pairs ──► one pair per sample:
      latent = x_i, x0 = x0_i, timestep = timesteps[i], sigma = sigma_i, each keyed by stream; step_index = i,
      denoising_env, sample_index, prompt; rewards are ignored
    A trajectory that did not stop at its first returned step is rejected, and so are streams stopped at
    different steps.
    Under a shape strategy a pair carries its sample's (height, width) as resolution, under
    --diffusion-num-frames-buckets its frame count as num_frames; otherwise neither.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest
import torch

from miles.ray.data_conversion_hub import conversion_labels_rollout_shape
from miles.ray.data_conversion_hub.dmd2 import expand_samples_to_train_pairs
from miles.utils.types import DenoisingEnv, DiTTrajectory, RolloutStreamData, Sample

FULL_SIGMAS = [1.0, 0.75, 0.5, 0.25, 0.0]
FULL_TIMESTEPS = [1000.0, 750.0, 500.0, 250.0]
# The audio stream reads the same steps through its own shift.
AUDIO_SIGMAS = [1.0, 0.6, 0.3, 0.1, 0.0]
AUDIO_TIMESTEPS = [1000.0, 600.0, 300.0, 100.0]

VISUAL_ONLY = Namespace(primary_stream="visual", forward_extra_streams=[])
VISUAL_AND_AUDIO = Namespace(primary_stream="visual", forward_extra_streams=["audio"])


def _stopped_trajectory(value, step, sigmas=FULL_SIGMAS, timesteps=FULL_TIMESTEPS, shape=(2, 3)):
    return DiTTrajectory(
        latents=torch.stack([torch.full(shape, float(value)), torch.full(shape, -float(value))]),
        timesteps=torch.tensor(timesteps[: step + 1]),
        sigmas=torch.tensor(sigmas[: step + 1] + [0.0]),
        latent_step_indices=torch.tensor([step, step + 1]),
    )


def _stopped_sample(index, step, audio_step=None):
    sample = Sample(
        index=index,
        prompt=f"prompt {index}",
        denoising_env=DenoisingEnv(),
        dit_trajectory=_stopped_trajectory(index, step),
    )
    if audio_step is not None:
        audio = _stopped_trajectory(100 + index, audio_step, AUDIO_SIGMAS, AUDIO_TIMESTEPS, shape=(5,))
        sample.extra_streams = {"audio": RolloutStreamData(dit_trajectory=audio)}
    return sample


def test_each_stopped_sample_becomes_one_pair():
    samples = [_stopped_sample(10, 0), _stopped_sample(11, 2)]

    pairs = expand_samples_to_train_pairs(VISUAL_ONLY, samples, {"visual": [0.0, 0.0]}, {"visual": [0.0, 0.0]})[
        "train_data"
    ]

    assert [pair["sample_index"] for pair in pairs] == [10, 11]
    assert [pair["step_index"] for pair in pairs] == [0, 2]
    assert [pair["sigma"] for pair in pairs] == [{"visual": torch.tensor(1.0)}, {"visual": torch.tensor(0.5)}]
    assert [pair["timestep"] for pair in pairs] == [{"visual": torch.tensor(1000.0)}, {"visual": torch.tensor(500.0)}]
    assert torch.equal(pairs[1]["latent"]["visual"], torch.full((2, 3), 11.0))
    assert torch.equal(pairs[1]["x0"]["visual"], torch.full((2, 3), -11.0))
    assert pairs[1]["denoising_env"] is samples[1].denoising_env
    assert pairs[1]["prompt"] == "prompt 11"


def test_every_stream_of_the_run_is_read_at_its_own_time():
    (pair,) = expand_samples_to_train_pairs(
        VISUAL_AND_AUDIO, [_stopped_sample(11, 2, audio_step=2)], {"joint": [0.0]}, {"joint": [0.0]}
    )["train_data"]

    assert pair["step_index"] == 2
    assert pair["sigma"] == {"visual": torch.tensor(0.5), "audio": torch.tensor(0.3)}
    assert pair["timestep"] == {"visual": torch.tensor(500.0), "audio": torch.tensor(300.0)}
    assert torch.equal(pair["latent"]["audio"], torch.full((5,), 111.0))
    assert torch.equal(pair["x0"]["audio"], torch.full((5,), -111.0))
    assert torch.equal(pair["x0"]["visual"], torch.full((2, 3), -11.0))


def test_streams_stopped_at_different_steps_are_rejected():
    """One pair has one step_index: keeping one stream's would file the pair's metrics under the wrong step."""
    with pytest.raises(ValueError, match="stopped its streams at different steps: {'visual': 2, 'audio': 1}"):
        expand_samples_to_train_pairs(
            VISUAL_AND_AUDIO, [_stopped_sample(10, 2, audio_step=1)], {"joint": [0.0]}, {"joint": [0.0]}
        )


def test_full_trajectory_is_rejected():
    sample = _stopped_sample(10, 1)
    sample.dit_trajectory.latent_step_indices = None
    with pytest.raises(ValueError, match="stop_at_random_step"):
        expand_samples_to_train_pairs(VISUAL_ONLY, [sample], {"visual": [0.0]}, {"visual": [0.0]})


def test_trajectory_that_runs_past_its_returned_step_is_rejected():
    sample = _stopped_sample(10, 1)
    sample.dit_trajectory.sigmas = torch.tensor(FULL_SIGMAS)
    with pytest.raises(ValueError, match="stopped at its first returned step"):
        expand_samples_to_train_pairs(VISUAL_ONLY, [sample], {"visual": [0.0]}, {"visual": [0.0]})


def test_a_pair_carries_its_drawn_resolution():
    drawn, fixed = _stopped_sample(10, 1), _stopped_sample(11, 2)
    drawn.height, drawn.width = 1344, 768

    pairs = expand_samples_to_train_pairs(VISUAL_ONLY, [drawn, fixed], {"visual": [0.0, 0.0]}, {"visual": [0.0, 0.0]})[
        "train_data"
    ]

    assert pairs[0]["resolution"] == (1344, 768)
    # a fixed-resolution run writes no label
    assert "resolution" not in pairs[1]


def test_a_pair_carries_its_drawn_frame_count():
    drawn, fixed = _stopped_sample(10, 1), _stopped_sample(11, 2)
    drawn.num_frames = 192

    pairs = expand_samples_to_train_pairs(VISUAL_ONLY, [drawn, fixed], {"visual": [0.0, 0.0]}, {"visual": [0.0, 0.0]})[
        "train_data"
    ]

    assert pairs[0]["num_frames"] == 192 and "resolution" not in pairs[0]
    assert "num_frames" not in pairs[1]


def test_the_conversion_declares_that_it_labels_its_pairs():
    assert conversion_labels_rollout_shape(expand_samples_to_train_pairs)
