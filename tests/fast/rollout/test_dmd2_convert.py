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

    --dmd2-backward-simulation trainer: the request also returns step 0, so latents are [x_0, x_i, x0_i] at
    [0, i, i+1] ([x_0, x0_0] at [0, 1] when i = 0); the pair carries the engine's x_i and x0_i as engine_latent and
    engine_x0, the initial noise as initial_latent and the timesteps and sigmas of steps 0..i as
    trajectory_timesteps and trajectory_sigmas, and no latent or x0, which the student's simulation fills.

    --dmd2-skip-engine-denoising: the request stops at step 0 and returns [x_0] at [0]; the pair takes its stop step
    from the sample's seed (dmd2_stop_step) and steps 0..i of each stream's grid from the family's rollout_step_grids,
    whose step 0 must equal the engine's; it carries no engine x_i or x0.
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

VISUAL_ONLY = Namespace(primary_stream="visual", forward_extra_streams=[], dmd2_backward_simulation="engine", dmd2_skip_engine_denoising=False)
VISUAL_AND_AUDIO = Namespace(
    primary_stream="visual", forward_extra_streams=["audio"], dmd2_backward_simulation="engine",
    dmd2_skip_engine_denoising=False,
)
TRAINER_SIMULATION = Namespace(
    primary_stream="visual", forward_extra_streams=["audio"], dmd2_backward_simulation="trainer",
    dmd2_skip_engine_denoising=False,
)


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

    pairs = expand_samples_to_train_pairs(VISUAL_ONLY, samples, [0.0, 0.0], [0.0, 0.0])["train_data"]

    assert [pair["sample_index"] for pair in pairs] == [10, 11]
    assert [pair["step_index"] for pair in pairs] == [0, 2]
    assert [pair["sigma"] for pair in pairs] == [{"visual": torch.tensor(1.0)}, {"visual": torch.tensor(0.5)}]
    assert [pair["timestep"] for pair in pairs] == [{"visual": torch.tensor(1000.0)}, {"visual": torch.tensor(500.0)}]
    assert torch.equal(pairs[1]["latent"]["visual"], torch.full((2, 3), 11.0))
    assert torch.equal(pairs[1]["x0"]["visual"], torch.full((2, 3), -11.0))
    assert pairs[1]["denoising_env"] is samples[1].denoising_env
    assert pairs[1]["prompt"] == "prompt 11"


def test_every_stream_of_the_run_is_read_at_its_own_time():
    (pair,) = expand_samples_to_train_pairs(VISUAL_AND_AUDIO, [_stopped_sample(11, 2, audio_step=2)], [0.0], [0.0])[
        "train_data"
    ]

    assert pair["step_index"] == 2
    assert pair["sigma"] == {"visual": torch.tensor(0.5), "audio": torch.tensor(0.3)}
    assert pair["timestep"] == {"visual": torch.tensor(500.0), "audio": torch.tensor(300.0)}
    assert torch.equal(pair["latent"]["audio"], torch.full((5,), 111.0))
    assert torch.equal(pair["x0"]["audio"], torch.full((5,), -111.0))
    assert torch.equal(pair["x0"]["visual"], torch.full((2, 3), -11.0))


def test_streams_stopped_at_different_steps_are_rejected():
    """One pair has one step_index: keeping one stream's would file the pair's metrics under the wrong step."""
    with pytest.raises(ValueError, match="stopped its streams at different steps: {'visual': 2, 'audio': 1}"):
        expand_samples_to_train_pairs(VISUAL_AND_AUDIO, [_stopped_sample(10, 2, audio_step=1)], [0.0], [0.0])


def test_full_trajectory_is_rejected():
    sample = _stopped_sample(10, 1)
    sample.dit_trajectory.latent_step_indices = None
    with pytest.raises(ValueError, match="stop_at_random_step"):
        expand_samples_to_train_pairs(VISUAL_ONLY, [sample], [0.0], [0.0])


def test_trajectory_that_runs_past_its_returned_step_is_rejected():
    sample = _stopped_sample(10, 1)
    sample.dit_trajectory.sigmas = torch.tensor(FULL_SIGMAS)
    with pytest.raises(ValueError, match="needs a rollout stopped at its step i"):
        expand_samples_to_train_pairs(VISUAL_ONLY, [sample], [0.0], [0.0])


def test_a_pair_carries_its_drawn_resolution():
    drawn, fixed = _stopped_sample(10, 1), _stopped_sample(11, 2)
    drawn.height, drawn.width = 1344, 768

    pairs = expand_samples_to_train_pairs(VISUAL_ONLY, [drawn, fixed], [0.0, 0.0], [0.0, 0.0])["train_data"]

    assert pairs[0]["resolution"] == (1344, 768)
    # a fixed-resolution run writes no label
    assert "resolution" not in pairs[1]


def test_a_pair_carries_its_drawn_frame_count():
    drawn, fixed = _stopped_sample(10, 1), _stopped_sample(11, 2)
    drawn.num_frames = 192

    pairs = expand_samples_to_train_pairs(VISUAL_ONLY, [drawn, fixed], [0.0, 0.0], [0.0, 0.0])["train_data"]

    assert pairs[0]["num_frames"] == 192 and "resolution" not in pairs[0]
    assert "num_frames" not in pairs[1]


def test_the_conversion_declares_that_it_labels_its_pairs():
    assert conversion_labels_rollout_shape(expand_samples_to_train_pairs)


def _trajectory_from_noise(value, step, sigmas=FULL_SIGMAS, timesteps=FULL_TIMESTEPS, shape=(2, 3)):
    """latents: the noise -value - 1000, then x_i = value and x0_i = -value; step 0's x_i is the noise itself."""
    noise, x_i, x0 = (torch.full(shape, float(v)) for v in (-value - 1000, value, -value))
    returned = [0, step + 1] if step == 0 else [0, step, step + 1]
    return DiTTrajectory(
        latents=torch.stack([noise, x0] if step == 0 else [noise, x_i, x0]),
        timesteps=torch.tensor(timesteps[: step + 1] + [0.0]),
        sigmas=torch.tensor(sigmas[: step + 1] + [0.0]),
        latent_step_indices=torch.tensor(returned),
    )


def _sample_from_noise(index, step):
    sample = Sample(
        index=index,
        prompt=f"prompt {index}",
        denoising_env=DenoisingEnv(),
        dit_trajectory=_trajectory_from_noise(index, step),
    )
    audio = _trajectory_from_noise(100 + index, step, AUDIO_SIGMAS, AUDIO_TIMESTEPS, shape=(5,))
    sample.extra_streams = {"audio": RolloutStreamData(dit_trajectory=audio)}
    return sample


def test_trainer_simulation_pairs_carry_the_noise_and_the_trajectory_up_to_step_i():
    pairs = expand_samples_to_train_pairs(
        TRAINER_SIMULATION, [_sample_from_noise(10, 0), _sample_from_noise(11, 2)], [0.0, 0.0], [0.0, 0.0]
    )["train_data"]

    stopped_at_0, stopped_at_2 = pairs
    assert [pair["step_index"] for pair in pairs] == [0, 2]
    assert torch.equal(stopped_at_2["initial_latent"]["visual"], torch.full((2, 3), -1011.0))
    assert torch.equal(stopped_at_2["initial_latent"]["audio"], torch.full((5,), -1111.0))
    assert torch.equal(stopped_at_2["engine_latent"]["visual"], torch.full((2, 3), 11.0))
    assert torch.equal(stopped_at_2["engine_x0"]["audio"], torch.full((5,), -111.0))
    assert stopped_at_2["trajectory_timesteps"]["visual"].tolist() == [1000.0, 750.0, 500.0]
    assert stopped_at_2["trajectory_sigmas"]["audio"].tolist() == pytest.approx([1.0, 0.6, 0.3])
    assert stopped_at_2["timestep"] == {"visual": torch.tensor(500.0), "audio": torch.tensor(300.0)}
    assert stopped_at_2["sigma"]["visual"] == torch.tensor(0.5)
    # Stopped at step 0, x_i is the noise.
    assert torch.equal(stopped_at_0["engine_latent"]["visual"], stopped_at_0["initial_latent"]["visual"])
    assert torch.equal(stopped_at_0["engine_x0"]["visual"], torch.full((2, 3), -10.0))
    assert stopped_at_0["trajectory_sigmas"]["visual"].tolist() == [1.0]
    # The student's simulation fills these.
    assert not {"latent", "x0"} & (set(stopped_at_0) | set(stopped_at_2))


@pytest.mark.parametrize(
    ("args", "make_sample", "message"),
    [
        # an engine-simulation response under trainer simulation: no initial noise
        (TRAINER_SIMULATION, lambda: _stopped_sample(10, 2, audio_step=2), r"returns the initial noise"),
        # a trainer-simulation response under engine simulation
        (VISUAL_AND_AUDIO, lambda: _sample_from_noise(10, 2), r"steps \[2, 3\]"),
    ],
)
def test_a_response_of_the_other_simulation_is_rejected(args, make_sample, message):
    with pytest.raises(ValueError, match=message):
        expand_samples_to_train_pairs(args, [make_sample()], [0.0], [0.0])


class _GridConfig:
    """A family whose visual grid is FULL_SIGMAS / FULL_TIMESTEPS and audio grid AUDIO_SIGMAS / AUDIO_TIMESTEPS."""

    @classmethod
    def rollout_step_grids(cls, args):
        return {
            "visual": (torch.tensor(FULL_TIMESTEPS), torch.tensor(FULL_SIGMAS)),
            "audio": (torch.tensor(AUDIO_TIMESTEPS), torch.tensor(AUDIO_SIGMAS)),
        }


NOISE_ONLY = Namespace(
    primary_stream="visual",
    forward_extra_streams=["audio"],
    dmd2_backward_simulation="trainer",
    dmd2_skip_engine_denoising=True,
    diffusion_num_steps=4,
    train_pipeline_config_path=f"{__name__}._GridConfig",
)


def _noise_only_trajectory(value, sigmas=FULL_SIGMAS, timesteps=FULL_TIMESTEPS, shape=(2, 3)):
    """The engine stopped at step 0: the noise -value at [0] on the grid cut after sigma_0."""
    return DiTTrajectory(
        latents=torch.full(shape, -float(value)).unsqueeze(0),
        timesteps=torch.tensor(timesteps[:1] + [0.0]),
        sigmas=torch.tensor(sigmas[:1] + [0.0]),
        latent_step_indices=torch.tensor([0]),
    )


def _noise_only_sample(index, seed):
    sample = Sample(
        index=index,
        prompt=f"prompt {index}",
        denoising_env=DenoisingEnv(),
        dit_trajectory=_noise_only_trajectory(index),
    )
    sample.seed = seed
    audio = _noise_only_trajectory(100 + index, AUDIO_SIGMAS, AUDIO_TIMESTEPS, shape=(5,))
    sample.extra_streams = {"audio": RolloutStreamData(dit_trajectory=audio)}
    return sample


def test_skipping_engine_denoising_takes_the_stop_step_from_the_seed_and_the_grid_from_the_family():
    from miles.rollout.step_strategy_hub import dmd2_stop_step

    seeds = list(range(40, 48))
    pairs = expand_samples_to_train_pairs(
        NOISE_ONLY, [_noise_only_sample(n, seed) for n, seed in enumerate(seeds)], [0.0] * 8, [0.0] * 8
    )["train_data"]

    assert [pair["step_index"] for pair in pairs] == [dmd2_stop_step(seed, 4) for seed in seeds]
    # Several stop steps, so each grid cut below is checked at more than one length.
    assert len({pair["step_index"] for pair in pairs}) > 1
    for n, pair in enumerate(pairs):
        stop = pair["step_index"]
        assert torch.equal(pair["initial_latent"]["visual"], torch.full((2, 3), -float(n)))
        assert torch.equal(pair["initial_latent"]["audio"], torch.full((5,), -float(100 + n)))
        assert pair["trajectory_sigmas"]["audio"].tolist() == pytest.approx(AUDIO_SIGMAS[: stop + 1])
        assert pair["trajectory_timesteps"]["visual"].tolist() == FULL_TIMESTEPS[: stop + 1]
        assert pair["timestep"]["visual"] == torch.tensor(FULL_TIMESTEPS[stop])
        assert float(pair["sigma"]["audio"]) == pytest.approx(AUDIO_SIGMAS[stop])
        assert not {"latent", "x0", "engine_latent", "engine_x0"} & set(pair)


def test_a_grid_that_does_not_start_where_the_engine_did_is_rejected():
    sample = _noise_only_sample(1, seed=7)
    sample.dit_trajectory.sigmas = torch.tensor([0.999, 0.0])
    with pytest.raises(ValueError, match="the engine's step 0 of the stream 'visual'"):
        expand_samples_to_train_pairs(NOISE_ONLY, [sample], [0.0], [0.0])


def test_a_rollout_that_ran_past_step_0_is_rejected_when_skipping_engine_denoising():
    sample = _noise_only_sample(1, seed=7)
    sample.dit_trajectory = _trajectory_from_noise(1, 2)
    with pytest.raises(ValueError, match=r"returned steps \[0, 2, 3\]"):
        expand_samples_to_train_pairs(NOISE_ONLY, [sample], [0.0], [0.0])
