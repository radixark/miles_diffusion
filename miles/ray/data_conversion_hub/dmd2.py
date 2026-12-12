"""Convert DMD2 rollout samples, each stopped at its step i, into one train pair per sample."""

from argparse import Namespace
from typing import Any

from miles.ray.data_conversion_hub import labels_rollout_shape, rollout_shape_labels
from miles.ray.data_conversion_hub.streams import own_row, stream_rollouts
from miles.utils.types import DiTTrajectory, Sample


@labels_rollout_shape
def expand_samples_to_train_pairs(
    args: Namespace,
    samples: list[Sample],
    rewards: list[float],
    raw_rewards: list[float],
) -> dict[str, Any]:
    """One pair per sample: per stream, the student's input ``x_i`` at the stop step ``i`` and its x0 prediction there.

    ``latent``, ``x0``, ``timestep`` and ``sigma`` are keyed by latent stream name, like a Flow-GRPO pair's fields.
    Under --dmd2-backward-simulation trainer the engine's x_i and x0 are ``engine_latent`` and ``engine_x0`` instead,
    and the pair also carries the initial noise ``initial_latent`` and the ``trajectory_timesteps`` and
    ``trajectory_sigmas`` of steps 0..i, from which the student's own forward rebuilds ``latent`` and ``x0``.
    A pair whose sample drew its shape also carries ``resolution`` / ``num_frames`` (rollout_shape_labels).
    """
    trainer_simulation = args.dmd2_backward_simulation == "trainer"
    train_data: list[dict[str, Any]] = []
    for sample in samples:
        if sample.denoising_env is None:
            raise ValueError(f"sample {sample.index} missing denoising_env")
        pair: dict[str, Any] = {
            "denoising_env": sample.denoising_env,
            "sample_index": sample.index,
            "prompt": sample.prompt,
        }
        stop_steps = {}
        for stream_name, stream_rollout in stream_rollouts(args, sample).items():
            traj = stream_rollout.dit_trajectory
            step_index = stop_steps[stream_name] = _stop_step_index(
                sample, stream_name, traj, from_initial_latent=trainer_simulation
            )
            latent_at = dict(zip(traj.latent_step_indices.tolist(), traj.latents, strict=True))
            fields = {"timestep": traj.timesteps[step_index], "sigma": traj.sigmas[step_index]}
            if trainer_simulation:
                fields.update(
                    engine_latent=latent_at[step_index],
                    engine_x0=latent_at[step_index + 1],
                    initial_latent=latent_at[0],
                    trajectory_timesteps=traj.timesteps[: step_index + 1],
                    trajectory_sigmas=traj.sigmas[: step_index + 1],
                )
            else:
                fields.update(latent=latent_at[step_index], x0=latent_at[step_index + 1])
            for key, row in fields.items():
                pair.setdefault(key, {})[stream_name] = own_row(row)
        # The engine stops every stream at the request's one stop step.
        if len(set(stop_steps.values())) != 1:
            raise ValueError(f"sample {sample.index} stopped its streams at different steps: {stop_steps}")
        pair["step_index"] = step_index
        pair.update(rollout_shape_labels(sample))
        train_data.append(pair)
    return {"train_data": train_data}


def _stop_step_index(
    sample: Sample, stream_name: str, traj: DiTTrajectory | None, *, from_initial_latent: bool
) -> int:
    if traj is None or traj.latent_step_indices is None:
        raise ValueError(
            f"sample {sample.index} missing dit_trajectory.latent_step_indices of the stream {stream_name!r}; "
            "DMD2 rollouts need --diffusion-step-strategy-path miles.rollout.step_strategy_hub.stop_at_random_step"
        )
    returned = traj.latent_step_indices.tolist()
    # The last returned latent is the x0 of step i.
    step_index = int(returned[-1]) - 1
    expected = sorted({0, step_index, step_index + 1}) if from_initial_latent else [step_index, step_index + 1]
    # The engine sends step i straight to sigma 0, so the grid ends right after sigma_i.
    if returned != expected or len(traj.sigmas) != step_index + 2:
        raise ValueError(
            f"sample {sample.index} returned steps {returned} of the stream {stream_name!r} on a "
            f"{len(traj.sigmas)}-point sigma grid; DMD2 needs a rollout stopped at its step i that returns "
            f"{'the initial noise, ' if from_initial_latent else ''}x_i and its x0, steps {expected}"
        )
    return step_index

