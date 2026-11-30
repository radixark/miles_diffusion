"""Convert DMD2 rollout samples, each stopped at its step i, into one train pair per sample."""

from argparse import Namespace
from typing import Any

from miles.ray.data_conversion_hub.streams import own_row, stream_rollouts
from miles.utils.types import DiTTrajectory, Sample


def expand_samples_to_train_pairs(
    args: Namespace,
    samples: list[Sample],
    rewards: list[float],
    raw_rewards: list[float],
) -> dict[str, Any]:
    """One pair per sample: per stream, the student's input ``x_i`` at the stop step ``i`` and its x0 prediction there.

    A pair's per-stream fields (``latent``, ``x0``, ``timestep``, ``sigma``) are keyed by latent stream name.
    """
    train_data: list[dict[str, Any]] = []
    for sample in samples:
        if sample.denoising_env is None:
            raise ValueError(f"sample {sample.index} missing denoising_env")
        pair: dict[str, Any] = {
            "denoising_env": sample.denoising_env,
            "sample_index": sample.index,
            "prompt": sample.prompt,
        }
        for stream_name, stream_rollout in stream_rollouts(args, sample).items():
            traj = stream_rollout.dit_trajectory
            step_index = _stop_step_index(sample, stream_name, traj)
            # The engine steps the streams together, so they stop at one step.
            if pair.setdefault("step_index", step_index) != step_index:
                raise ValueError(
                    f"sample {sample.index} stopped the stream {stream_name!r} at step {step_index} and another "
                    f"stream at step {pair['step_index']}"
                )
            for key, value in (
                ("latent", own_row(traj.latents[0])),
                ("x0", own_row(traj.latents[1])),
                ("timestep", traj.timesteps[step_index].clone()),
                ("sigma", traj.sigmas[step_index].clone()),
            ):
                pair.setdefault(key, {})[stream_name] = value
        train_data.append(pair)
    return {"train_data": train_data}


def _stop_step_index(sample: Sample, stream_name: str, traj: DiTTrajectory | None) -> int:
    if traj is None or traj.latent_step_indices is None:
        raise ValueError(
            f"sample {sample.index} missing dit_trajectory.latent_step_indices for the stream {stream_name!r}; "
            "DMD2 rollouts need --diffusion-step-strategy-path miles.rollout.step_strategy_hub.stop_at_random_step"
        )
    step_index = int(traj.latent_step_indices[0])
    # The engine sends step i straight to sigma 0, so the grid ends right after sigma_i.
    if traj.latent_step_indices.tolist() != [step_index, step_index + 1] or len(traj.sigmas) != step_index + 2:
        raise ValueError(
            f"sample {sample.index} returned steps {traj.latent_step_indices.tolist()} of the stream "
            f"{stream_name!r} on a {len(traj.sigmas)}-point sigma grid; DMD2 needs a rollout stopped at its first "
            "returned step"
        )
    return step_index
