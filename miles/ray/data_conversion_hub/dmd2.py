"""Convert DMD2 rollout samples, each stopped at its step i, into one train pair per sample."""

from argparse import Namespace
from collections.abc import Mapping, Sequence
from typing import Any

from miles.ray.data_conversion_hub import labels_rollout_shape, rollout_shape_labels
from miles.ray.data_conversion_hub.streams import own_row, stream_rollouts
from miles.utils.types import DiTTrajectory, Sample


@labels_rollout_shape
def expand_samples_to_train_pairs(
    args: Namespace,
    samples: list[Sample],
    rewards: Mapping[str, Sequence[float]],
    raw_rewards: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    """One pair per sample: per stream, the student's input ``x_i`` at the stop step ``i`` and its x0 prediction there.

    ``latent``, ``x0``, ``timestep`` and ``sigma`` are keyed by latent stream name, like a Flow-GRPO pair's fields.
    A pair whose sample drew its shape also carries ``resolution`` / ``num_frames`` (rollout_shape_labels).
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
        stop_steps = {}
        for stream_name, stream_rollout in stream_rollouts(args, sample).items():
            traj = stream_rollout.dit_trajectory
            step_index = stop_steps[stream_name] = _stop_step_index(sample, stream_name, traj)
            for key, row in (
                ("latent", traj.latents[0]),
                ("x0", traj.latents[1]),
                ("timestep", traj.timesteps[step_index]),
                ("sigma", traj.sigmas[step_index]),
            ):
                pair.setdefault(key, {})[stream_name] = own_row(row)
        # The engine stops every stream at the request's one stop step.
        if len(set(stop_steps.values())) != 1:
            raise ValueError(f"sample {sample.index} stopped its streams at different steps: {stop_steps}")
        pair["step_index"] = step_index
        pair.update(rollout_shape_labels(sample))
        train_data.append(pair)
    return {"train_data": train_data}


def _stop_step_index(sample: Sample, stream_name: str, traj: DiTTrajectory | None) -> int:
    if traj is None or traj.latent_step_indices is None:
        raise ValueError(
            f"sample {sample.index} missing dit_trajectory.latent_step_indices of the stream {stream_name!r}; "
            "DMD2 rollouts need --diffusion-step-strategy-path miles.rollout.step_strategy_hub.stop_at_random_step "
            "or miles.rollout.step_strategy_hub.stop_at_balanced_step"
        )
    step_index = int(traj.latent_step_indices[0])
    # The engine sends step i straight to sigma 0, so the grid ends right after sigma_i.
    if traj.latent_step_indices.tolist() != [step_index, step_index + 1] or len(traj.sigmas) != step_index + 2:
        raise ValueError(
            f"sample {sample.index} returned steps {traj.latent_step_indices.tolist()} of the stream {stream_name!r} "
            f"on a {len(traj.sigmas)}-point sigma grid; DMD2 needs a rollout stopped at its first returned step"
        )
    return step_index
