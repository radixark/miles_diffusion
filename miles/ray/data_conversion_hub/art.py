"""Convert DiffusionART / ART-Flash rollout samples into flat train-pair payloads carrying ``final_x0``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from miles.ray.data_conversion_hub import labels_rollout_shape
from miles.ray.data_conversion_hub.flow_grpo import expand_samples_to_train_pairs as _expand_flow_grpo_pairs
from miles.ray.data_conversion_hub.streams import own_row, stream_rollouts
from miles.utils.types import DiTTrajectory, Sample


def _final_x0_from_trajectory(traj: DiTTrajectory | None, sample_index: Any, stream_name: str) -> Any:
    if traj is None or traj.latents is None or traj.sigmas is None or len(traj.latents) < 1:
        raise ValueError(
            f"sample {sample_index} stream {stream_name!r} missing dit_trajectory latents/sigmas; "
            "DiffusionART needs the final clean latent x0"
        )
    num_steps = int(traj.sigmas.shape[0]) - 1
    if traj.latent_step_indices is None:
        if len(traj.latents) <= num_steps:
            raise ValueError(
                f"sample {sample_index} stream {stream_name!r} trajectory has {len(traj.latents)} latents, "
                f"missing final step {num_steps}"
            )
        pos = num_steps
    else:
        positions = {int(step): idx for idx, step in enumerate(traj.latent_step_indices.tolist())}
        if num_steps not in positions:
            raise ValueError(
                f"sample {sample_index} stream {stream_name!r} trajectory lacks final step {num_steps} "
                f"(have {sorted(positions)})"
            )
        pos = positions[num_steps]
    return own_row(traj.latents[pos])


@labels_rollout_shape
def expand_samples_to_train_pairs(
    args: Any,
    samples: list[Sample],
    rewards: Mapping[str, Sequence[float]],
    view_rewards: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    """Expand ART samples via Flow-GRPO's converter and attach each sample's clean ``final_x0`` per stream.

    Attaching ``final_x0`` here decouples ART's reward guidance from the last denoising step being a train pair,
    enabling ART-Flash high-noise step subsets via ``random_step_subset_and_return_last``.
    """
    payload = _expand_flow_grpo_pairs(args, samples, rewards, view_rewards)
    supervised_streams = tuple(args.fsdp_supervised_streams)
    final_x0_by_sample_index = {
        sample.index: {
            stream_name: _final_x0_from_trajectory(
                rollouts_by_stream[stream_name].dit_trajectory, sample.index, stream_name
            )
            for stream_name in supervised_streams
        }
        for sample in samples
        for rollouts_by_stream in (stream_rollouts(args, sample),)
    }
    for pair in payload["train_data"]:
        pair["final_x0"] = final_x0_by_sample_index[pair["sample_index"]]
    return payload
