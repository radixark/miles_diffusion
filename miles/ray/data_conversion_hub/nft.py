"""Convert DiffusionNFT rollout samples into timestep-expanded train pairs."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from miles.ray.data_conversion_hub.streams import transpose_stream_view_rewards
from miles.utils.hash_utils import stable_hash
from miles.utils.misc import load_function
from miles.utils.types import DiTTrajectory, Sample


def _clean_x0_from_trajectory(traj: DiTTrajectory | None, sample_index: Any, stream_name: str) -> torch.Tensor:
    if traj is None or traj.latents is None or len(traj.latents) < 1:
        raise ValueError(
            f"sample {sample_index} stream {stream_name!r} missing dit_trajectory.latents; "
            "NFT needs the final clean latent x0 from rollout"
        )
    if traj.latent_step_indices is not None:
        # NFT asks the rollout for the final step alone, so the last latent must be x0.
        final_step = int(traj.latent_step_indices[-1])
        num_steps = int(traj.sigmas.shape[0]) - 1 if traj.sigmas is not None else final_step
        if final_step != num_steps:
            raise ValueError(
                f"sample {sample_index} stream {stream_name!r} trajectory ends at step {final_step}, "
                f"not the final step {num_steps}; NFT needs x0"
            )
    x0 = traj.latents[-1]
    return x0.detach().cpu().float() if isinstance(x0, torch.Tensor) else x0


def _clean_x0_from_sample(sample: Sample) -> torch.Tensor:
    return _clean_x0_from_trajectory(sample.dit_trajectory, sample.index, "visual")


def _sample_trajectories(args: Namespace, sample: Sample) -> dict[str, DiTTrajectory | None]:
    trajs: dict[str, DiTTrajectory | None] = {args.primary_stream: sample.dit_trajectory}
    for stream_name in args.forward_extra_streams:
        if stream_name not in sample.extra_streams:
            raise ValueError(f"sample {sample.index} missing extra_streams[{stream_name!r}]")
        trajs[stream_name] = sample.extra_streams[stream_name].dit_trajectory
    return trajs


# ---- Timestep strategies: (args, num_steps, generator) -> the sampling-step indices to train on, in training
# order. ``generator`` is seeded per sample. Point --diffusion-nft-timestep-strategy-path at any such function.


def drop_random_steps(args: Namespace, num_steps: int, generator: torch.Generator) -> list[int]:
    """Every sampling step but ``--diffusion-nft-num-dropped-timesteps`` ones drawn per sample, in a random
    order, so across samples every step is trained."""
    kept_steps = torch.randperm(num_steps, generator=generator)[: num_steps - args.diffusion_nft_num_dropped_timesteps]
    return kept_steps.tolist()


def drop_final_steps(args: Namespace, num_steps: int, generator: torch.Generator) -> list[int]:
    """Every sampling step but the final ``--diffusion-nft-num-dropped-timesteps`` (lowest-noise) ones,
    in schedule order."""
    return list(range(num_steps - args.diffusion_nft_num_dropped_timesteps))


# ---- Conversion


def expand_samples_to_train_pairs(
    args: Namespace,
    samples: list[Sample],
    rewards: Mapping[str, Sequence[float]] | Sequence[float],
    raw_rewards: Mapping[str, Sequence[float]] | Sequence[float],
) -> dict[str, Any]:
    """Expand NFT rollout samples into K `(x0, timestep)` train pairs per sample.

    Every stream read by the joint DiT forward (`primary_stream` plus `forward_extra_streams`)
    has its clean `x0` and step `sigma` extracted even when unsupervised, because the joint
    forward conditions the supervised stream(s) on the corrupted inputs of all forward streams
    at the same sampling step index.
    """
    if not samples:
        raise ValueError("NFT convert received empty samples")
    primary_stream_view = args.stream_group.views[0].name
    stream_view_advantages_list, stream_view_raw_rewards_list = transpose_stream_view_rewards(
        len(samples), primary_stream_view, rewards, raw_rewards
    )
    select_train_steps = load_function(args.diffusion_nft_timestep_strategy_path)
    train_data: list[dict[str, Any]] = []
    for position, (sample, stream_view_advantages, stream_view_raw_rewards) in enumerate(
        zip(samples, stream_view_advantages_list, stream_view_raw_rewards_list, strict=True)
    ):
        if sample.denoising_env is None:
            raise ValueError(f"sample {sample.index} missing denoising_env")
        trajs = _sample_trajectories(args, sample)
        x0_by_stream = {
            stream_name: _clean_x0_from_trajectory(traj, sample.index, stream_name)
            for stream_name, traj in trajs.items()
        }
        sigmas_by_stream: dict[str, torch.Tensor] = {}
        for stream_name, traj in trajs.items():
            if traj is None or traj.sigmas is None:
                raise ValueError(
                    f"sample {sample.index} stream {stream_name!r} missing dit_trajectory.sigmas; "
                    "NFT trains on the rollout grid"
                )
            # The trajectory grid ends with the terminal sigma 0; the sigmas before it are the sampling steps.
            sigmas_by_stream[stream_name] = traj.sigmas.detach().float()[:-1]

        primary_sigmas = sigmas_by_stream[args.primary_stream]
        num_steps = len(primary_sigmas)
        for stream_name, step_sigmas in sigmas_by_stream.items():
            if len(step_sigmas) != num_steps:
                raise ValueError(
                    f"sample {sample.index} stream {stream_name!r} has {len(step_sigmas)} sampling steps, "
                    f"expected {num_steps} matching {args.primary_stream!r}"
                )

        # Keyed on the sample's global index, which the data source advances across rollouts,
        # so each sample draws its own steps and order and the run reproduces.
        seed_index = sample.index if sample.index is not None else position
        generator = torch.Generator().manual_seed(stable_hash("nft_sigma_shuffle", int(args.seed), int(seed_index)))
        train_steps = select_train_steps(args, num_steps, generator)
        num_timesteps = len(train_steps)
        scalar_advantage = stream_view_advantages.get(args.primary_stream, stream_view_advantages[primary_stream_view])
        scalar_raw_reward = stream_view_raw_rewards.get(
            args.primary_stream, stream_view_raw_rewards[primary_stream_view]
        )
        for step_idx in train_steps:
            train_data.append(
                {
                    "x0": x0_by_stream,
                    "timestep": {
                        stream_name: float(step_sigmas[step_idx])
                        for stream_name, step_sigmas in sigmas_by_stream.items()
                    },
                    "denoising_env": sample.denoising_env,
                    "advantage": scalar_advantage,
                    "raw_reward": scalar_raw_reward,
                    "stream_view_advantages": stream_view_advantages,
                    "stream_view_raw_rewards": stream_view_raw_rewards,
                    "sample_index": sample.index,
                    "prompt": sample.prompt,
                    "nft_num_timesteps": num_timesteps,
                }
            )
    return {"train_data": train_data}
