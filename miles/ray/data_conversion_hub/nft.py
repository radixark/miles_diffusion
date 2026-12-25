"""Convert DiffusionNFT rollout samples into timestep-expanded train pairs (1-stream & multi-stream)."""

from __future__ import annotations

from argparse import Namespace
from typing import Any

import torch

from miles.ray.data_conversion_hub.streams import own_row, resolve_sample_rewards, stream_rollouts
from miles.utils.hash_utils import stable_hash
from miles.utils.misc import load_function
from miles.utils.types import RolloutStreamData, Sample


def _clean_x0_from_trajectory(sample: Sample, traj: Any, *, stream_name: str | None = None) -> torch.Tensor:
    tag = f" (stream={stream_name!r})" if stream_name else ""
    if traj is None or traj.latents is None or len(traj.latents) < 1:
        raise ValueError(
            f"sample {sample.index}{tag} missing dit_trajectory.latents; "
            "NFT needs the final clean latent x0 from rollout"
        )
    if traj.latent_step_indices is not None:
        final_step = int(traj.latent_step_indices[-1])
        num_steps = int(traj.sigmas.shape[0]) - 1 if traj.sigmas is not None else final_step
        if final_step != num_steps:
            raise ValueError(
                f"sample {sample.index}{tag} trajectory ends at step {final_step}, not the final "
                f"step {num_steps}; NFT needs x0"
            )
    x0 = traj.latents[-1]
    assert x0 is not None
    return own_row(x0)


def _clean_x0_from_sample(sample: Sample) -> torch.Tensor:
    return _clean_x0_from_trajectory(sample, sample.dit_trajectory)


# ---- Timestep strategies: (args, num_steps, generator) -> the sampling-step indices to train on, in training
# order. ``generator`` is seeded per sample. Point --diffusion-nft-timestep-strategy-path at any such function.


def random_half(args: Namespace, num_steps: int, generator: torch.Generator) -> list[int]:
    """Random half of the sampling steps (at least one), matching FlowGRPO/DiffusionNFT's ``train_timesteps``."""
    num_train_steps = max(1, num_steps // 2)
    return torch.randperm(num_steps, generator=generator)[:num_train_steps].tolist()


def drop_random_steps(args: Namespace, num_steps: int, generator: torch.Generator) -> list[int]:
    """Every sampling step but ``--diffusion-nft-num-dropped-timesteps`` ones drawn per sample, in a random
    order, so across samples every step is trained."""
    kept_steps = torch.randperm(num_steps, generator=generator)[: num_steps - args.diffusion_nft_num_dropped_timesteps]
    return kept_steps.tolist()


def drop_final_steps(args: Namespace, num_steps: int, generator: torch.Generator) -> list[int]:
    """Every sampling step before the last ``--diffusion-nft-num-dropped-timesteps``, in rollout order."""
    return list(range(num_steps - args.diffusion_nft_num_dropped_timesteps))


def _nft_stream_rollouts(args: Namespace, sample: Sample) -> dict[str, RolloutStreamData]:
    extra = tuple(getattr(args, "forward_extra_streams", ()) or ())
    if not extra:
        primary = getattr(args, "primary_stream", "visual")
        return {
            primary: RolloutStreamData(
                rollout_log_probs=sample.rollout_log_probs,
                rollout_debug_tensors=sample.rollout_debug_tensors,
                dit_trajectory=sample.dit_trajectory,
            )
        }
    return stream_rollouts(args, sample)


# ---- Conversion


def expand_samples_to_train_pairs(
    args: Namespace,
    samples: list[Sample],
    rewards: list[float] | dict[str, list[float]],
    raw_rewards: list[float] | dict[str, list[float]],
) -> dict[str, Any]:
    """Expand NFT rollout samples into K ``(x0, t)`` train pairs (1-stream or multi-stream)."""
    if not samples:
        raise ValueError("NFT convert received empty samples")
    adv_per_sample, raw_per_sample = resolve_sample_rewards(len(samples), rewards, raw_rewards, label="NFT convert")
    select_train_steps = load_function(args.diffusion_nft_timestep_strategy_path)
    primary_stream = getattr(args, "primary_stream", "visual")
    train_data: list[dict[str, Any]] = []

    for position, (sample, adv, raw) in enumerate(zip(samples, adv_per_sample, raw_per_sample, strict=True)):
        if sample.denoising_env is None:
            raise ValueError(f"sample {sample.index} missing denoising_env")
        rollouts = _nft_stream_rollouts(args, sample)
        x0_by_stream: dict[str, torch.Tensor] = {}
        sigmas_by_stream: dict[str, torch.Tensor] = {}
        for stream_name, sr in rollouts.items():
            x0_by_stream[stream_name] = _clean_x0_from_trajectory(sample, sr.dit_trajectory, stream_name=stream_name)
            if sr.dit_trajectory.sigmas is None:
                raise ValueError(
                    f"sample {sample.index} (stream={stream_name!r}) missing dit_trajectory.sigmas; "
                    "NFT trains on the rollout grid"
                )
            sigmas_by_stream[stream_name] = sr.dit_trajectory.sigmas.detach().float()[:-1]

        num_schedule_steps = len(sigmas_by_stream[primary_stream])
        for stream_name, step_sigmas in sigmas_by_stream.items():
            if len(step_sigmas) != num_schedule_steps:
                raise ValueError(
                    f"sample {sample.index} stream {stream_name!r} has {len(step_sigmas)} sigma steps, "
                    f"expected {num_schedule_steps} to match {primary_stream!r}"
                )

        # Keyed on the sample's global index, which the data source advances across rollouts,
        # so each sample draws its own steps and order and the run reproduces.
        stream_idx = sample.index if sample.index is not None else position
        generator = torch.Generator().manual_seed(stable_hash("nft_sigma_shuffle", int(args.seed), int(stream_idx)))
        train_steps = torch.tensor(select_train_steps(args, num_schedule_steps, generator), dtype=torch.long)
        selected_sigmas = {s: sigmas_by_stream[s][train_steps].tolist() for s in sigmas_by_stream}
        num_timesteps = len(train_steps)
        multi_stream = len(x0_by_stream) > 1

        for step_pos in range(num_timesteps):
            pair_x0: torch.Tensor | dict[str, torch.Tensor] = (
                x0_by_stream if multi_stream else x0_by_stream[primary_stream]
            )
            pair_timestep: float | dict[str, float] = (
                {s: float(selected_sigmas[s][step_pos]) for s in selected_sigmas}
                if multi_stream
                else float(selected_sigmas[primary_stream][step_pos])
            )
            train_data.append(
                {
                    "x0": pair_x0,
                    "timestep": pair_timestep,
                    "denoising_env": sample.denoising_env,
                    "advantage": dict(adv) if isinstance(adv, dict) else float(adv),
                    "raw_reward": dict(raw) if isinstance(raw, dict) else float(raw),
                    "sample_index": sample.index,
                    "prompt": sample.prompt,
                    "nft_num_timesteps": num_timesteps,
                }
            )
    return {"train_data": train_data}
