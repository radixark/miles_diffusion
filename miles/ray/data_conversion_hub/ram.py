"""Convert RAM rollout samples into train pairs at drawn noise levels."""

from argparse import Namespace
from typing import Any

import torch

from miles.ray.data_conversion_hub.nft import clean_x0_from_sample
from miles.utils.hash_utils import stable_hash
from miles.utils.types import Sample


def draw_sigmas(num_sigmas: int, shift: float, generator: torch.Generator) -> torch.Tensor:
    """Noise levels that favour the noisy end: density ``2 s`` on (0, 1), then warped by the flow shift.

    The reference draws ``s`` with the same weights from its scheduler's 1000 grid points.
    """
    unshifted = torch.rand(num_sigmas, generator=generator).sqrt()
    return shift * unshifted / (1.0 + (shift - 1.0) * unshifted)


def expand_samples_to_train_pairs(
    args: Namespace,
    samples: list[Sample],
    rewards: list[float],
    raw_rewards: list[float],
) -> dict[str, Any]:
    """``--diffusion-ram-num-targets`` ``(x0, t)`` pairs per sample, each at its own noise level."""
    shift = args.fsdp_flow_shift[args.primary_stream]
    train_data: list[dict[str, Any]] = []
    for position, (sample, advantage, raw_reward) in enumerate(zip(samples, rewards, raw_rewards, strict=True)):
        if sample.denoising_env is None:
            raise ValueError(f"sample {sample.index} missing denoising_env")
        x0 = clean_x0_from_sample(sample)
        # Keyed on the sample's global index, like NFT's timestep draw: the same levels on any number of GPUs.
        stream = sample.index if sample.index is not None else position
        generator = torch.Generator().manual_seed(stable_hash("ram_sigma", int(args.seed), int(stream)))
        for sigma in draw_sigmas(args.diffusion_ram_num_targets, shift, generator).tolist():
            train_data.append(
                {
                    "x0": x0,
                    "timestep": sigma,
                    "denoising_env": sample.denoising_env,
                    "advantage": float(advantage),
                    "raw_reward": float(raw_reward),
                    "sample_index": sample.index,
                    "prompt": sample.prompt,
                }
            )
    return {"train_data": train_data}
