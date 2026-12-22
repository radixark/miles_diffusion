"""Convert DRaFT-LV rollout samples into train pairs near the clean image."""

from argparse import Namespace
from typing import Any

from miles.ray.data_conversion_hub.nft import clean_x0_from_sample
from miles.utils.types import Sample


def expand_samples_to_train_pairs(
    args: Namespace,
    samples: list[Sample],
    rewards: list[float],
    raw_rewards: list[float],
) -> dict[str, Any]:
    """``--diffusion-draft-num-noises`` pairs per sample, all at ``--diffusion-draft-sigma``; the prepare hook draws
    each pair its own noise."""
    train_data: list[dict[str, Any]] = []
    for sample, reward, raw_reward in zip(samples, rewards, raw_rewards, strict=True):
        if sample.denoising_env is None:
            raise ValueError(f"sample {sample.index} missing denoising_env")
        x0 = clean_x0_from_sample(sample)
        for _ in range(args.diffusion_draft_num_noises):
            train_data.append(
                {
                    "x0": x0,
                    "timestep": args.diffusion_draft_sigma,
                    "denoising_env": sample.denoising_env,
                    "advantage": float(reward),
                    "raw_reward": float(raw_reward),
                    "sample_index": sample.index,
                    "prompt": sample.prompt,
                }
            )
    return {"train_data": train_data}
