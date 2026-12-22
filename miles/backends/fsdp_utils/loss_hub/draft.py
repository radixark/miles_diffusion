"""DRaFT-LV (arXiv:2309.17400): the reward's own gradient, taken through one denoising step near the clean image.

    x0 of the rollout --noise at sigma--> x_sigma --DiT--> x0_hat = x_sigma - sigma v --VAE--> image --> reward

The loss is ``-reward(x0_hat)``. The rollout runs without a gradient, and each of its images is noised
``--diffusion-draft-num-noises`` times to lower the gradient's variance.
"""

from __future__ import annotations

import dataclasses
from argparse import Namespace

import torch

from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.backends.fsdp_utils.loss_hub.nft import nft_batch
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch, PreparedBatches
from miles.utils.metric_buffer import MetricBuffer


def load_draft_models(args: Namespace, config: TrainPipelineConfig) -> dict[str, torch.nn.Module]:
    """The VAE and the ``--diffusion-draft-reward`` model the gradient passes through."""
    if args.diffusion_draft_reward == "pickscore":
        from miles.rollout.rm_hub.pickscore import DifferentiablePickScore

        reward = DifferentiablePickScore(
            processor_path=args.pickscore_processor_path, model_path=args.pickscore_model_path
        )
    else:
        from miles.rollout.rm_hub.hps import DifferentiableHPS

        reward = DifferentiableHPS(hps_version=args.hps_version, checkpoint_path=args.hps_checkpoint_path)
    # bf16 halves the memory autograd keeps in the decoder. Its rounding changes the gradient as much as noise of about
    # 0.5% of the latents' std does.
    return {"vae": config.load_vae(args.hf_checkpoint, torch.bfloat16), "reward": reward}


def _cfg_scale(args: Namespace) -> float:
    true_cfg_scale = args.diffusion_true_cfg_scale
    return true_cfg_scale if true_cfg_scale is not None else args.diffusion_guidance_scale


def prepare_draft_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
) -> PreparedBatches:
    """NFT's noising with the prompt's cond as the training forward and, under a guided rollout, the same input with
    the negative cond as the no-grad one: CFG's negative branch carries no gradient."""
    positive = nft_batch(ctx, batch, microbatch_id=microbatch_id, optim_step_idx=optim_step_idx, pad_to_len=pad_to_len)
    if _cfg_scale(ctx.args) <= 1.0:
        return PreparedBatches(actor=positive)
    config = ctx.train_pipeline_config
    envs = [pair["denoising_env"] for pair in batch]
    if any(env.neg_cond_kwargs is None for env in envs):
        raise ValueError("--loss-type draft at a guidance scale > 1 needs the rollout's negative cond")
    neg_list = [config.prepare_cond_kwargs(env.neg_cond_kwargs, ctx.device) for env in envs]
    neg_cond = config.collate_cond_for_sample_batch(neg_list, ctx.device, pad_to_len=pad_to_len)
    return PreparedBatches(actor=positive, actor_forward=dataclasses.replace(positive, pos_cond=neg_cond))


def draft_loss_formula(
    ctx: DiffusionLossContext,
    batch: list[dict],
    prepared: PreparedBatch,
    *,
    new_pred: dict[str, torch.Tensor],
    old_pred: dict[str, torch.Tensor] | None,
    ref_pred: dict[str, torch.Tensor] | None,
    teacher_pred: dict[str, torch.Tensor] | None = None,
    teacher_batch: PreparedBatch | None = None,
    actor_forward_pred: dict[str, torch.Tensor] | None = None,
    actor_forward_batch: PreparedBatch | None = None,
    metrics: MetricBuffer,
    optim_step_idx: int,
    train_output_inputs: list,
    write_old_log_prob: bool = False,
    old_log_prob_from_new: bool = False,
) -> torch.Tensor:
    """``-reward`` of each pair's one-step x0, summed over the pairs."""
    args, config = ctx.args, ctx.train_pipeline_config
    velocity = new_pred["visual"].float()
    if actor_forward_pred is not None:
        velocity = config.cfg_combine(
            velocity,
            actor_forward_pred["visual"].float(),
            args.diffusion_guidance_scale,
            true_cfg_scale=args.diffusion_true_cfg_scale,
        )
    noisy_latents = prepared.latents["visual"]
    sigmas = prepared.timesteps["visual"].view(-1, *([1] * (noisy_latents.ndim - 1)))
    images = config.decode_latents(ctx.loss_models["vae"], noisy_latents - sigmas * velocity)
    rewards = ctx.loss_models["reward"]([pair["prompt"] for pair in batch], images)
    with torch.no_grad():
        metrics.emit_mean("loss", total=-rewards.sum(), count=len(batch))
        metrics.emit_mean("draft_reward", total=rewards.sum(), count=len(batch))
    return -rewards.sum()
