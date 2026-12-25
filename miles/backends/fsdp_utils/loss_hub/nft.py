"""DiffusionNFT batch preparation and loss formula."""

from __future__ import annotations

import torch

from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch, PreparedBatches
from miles.streams.view import active_stream_groups, iter_stream_views
from miles.utils.hash_utils import stable_hash
from miles.utils.metric_buffer import MetricBuffer


def sample_noise(like: torch.Tensor, *, generator: torch.Generator | None = None) -> torch.Tensor:
    return torch.randn(like.shape, device=like.device, dtype=like.dtype, generator=generator)


def corrupt(x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """Linear flow: ``x_t = (1 - t) x_0 + t ε``."""
    while t.ndim < x0.ndim:
        t = t.unsqueeze(-1)
    return (1.0 - t) * x0 + t * eps


def nft_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
) -> PreparedBatch:
    """Corrupt clean x0 at each pair's sigma; CFG-free cond. ``microbatch_id`` seeds the noise; ``optim_step_idx`` is
    part of every prepare hook's signature and unused here."""
    if len(ctx.models) != 1:
        raise ValueError("DiffusionNFT currently supports a single DiT component")
    device = ctx.device
    config = ctx.train_pipeline_config
    bsz = len(batch)
    primary_stream = getattr(ctx.args, "primary_stream", None) or getattr(config, "primary_stream", "visual")

    if isinstance(batch[0]["x0"], dict):
        stream_names = list(batch[0]["x0"].keys())
        x0_by_stream = {
            s: torch.stack([pair["x0"][s] for pair in batch]).to(device=device, dtype=torch.float32)
            for s in stream_names
        }
        t_by_stream = {
            s: torch.tensor([float(pair["timestep"][s]) for pair in batch], device=device, dtype=torch.float32)
            for s in stream_names
        }
    else:
        stream_names = [primary_stream]
        x0_by_stream = {
            primary_stream: torch.stack([pair["x0"] for pair in batch]).to(device=device, dtype=torch.float32)
        }
        t_by_stream = {
            primary_stream: torch.tensor([float(pair["timestep"]) for pair in batch], device=device, dtype=torch.float32)
        }

    if isinstance(batch[0]["advantage"], dict):
        advantage: torch.Tensor | dict[str, torch.Tensor] = {
            group_name: torch.tensor(
                [float(pair["advantage"][group_name]) for pair in batch], device=device, dtype=torch.float32
            )
            for group_name in batch[0]["advantage"]
        }
    else:
        advantage = torch.tensor([float(pair["advantage"]) for pair in batch], device=device, dtype=torch.float32)

    component_name, model = next(iter(ctx.models.items()))
    pos_list = [config.prepare_cond_kwargs(batch[i]["denoising_env"].pos_cond_kwargs, device) for i in range(bsz)]
    pos_cond = config.collate_cond_for_sample_batch(pos_list, device, pad_to_len=pad_to_len)

    latents: dict[str, torch.Tensor] = {}
    timesteps_for_model: dict[str, torch.Tensor] = {}
    for s in stream_names:
        seed_parts = (
            ("nft_corrupt", int(ctx.args.seed), ctx.rollout_id, microbatch_id, ctx.dp_rank)
            if s == primary_stream
            else ("nft_corrupt", int(ctx.args.seed), ctx.rollout_id, microbatch_id, ctx.dp_rank, s)
        )
        noise_generator = torch.Generator(device=device).manual_seed(stable_hash(*seed_parts))
        latents[s] = corrupt(x0_by_stream[s], t_by_stream[s], sample_noise(x0_by_stream[s], generator=noise_generator))
        timesteps_for_model[s] = config.process_sigma_as_timesteps_input(t_by_stream[s])

    return PreparedBatch(
        latents=latents,
        timesteps=t_by_stream,
        timesteps_for_model=timesteps_for_model,
        model=model,
        component_name=component_name,
        guidance_scale=0.0,
        use_cfg=False,
        cfg_batching=False,
        true_cfg_scale=None,
        pos_cond=pos_cond,
        neg_cond=None,
        joint_cond=None,
        advantage=advantage,
        extras={"x0": x0_by_stream if len(stream_names) > 1 else x0_by_stream[primary_stream]},
    )


def prepare_nft_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
) -> PreparedBatches:
    """The NFT hook: one stage, the training forward on ``nft_batch``'s corruption."""
    return PreparedBatches(
        actor=nft_batch(ctx, batch, microbatch_id=microbatch_id, optim_step_idx=optim_step_idx, pad_to_len=pad_to_len)
    )


def nft_r_from_advantages(advantages: torch.Tensor, *, adv_clip_max: float) -> torch.Tensor:
    clip = float(adv_clip_max)
    adv_clipped = torch.clamp(advantages, -clip, clip)
    r = (adv_clipped / clip) / 2.0 + 0.5
    return torch.clamp(r, 0.0, 1.0)


def nft_branch_losses(
    *,
    x0: torch.Tensor,
    xt: torch.Tensor,
    t_exp: torch.Tensor,
    new_pred: torch.Tensor,
    old_pred: torch.Tensor,
    beta: float,
    use_adaptive: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    reduce_dims = tuple(range(1, x0.ndim))
    positive_pred = beta * new_pred + (1.0 - beta) * old_pred
    negative_pred = (1.0 + beta) * old_pred - beta * new_pred
    x0_pos = xt.to(dtype=new_pred.dtype) - t_exp.to(dtype=new_pred.dtype) * positive_pred
    x0_neg = xt.to(dtype=new_pred.dtype) - t_exp.to(dtype=new_pred.dtype) * negative_pred
    x0_tgt = x0.to(dtype=new_pred.dtype)
    if use_adaptive:
        with torch.no_grad():
            weight_pos = (
                (x0_pos.detach().double() - x0_tgt.double()).abs().mean(dim=reduce_dims, keepdim=True).clamp(min=1e-5)
            ).to(dtype=new_pred.dtype)
            weight_neg = (
                (x0_neg.detach().double() - x0_tgt.double()).abs().mean(dim=reduce_dims, keepdim=True).clamp(min=1e-5)
            ).to(dtype=new_pred.dtype)
        pos_loss = ((x0_pos - x0_tgt) ** 2 / weight_pos).mean(dim=reduce_dims)
        neg_loss = ((x0_neg - x0_tgt) ** 2 / weight_neg).mean(dim=reduce_dims)
    else:
        pos_loss = ((x0_pos - x0_tgt) ** 2).mean(dim=reduce_dims)
        neg_loss = ((x0_neg - x0_tgt) ** 2).mean(dim=reduce_dims)
    return pos_loss, neg_loss


def nft_loss_formula(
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
    """Dual-policy x0-MSE against pi_old, plus ``kl_beta * mean((v_new - v_ref)^2)`` per pair with a KL reference."""
    args = ctx.args
    beta = args.diffusion_nft_beta
    adv_clip_max = args.diffusion_adv_clip_max
    use_adaptive = args.diffusion_nft_adaptive_weight
    primary_stream = getattr(args, "primary_stream", "visual")

    raw_x0 = prepared.extras["x0"]
    x0_by_stream = raw_x0 if isinstance(raw_x0, dict) else {primary_stream: raw_x0}
    groups = active_stream_groups(args, tuple(x0_by_stream))
    bsz = len(batch)
    num_timesteps = batch[0]["nft_num_timesteps"]

    total_loss_sum: torch.Tensor | None = None
    for group, view, group_adv, suffix in iter_stream_views(groups, prepared.advantage):
        x0 = view.cat_tensor(x0_by_stream)
        xt = view.cat_tensor(prepared.latents)
        t_exp = view.cat_broadcast(prepared.timesteps, prepared.latents)
        new_v = view.cat_tensor(new_pred)
        old_v = view.cat_tensor(old_pred)
        r = nft_r_from_advantages(group_adv, adv_clip_max=adv_clip_max)
        pos_loss, neg_loss = nft_branch_losses(
            x0=x0,
            xt=xt,
            t_exp=t_exp,
            new_pred=new_v,
            old_pred=old_v,
            beta=beta,
            use_adaptive=use_adaptive,
        )
        r_b = r.to(dtype=pos_loss.dtype)
        per_pair = (r_b * pos_loss / beta + (1.0 - r_b) * neg_loss / beta) * adv_clip_max

        kl = None
        kl_betas = {s: float(args.diffusion_kl_beta.get(s, 0.0)) for s in group.streams}
        if any(b > 0 for b in kl_betas.values()):
            if ref_pred is None:
                raise ValueError("DiffusionNFT KL requires a reference DiT forward; set --ref-mode lora_base or ref")
            if view.is_singleton:
                s0 = group.streams[0]
                kl = ((new_pred[s0] - ref_pred[s0]) ** 2).mean(dim=tuple(range(1, x0.ndim)))
                per_pair = per_pair + kl_betas[s0] * kl
            else:
                per_stream_kl = {
                    s: ((new_pred[s] - ref_pred[s]) ** 2).reshape(bsz, -1).mean(dim=1) for s in group.streams
                }
                weighted_kl = {s: kl_betas[s] * per_stream_kl[s] for s in group.streams}
                kl = view.combine_mean_scalar(per_stream_kl, x0_by_stream)
                per_pair = per_pair + view.combine_mean_scalar(weighted_kl, x0_by_stream)

        group_loss_sum = per_pair.sum()
        weighted_group = group.loss_weight * group_loss_sum if group.loss_weight != 1.0 else group_loss_sum
        total_loss_sum = weighted_group if total_loss_sum is None else total_loss_sum + weighted_group

        with torch.no_grad():
            t_mean_per_pair = view.combine_mean_scalar(prepared.timesteps, prepared.latents)
            metrics.emit_mean("nft_r_mean", total=r.sum(), count=bsz)
            metrics.emit_mean("nft_pos_loss", total=pos_loss.sum(), count=bsz)
            metrics.emit_mean("nft_neg_loss", total=neg_loss.sum(), count=bsz)
            metrics.emit_mean("nft_adv_mean", total=group_adv.sum(), count=bsz)
            metrics.emit_mean("nft_t_mean", total=t_mean_per_pair.sum(), count=bsz)
            metrics.emit_mean("adv_abs_mean", total=group_adv.abs().sum(), count=bsz)
            if kl is not None:
                metrics.emit_mean("kl_loss", total=kl.sum(), count=bsz)
            if suffix is not None:
                metrics.emit_mean(f"loss_{suffix}", total=group_loss_sum * num_timesteps, count=bsz)
                metrics.emit_mean(f"nft_loss_{suffix}", total=group_loss_sum * num_timesteps, count=bsz)
                metrics.emit_mean(f"nft_loss_per_pair_{suffix}", total=group_loss_sum, count=bsz)
                metrics.emit_mean(f"nft_r_mean_{suffix}", total=r.sum(), count=bsz)
                metrics.emit_mean(f"nft_pos_loss_{suffix}", total=pos_loss.sum(), count=bsz)
                metrics.emit_mean(f"nft_neg_loss_{suffix}", total=neg_loss.sum(), count=bsz)
                metrics.emit_mean(f"nft_adv_mean_{suffix}", total=group_adv.sum(), count=bsz)
                metrics.emit_mean(f"nft_t_mean_{suffix}", total=t_mean_per_pair.sum(), count=bsz)
                metrics.emit_mean(f"adv_abs_mean_{suffix}", total=group_adv.abs().sum(), count=bsz)
                if kl is not None:
                    metrics.emit_mean(f"kl_loss_{suffix}", total=kl.sum(), count=bsz)

    assert total_loss_sum is not None
    with torch.no_grad():
        metrics.emit_mean("loss", total=total_loss_sum * num_timesteps, count=bsz)
        metrics.emit_mean("nft_loss", total=total_loss_sum * num_timesteps, count=bsz)
        metrics.emit_mean("nft_loss_per_pair", total=total_loss_sum, count=bsz)
        metrics.emit_mean(
            "nft_num_timesteps",
            total=torch.tensor(float(num_timesteps), device=ctx.device, dtype=torch.float32),
            count=1,
        )

    return total_loss_sum
