"""DiffusionNFT batch preparation and stream-view loss formula."""

from __future__ import annotations

import torch

from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch, PreparedBatches
from miles.streams.view import StreamView
from miles.utils.hash_utils import stable_hash
from miles.utils.metric_buffer import MetricBuffer
from miles.utils.train_data_utils import stack_train_pair_field, stack_train_pair_stream_view_advantages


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
    """Corrupt clean x0 at each pair's per-stream sigma; CFG-free cond."""
    if len(ctx.models) != 1:
        raise ValueError("DiffusionNFT currently supports a single DiT component")
    device = ctx.device
    config = ctx.train_pipeline_config
    bsz = len(batch)
    x0_by_stream = stack_train_pair_field(batch, "x0", device)
    timesteps = {
        stream_name: torch.tensor(
            [float(pair["timestep"][stream_name]) for pair in batch],
            device=device,
            dtype=torch.float32,
        )
        for stream_name in batch[0]["timestep"]
    }
    timesteps_for_model = {
        stream_name: config.process_sigma_as_timesteps_input(sigmas) for stream_name, sigmas in timesteps.items()
    }
    advantage = torch.tensor([float(pair["advantage"]) for pair in batch], device=device, dtype=torch.float32)
    stream_view_advantages = stack_train_pair_stream_view_advantages(batch, device)

    component_name, model = next(iter(ctx.models.items()))
    pos_list = [config.prepare_cond_kwargs(batch[i]["denoising_env"].pos_cond_kwargs, device) for i in range(bsz)]
    pos_cond = config.collate_cond_for_sample_batch(pos_list, device, pad_to_len=pad_to_len)

    latents: dict[str, torch.Tensor] = {}
    for stream_name, x0 in x0_by_stream.items():
        # Omit the stream name for the primary stream so single-stream runs keep the exact seed tuple of e2e standards.
        seed_parts = (
            ("nft_corrupt", int(ctx.args.seed), ctx.rollout_id, microbatch_id, ctx.dp_rank)
            if stream_name == ctx.args.primary_stream
            else ("nft_corrupt", int(ctx.args.seed), ctx.rollout_id, microbatch_id, ctx.dp_rank, stream_name)
        )
        noise_generator = torch.Generator(device=device).manual_seed(stable_hash(*seed_parts))
        latents[stream_name] = corrupt(x0, timesteps[stream_name], sample_noise(x0, generator=noise_generator))

    return PreparedBatch(
        latents=latents,
        timesteps=timesteps,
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
        stream_view_advantages=stream_view_advantages,
        extras={"x0": x0_by_stream},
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
    view: StreamView,
    x0: torch.Tensor,
    xt: torch.Tensor,
    t_exp: torch.Tensor,
    new_pred: torch.Tensor,
    old_pred: torch.Tensor,
    beta: float,
    use_adaptive: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    positive_pred = beta * new_pred + (1.0 - beta) * old_pred
    negative_pred = (1.0 + beta) * old_pred - beta * new_pred
    x0_pos = xt.to(dtype=new_pred.dtype) - t_exp.to(dtype=new_pred.dtype) * positive_pred
    x0_neg = xt.to(dtype=new_pred.dtype) - t_exp.to(dtype=new_pred.dtype) * negative_pred
    x0_tgt = x0.to(dtype=new_pred.dtype)
    if use_adaptive:
        with torch.no_grad():
            weight_pos = (
                view.reduce_mean((x0_pos.detach().double() - x0_tgt.double()).abs(), keepdim=True)
                .clamp(min=1e-5)
                .to(dtype=new_pred.dtype)
            )
            weight_neg = (
                view.reduce_mean((x0_neg.detach().double() - x0_tgt.double()).abs(), keepdim=True)
                .clamp(min=1e-5)
                .to(dtype=new_pred.dtype)
            )
        pos_loss = view.reduce_mean((x0_pos - x0_tgt) ** 2 / weight_pos)
        neg_loss = view.reduce_mean((x0_neg - x0_tgt) ** 2 / weight_neg)
    else:
        pos_loss = view.reduce_mean((x0_pos - x0_tgt) ** 2)
        neg_loss = view.reduce_mean((x0_neg - x0_tgt) ** 2)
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
    """Dual-policy x0-MSE against pi_old per `StreamView`, plus per-stream KL regularization."""
    args = ctx.args
    beta = args.diffusion_nft_beta
    adv_clip_max = args.diffusion_adv_clip_max
    use_adaptive = args.diffusion_nft_adaptive_weight
    x0_by_stream = prepared.extras["x0"]
    bsz = len(batch)
    num_timesteps = batch[0]["nft_num_timesteps"]
    multi_stream_run = len(args.forward_extra_streams) > 0

    total_loss_sum: torch.Tensor | None = None
    total_kl_sum: torch.Tensor | None = None

    for view, stream_view_adv, suffix in args.stream_group.iter_views(prepared.stream_view_advantages):
        x0 = view.cat_tensor(x0_by_stream)
        xt = view.cat_tensor(prepared.latents)
        t_exp = view.cat_broadcast(prepared.timesteps, x0_by_stream)
        r = nft_r_from_advantages(stream_view_adv, adv_clip_max=adv_clip_max)
        pos_loss, neg_loss = nft_branch_losses(
            view=view,
            x0=x0,
            xt=xt,
            t_exp=t_exp,
            new_pred=view.cat_tensor(new_pred),
            old_pred=view.cat_tensor(old_pred),
            beta=beta,
            use_adaptive=use_adaptive,
        )
        r_b = r.to(dtype=pos_loss.dtype)
        per_pair = (r_b * pos_loss / beta + (1.0 - r_b) * neg_loss / beta) * adv_clip_max

        total_elems = x0[0].numel()
        for stream_name in view.streams:
            kl_beta = args.diffusion_kl_beta[stream_name]
            if kl_beta > 0:
                stream_pred = new_pred[stream_name]
                stream_kl = ((stream_pred - ref_pred[stream_name]) ** 2).mean(dim=tuple(range(1, stream_pred.ndim)))
                elem_share = stream_pred[0].numel() / total_elems
                kl_scale = kl_beta if elem_share == 1.0 else elem_share * kl_beta
                per_pair = per_pair + kl_scale * stream_kl
                with torch.no_grad():
                    kl_sum = stream_kl.sum()
                    weighted_kl = view.weight_loss(kl_sum if elem_share == 1.0 else elem_share * kl_sum)
                    total_kl_sum = weighted_kl if total_kl_sum is None else total_kl_sum + weighted_kl
                    if multi_stream_run:
                        metrics.emit_mean(f"kl_loss_{stream_name}", total=kl_sum, count=bsz)

        view_loss_sum = per_pair.sum()
        weighted_view_loss = view.weight_loss(view_loss_sum)
        total_loss_sum = weighted_view_loss if total_loss_sum is None else total_loss_sum + weighted_view_loss

        with torch.no_grad():
            tag = "" if suffix is None else f"_{suffix}"
            t_view = view.mean_scalar(prepared.timesteps, x0_by_stream)
            if suffix is not None:
                metrics.emit_mean(f"loss{tag}", total=view_loss_sum * num_timesteps, count=bsz)
            metrics.emit_mean(f"nft_loss{tag}", total=view_loss_sum * num_timesteps, count=bsz)
            metrics.emit_mean(f"nft_loss_per_pair{tag}", total=view_loss_sum, count=bsz)
            metrics.emit_mean(f"nft_r_mean{tag}", total=r.sum(), count=bsz)
            metrics.emit_mean(f"nft_pos_loss{tag}", total=pos_loss.sum(), count=bsz)
            metrics.emit_mean(f"nft_neg_loss{tag}", total=neg_loss.sum(), count=bsz)
            metrics.emit_mean(f"nft_adv_mean{tag}", total=stream_view_adv.sum(), count=bsz)
            metrics.emit_mean(f"nft_t_mean{tag}", total=t_view.sum(), count=bsz)
            metrics.emit_mean(f"adv_abs_mean{tag}", total=stream_view_adv.abs().sum(), count=bsz)

    assert total_loss_sum is not None
    with torch.no_grad():
        metrics.emit_mean("loss", total=total_loss_sum * num_timesteps, count=bsz)
        metrics.emit_mean(
            "nft_num_timesteps",
            total=torch.tensor(float(num_timesteps), device=ctx.device, dtype=torch.float32),
            count=1,
        )
        if total_kl_sum is not None:
            metrics.emit_mean("kl_loss", total=total_kl_sum, count=bsz)

    return total_loss_sum
