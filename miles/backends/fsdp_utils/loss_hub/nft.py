"""DiffusionNFT batch preparation and stream-view loss formula."""

from __future__ import annotations

import functools

import torch

from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch, PreparedBatches
from miles.backends.fsdp_utils.metrics import emit_stream_mean, emit_stream_view_means
from miles.streams.view import StreamView
from miles.utils.hash_utils import stable_hash
from miles.utils.metric_buffer import MetricBuffer
from miles.utils.train_data_utils import stack_train_pair_field, stack_train_pair_scalars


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
    timesteps = stack_train_pair_field(batch, "timestep", device)
    timesteps_for_model = {
        stream_name: config.process_sigma_as_timesteps_input(sigmas) for stream_name, sigmas in timesteps.items()
    }
    advantage = stack_train_pair_scalars(batch, "advantage", device)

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


NFT_STREAM_VIEW_METRIC_KEYS: tuple[str, ...] = (
    "nft_loss",
    "nft_loss_per_pair",
    "nft_r_mean",
    "nft_pos_loss",
    "nft_neg_loss",
    "nft_adv_mean",
    "nft_t_mean",
    "adv_abs_mean",
)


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
    group = args.stream_group
    beta = args.diffusion_nft_beta
    adv_clip_max = args.diffusion_adv_clip_max
    use_adaptive = args.diffusion_nft_adaptive_weight
    x0_by_stream = prepared.extras["x0"]
    bsz = len(batch)
    num_timesteps = batch[0]["nft_num_timesteps"]
    forward_streams = (args.primary_stream, *args.forward_extra_streams)

    total_loss_sum: torch.Tensor | None = None

    for view, stream_view_adv in group.iter_views(prepared.advantage):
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

        view_loss_sum = per_pair.sum()
        weighted_view_loss = view.weight_loss(view_loss_sum)
        total_loss_sum = weighted_view_loss if total_loss_sum is None else total_loss_sum + weighted_view_loss

        with torch.no_grad():
            t_view = view.mean_scalar(prepared.timesteps, x0_by_stream)
            emit_stream_view_means(
                metrics,
                group,
                view,
                {
                    "nft_loss": view_loss_sum * num_timesteps,
                    "nft_loss_per_pair": view_loss_sum,
                    "nft_r_mean": r.sum(),
                    "nft_pos_loss": pos_loss.sum(),
                    "nft_neg_loss": neg_loss.sum(),
                    "nft_adv_mean": stream_view_adv.sum(),
                    "nft_t_mean": t_view.sum(),
                    "adv_abs_mean": stream_view_adv.abs().sum(),
                },
                count=bsz,
                view_loss_total=view_loss_sum * num_timesteps,
            )

    assert total_loss_sum is not None
    positive_kl_betas = {
        stream_name: kl_beta for stream_name, kl_beta in args.diffusion_kl_beta.items() if kl_beta > 0
    }
    kl_sum_by_stream: dict[str, torch.Tensor] = {}
    if positive_kl_betas:
        if ref_pred is None:
            raise ValueError("NFT KL requires a reference DiT forward; set --ref-mode lora_base or ref")
        for stream_name in positive_kl_betas:
            stream_pred = new_pred[stream_name]
            stream_kl = ((stream_pred - ref_pred[stream_name]) ** 2).mean(dim=tuple(range(1, stream_pred.ndim)))
            kl_sum_by_stream[stream_name] = stream_kl.sum()
        total_loss_sum = total_loss_sum + functools.reduce(
            torch.add,
            (kl_beta * kl_sum_by_stream[stream_name] for stream_name, kl_beta in positive_kl_betas.items()),
        )

    with torch.no_grad():
        metrics.emit_mean("loss", total=total_loss_sum * num_timesteps, count=bsz)
        metrics.emit_mean(
            "nft_num_timesteps",
            total=torch.tensor(float(num_timesteps), device=ctx.device, dtype=torch.float32),
            count=1,
        )
        if kl_sum_by_stream:
            metrics.emit_mean("kl_loss", total=functools.reduce(torch.add, kl_sum_by_stream.values()), count=bsz)
            for stream_name, stream_kl_sum in kl_sum_by_stream.items():
                emit_stream_mean(
                    metrics, "kl_loss", stream_name, streams=forward_streams, total=stream_kl_sum, count=bsz
                )

    return total_loss_sum


nft_loss_formula.stream_view_metric_keys = NFT_STREAM_VIEW_METRIC_KEYS
