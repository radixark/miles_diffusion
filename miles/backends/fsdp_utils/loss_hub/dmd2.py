"""DMD2 hooks: the critic group learns and scores the student's samples; the actor follows the scores.

--dmd2-critic-scoring picks how the critic scores its last step's samples: ``reuse-critic-step`` scores them with
that step's training forward (the critic hooks' last step is the scoring batch), ``original`` scores them with a
separate draw and forward (the last step's actor-forward batch) before the critic trains that step on them, as
tianweiy/DMD2 does.
"""

from __future__ import annotations

import dataclasses

import torch

from miles.backends.fsdp_utils.loss_hub.sft import sft_batch, sft_loss_formula
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch, PreparedBatches
from miles.backends.fsdp_utils.metrics import record_rollout_train_abs_diff, step_metric_key
from miles.utils.metric_buffer import MetricBuffer
from miles.utils.train_data_utils import stack_train_pair_field


def prepare_critic_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
) -> PreparedBatches:
    """SFT flow matching on the student's x0 predictions of every stream, conditioned on their rollout prompts.

    The last step's samples are scored at their noisy inputs. Under --dmd2-critic-scoring reuse-critic-step that step
    trains on the scoring draw (grid points from the scoring range) with the teacher on the same inputs. Under
    original it trains plain SFT, and the scoring draw is the teacher's and the critic's actor-forward input.
    """
    if _is_scoring_step(ctx, optim_step_idx):
        scoring = scoring_batch(
            ctx, batch, microbatch_id=microbatch_id, optim_step_idx=optim_step_idx, pad_to_len=pad_to_len
        )
        return PreparedBatches(actor=scoring, teacher=_teacher_batch(ctx, batch, scoring, pad_to_len=pad_to_len))
    sft = sft_batch(
        ctx, _sft_pairs(ctx, batch), microbatch_id=microbatch_id, optim_step_idx=optim_step_idx, pad_to_len=pad_to_len
    )
    if not _is_scored_before_training(ctx, optim_step_idx):
        return PreparedBatches(actor=sft)
    # Its own draw on this micro-batch, one no training forward shares.
    scoring = scoring_batch(
        ctx, batch, microbatch_id=microbatch_id, optim_step_idx=optim_step_idx, pad_to_len=pad_to_len, draw="scoring"
    )
    return PreparedBatches(
        actor=sft, teacher=_teacher_batch(ctx, batch, scoring, pad_to_len=pad_to_len), actor_forward=scoring
    )


def scoring_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
    draw: str = "sample",
) -> PreparedBatch:
    """The critic's SFT draw on the student's x0 at grid points in --dmd2-score-sigma-range."""
    return sft_batch(
        ctx,
        _sft_pairs(ctx, batch),
        microbatch_id=microbatch_id,
        optim_step_idx=optim_step_idx,
        pad_to_len=pad_to_len,
        grid_index_range=_score_grid_index_range(ctx),
        draw=draw,
    )


def _sft_pairs(ctx: DiffusionLossContext, batch: list[dict]) -> list[dict]:
    config = ctx.train_pipeline_config
    return [
        {
            "latent": pair["x0"],
            "cond_kwargs": config.prepare_cond_kwargs(pair["denoising_env"].pos_cond_kwargs, ctx.device),
        }
        for pair in batch
    ]


def _score_grid_index_range(ctx: DiffusionLossContext) -> tuple[int, int]:
    min_sigma, max_sigma = ctx.args.dmd2_score_sigma_range
    num_train_timesteps = ctx.train_pipeline_config.num_train_timesteps
    # Grid index i carries the unshifted sigma 1 - i / num_train_timesteps.
    return round(num_train_timesteps * (1 - max_sigma)), round(num_train_timesteps * (1 - min_sigma))


def _teacher_batch(
    ctx: DiffusionLossContext, batch: list[dict], scoring: PreparedBatch, *, pad_to_len: int | None
) -> PreparedBatch:
    """The teacher's input: ``scoring``'s noisy latents at --dmd2-teacher-guidance-scale, with the rollout's negative
    cond collated for its CFG when the scale needs one."""
    config = ctx.train_pipeline_config
    guidance_scale = ctx.args.dmd2_teacher_guidance_scale
    unguided = dataclasses.replace(
        scoring, use_cfg=False, cfg_batching=False, guidance_scale=guidance_scale, true_cfg_scale=None
    )
    if guidance_scale <= 1.0:
        return unguided
    envs = [pair["denoising_env"] for pair in batch]
    if any(env.neg_cond_kwargs is None for env in envs):
        raise ValueError(
            "--dmd2-teacher-guidance-scale > 1 needs the rollout's negative cond, "
            "which the engine returns only for requests that run CFG"
        )
    pos_list = [config.prepare_cond_kwargs(env.pos_cond_kwargs, ctx.device) for env in envs]
    neg_list = [config.prepare_cond_kwargs(env.neg_cond_kwargs, ctx.device) for env in envs]
    if config.cfg_batching:
        joint_cond = config.collate_cond_for_sample_batch(pos_list + neg_list, ctx.device, pad_to_len=pad_to_len)
        return dataclasses.replace(unguided, use_cfg=True, cfg_batching=True, joint_cond=joint_cond)
    neg_cond = config.collate_cond_for_sample_batch(neg_list, ctx.device, pad_to_len=pad_to_len)
    return dataclasses.replace(unguided, use_cfg=True, neg_cond=neg_cond)


def critic_loss_formula(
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
    """The SFT loss in --dmd2-critic-loss-space.

    On the last step it also keeps the critic's and the teacher's x0 at each noisy input, before that step's update:
    the critic's from the actor-forward batch when the step carries one, else from the training forward.
    """
    # The SFT formula skips a supervised stream that has no prediction; a rollout's forward predicts every one.
    _require_distilled(ctx, new_pred)
    if teacher_pred is not None:
        if actor_forward_pred is None:
            fake_batch, fake_pred = prepared, new_pred
        else:
            fake_batch, fake_pred = actor_forward_batch, actor_forward_pred
        keep_scores(ctx, batch, fake_batch, fake_pred, teacher_batch, teacher_pred, train_output_inputs)
    if ctx.args.dmd2_critic_loss_space == "x0":
        # x0 = x_sigma - sigma v, so the MSE on x0 weights the velocity MSE by sigma^2.
        new_pred = _x0(prepared, new_pred)
        x0_target = _x0(prepared, prepared.extras["target"])
        prepared = dataclasses.replace(prepared, extras={**prepared.extras, "target": x0_target})
    return sft_loss_formula(
        ctx,
        batch,
        prepared,
        new_pred=new_pred,
        old_pred=old_pred,
        ref_pred=ref_pred,
        metrics=metrics,
        optim_step_idx=optim_step_idx,
        train_output_inputs=train_output_inputs,
        write_old_log_prob=write_old_log_prob,
        old_log_prob_from_new=old_log_prob_from_new,
    )


def _x0(prepared: PreparedBatch, velocities: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Per stream, ``x0 = x_sigma - sigma v`` at the batch's noisy input."""
    x0 = {}
    for stream_name, velocity in velocities.items():
        latents = prepared.latents[stream_name]
        sigmas = prepared.extras["sigmas"][stream_name].view(-1, *([1] * (latents.ndim - 1)))
        x0[stream_name] = latents - sigmas * velocity.float()
    return x0


def _distilled(ctx: DiffusionLossContext, by_stream: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The entries of the streams --fsdp-supervised-streams names; any other stream is fed and adds no loss."""
    _require_distilled(ctx, by_stream)
    return {stream_name: by_stream[stream_name] for stream_name in ctx.args.fsdp_supervised_streams}


def _require_distilled(ctx: DiffusionLossContext, pred: dict[str, torch.Tensor]) -> None:
    missing = [stream_name for stream_name in ctx.args.fsdp_supervised_streams if stream_name not in pred]
    if missing:
        raise ValueError(
            f"--fsdp-supervised-streams names {missing}, which the forward does not predict; it predicts {list(pred)}"
        )


def keep_scores(
    ctx: DiffusionLossContext,
    batch: list[dict],
    fake_batch: PreparedBatch,
    fake_pred: dict[str, torch.Tensor],
    real_batch: PreparedBatch,
    real_pred: dict[str, torch.Tensor],
    train_output_inputs: list,
) -> None:
    """Per sample and distilled stream, x0_fake = x_s - sigma v_critic and x0_real = x_s - sigma v_teacher, each at
    its own batch's noisy input, for score_last_step_samples."""

    def x0(prepared: PreparedBatch, pred: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return _x0(prepared, {stream_name: v.detach() for stream_name, v in _distilled(ctx, pred).items()})

    real, fake = x0(real_batch, real_pred), x0(fake_batch, fake_pred)
    for index, pair in enumerate(batch):
        train_output_inputs.append(
            (
                pair["sample_index"],
                {stream_name: stream_x0[index] for stream_name, stream_x0 in real.items()},
                {stream_name: stream_x0[index] for stream_name, stream_x0 in fake.items()},
            )
        )


def score_last_step_samples(
    ctx: DiffusionLossContext, train_pairs: list[dict], train_output_inputs: list
) -> dict[int, dict]:
    """The teacher's and the critic's x0 kept at each scored sample's noisy input, by sample and stream."""

    def cpu(by_stream: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {stream_name: x0.cpu() for stream_name, x0 in by_stream.items()}

    return {index: {"x0_real": cpu(real), "x0_fake": cpu(fake)} for index, real, fake in train_output_inputs}


def _is_scoring_step(ctx: DiffusionLossContext, optim_step_idx: int) -> bool:
    """Under reuse-critic-step the last step's training forward is the critic's score; under original no step is."""
    return ctx.args.dmd2_critic_scoring == "reuse-critic-step" and optim_step_idx == ctx.args.num_steps_per_rollout - 1


def _is_scored_before_training(ctx: DiffusionLossContext, optim_step_idx: int) -> bool:
    """Under original the last step's samples are scored by an actor forward, before the critic trains that step."""
    return ctx.args.dmd2_critic_scoring == "original" and optim_step_idx == ctx.args.num_steps_per_rollout - 1


def select_scored_pairs(ctx: DiffusionLossContext, train_pairs: list[dict]) -> list[dict]:
    """The pairs of the critic's last step, which it scored; the actor trains on these only."""
    scores = ctx.external_data["critic"]
    scored = [pair for pair in train_pairs if pair["sample_index"] in scores]
    if len(scored) != len(scores):
        raise ValueError(
            f"the critic scored {len(scores)} samples, but only {len(scored)} of them are in this rank's train pairs"
        )
    return scored


def prepare_generator_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
) -> PreparedBatches:
    """The student's hook: one stage, its training forward on ``generator_batch``."""
    return PreparedBatches(
        actor=generator_batch(
            ctx, batch, microbatch_id=microbatch_id, optim_step_idx=optim_step_idx, pad_to_len=pad_to_len
        )
    )


def generator_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
) -> PreparedBatch:
    """The student's step ``i`` on its own rollout input ``x_i`` of every stream, each at its own time, unguided.

    The pairs carry their own noise, so ``microbatch_id`` and ``optim_step_idx`` are part of every prepare hook's
    signature and unused here.
    """
    if len(ctx.models) != 1:
        raise ValueError("DMD2 currently supports a single DiT component")
    device = ctx.device
    config = ctx.train_pipeline_config
    component_name, model = next(iter(ctx.models.items()))
    timesteps = stack_train_pair_field(batch, "timestep", device)
    pos_list = [config.prepare_cond_kwargs(pair["denoising_env"].pos_cond_kwargs, device) for pair in batch]
    return PreparedBatch(
        latents=stack_train_pair_field(batch, "latent", device),
        timesteps=timesteps,
        timesteps_for_model={
            stream_name: config.process_timestep_as_input(stream_timesteps)
            for stream_name, stream_timesteps in timesteps.items()
        },
        model=model,
        component_name=component_name,
        guidance_scale=1.0,
        use_cfg=False,
        cfg_batching=False,
        true_cfg_scale=None,
        pos_cond=config.collate_cond_for_sample_batch(pos_list, device, pad_to_len=pad_to_len),
        neg_cond=None,
        joint_cond=None,
        advantage=torch.ones(len(batch), device=device, dtype=torch.float32),
        extras={"sigmas": stack_train_pair_field(batch, "sigma", device)},
    )


def dmd2_loss_formula(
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
    """Distribution matching, per distilled stream: x0's gradient is ``g / numel``, ``g = (x0_fake - x0_real) /
    mean|x0 - x0_real|`` over that stream's own elements. A pair's loss sums its streams, so a stream's weight does
    not depend on its size.
    """
    scores = ctx.external_data["critic"]
    device = ctx.device
    bsz = len(batch)
    x0_by_stream = _x0(prepared, new_pred)
    rollout_x0_by_stream = stack_train_pair_field(batch, "x0", device)
    several_streams = len(prepared.latents) > 1
    loss_sum = 0.0
    for stream_name, x0 in _distilled(ctx, x0_by_stream).items():
        x0_real = torch.stack([scores[pair["sample_index"]]["x0_real"][stream_name] for pair in batch]).to(device)
        x0_fake = torch.stack([scores[pair["sample_index"]]["x0_fake"][stream_name] for pair in batch]).to(device)
        reduce_dims = tuple(range(1, x0.ndim))
        with torch.no_grad():
            grad = torch.nan_to_num((x0_fake - x0_real) / (x0 - x0_real).abs().mean(dim=reduce_dims, keepdim=True))
        stream_loss = 0.5 * (x0 - (x0 - grad).detach()).square().mean(dim=reduce_dims)
        loss_sum = loss_sum + stream_loss.sum()

        with torch.no_grad():
            health = {
                "dmd2_grad_abs_mean": grad.abs().mean(dim=reduce_dims),
                "dmd2_score_gap_abs_mean": (x0_fake - x0_real).abs().mean(dim=reduce_dims),
                "dmd2_teacher_dist_abs_mean": (x0 - x0_real).abs().mean(dim=reduce_dims),
                "dmd2_x0_mean": x0.flatten(1).mean(dim=1),
                "dmd2_x0_std": x0.flatten(1).std(dim=1),
            }
            # Unsuffixed keys average the distilled streams; several streams also log each one's own.
            for key, values in health.items():
                metrics.emit_mean(key, total=values.sum(), count=bsz)
                if several_streams:
                    metrics.emit_mean(f"{key}_{stream_name}", total=values.sum(), count=bsz)
            if several_streams:
                metrics.emit_mean(f"loss_{stream_name}", total=stream_loss.sum(), count=bsz)
            for index, pair in enumerate(batch):
                for key in ("dmd2_grad_abs_mean", "dmd2_score_gap_abs_mean", "dmd2_teacher_dist_abs_mean"):
                    metrics.emit_mean(step_metric_key(key, pair["step_index"]), total=health[key][index], count=1)

    with torch.no_grad():
        metrics.emit_mean("loss", total=loss_sum, count=bsz)
        # Train-vs-rollout parity of every stream the forward predicts, distilled or not. Over several streams the
        # unsuffixed key weights each by its element count; the per-step key weights streams and pairs equally.
        for stream_name, x0 in x0_by_stream.items():
            rollout_x0 = rollout_x0_by_stream[stream_name]
            record_rollout_train_abs_diff(
                metrics, "x0", x0, rollout_x0, stream=stream_name if several_streams else None
            )
            per_pair = (x0 - rollout_x0).abs().flatten(1).mean(dim=1)
            for index, pair in enumerate(batch):
                metrics.emit_mean(
                    step_metric_key("x0_mean_abs_diff", pair["step_index"]), total=per_pair[index], count=1
                )
    return loss_sum
