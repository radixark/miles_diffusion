"""Multi-stream DiffusionART (`separate` & `flatten`) across LTX-AV and MiniMax H3.

    Flow-GRPO ODE train pairs + per-view raw_reward dict
        │
        ▼
    attach_reward_guidance ──► per-view G(c) + round-robin optimizer windows
        ├── single-stream parity & unsuffixed metrics ─► [1] test_single_stream_art_bitwise_parity_and_metrics
        ├── separate independent G_s & view metrics ───► [2] test_multistream_art_separate_guidance_and_stream_view_metrics
        ├── flatten joint G(c) & joint trust mask ─────► [3] test_multistream_art_flatten_joint_guidance_and_mask
        └── real H3 t2va & LTX-AV joint backward ──────► [4] test_tiny_h3_and_ltx_av_joint_art_forward_backward
"""

from __future__ import annotations

import sys
import types
from argparse import Namespace
from dataclasses import dataclass

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci
from torch import nn

from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig
from miles.backends.fsdp_utils.configs.ltx import LTXAVTrainPipelineConfig
from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.backends.fsdp_utils.loss_hub import ART_STREAM_VIEW_METRIC_KEYS
from miles.backends.fsdp_utils.loss_hub.art import art_loss_formula, attach_reward_guidance, reward_guidance
from miles.backends.fsdp_utils.loss_hub.flow_grpo import prepare_flow_grpo_batch
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext
from miles.backends.fsdp_utils.metrics import new_metric_buffer
from miles.backends.fsdp_utils.models.native.h3.modeling import H3Transformer
from miles.ray.data_conversion_hub.art import expand_samples_to_train_pairs
from miles.rollout.step_strategy_hub import sde_window
from miles.streams import build_stream_views
from miles.utils.types import CondKwargs, DenoisingEnv, DiTTrajectory, RolloutStreamData, Sample

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])


class _StubConfig:
    cfg_batching = False
    process_timestep_as_input = TrainPipelineConfig.process_timestep_as_input

    def prepare_cond_kwargs(self, cond, device):
        return {}

    def collate_cond_for_sample_batch(self, conds, device, pad_to_len=None):
        return {}


def _art_args(
    *,
    streams=("visual", "audio"),
    mode="separate",
    raw_loss_weight=None,
    mask_threshold=1e-5,
) -> Namespace:
    stream_views = build_stream_views(
        streams, mode=mode if len(streams) > 1 else None, raw_loss_weight=raw_loss_weight
    )
    return Namespace(
        primary_stream="visual",
        forward_extra_streams=[s for s in streams if s != "visual"] or (["audio"] if "audio" in streams else []),
        fsdp_supervised_streams=list(streams),
        stream_views=stream_views,
        n_samples_per_prompt=2,
        num_steps_per_rollout=2,
        diffusion_art_mask_threshold=mask_threshold,
        diffusion_art_reference_mse_beta=0.0,
        diffusion_adv_clip_max=5.0,
        diffusion_guidance_scale=1.0,
        diffusion_true_cfg_scale=None,
    )


def _make_ode_samples(*, num_steps=2, with_audio=True, env: DenoisingEnv | None = None) -> list[Sample]:
    trained_steps, returned_steps, _ = sde_window(
        Namespace(diffusion_num_sde_steps=num_steps, diffusion_sde_window_range=None),
        Sample(),
        num_steps=num_steps,
        seed=0,
    )
    gen = torch.Generator().manual_seed(11)
    denoising_env = env or DenoisingEnv(pos_cond_kwargs=CondKwargs(), neg_cond_kwargs=None)
    samples = []
    for idx in range(2):
        v_sigmas = torch.linspace(1.0, 0.0, num_steps + 1)
        v_traj = DiTTrajectory(
            latents=torch.randn(len(returned_steps), 2, 3, generator=gen),
            timesteps=v_sigmas * 1000.0,
            sigmas=v_sigmas,
            latent_step_indices=torch.tensor(returned_steps),
        )
        extra_streams = {}
        if with_audio:
            a_sigmas = torch.tensor([1.0, 0.3, 0.0]) if num_steps == 2 else v_sigmas
            a_traj = DiTTrajectory(
                latents=torch.randn(len(returned_steps), 4, generator=gen),
                timesteps=a_sigmas * 1000.0,
                sigmas=a_sigmas,
                latent_step_indices=torch.tensor(returned_steps),
            )
            extra_streams["audio"] = RolloutStreamData(
                dit_trajectory=a_traj,
                rollout_log_probs=torch.zeros(num_steps),
            )
        samples.append(
            Sample(
                index=idx,
                prompt="prompt0",
                rollout_log_probs=torch.zeros(num_steps),
                dit_trajectory=v_traj,
                extra_streams=extra_streams,
                denoising_env=denoising_env,
                train_metadata={"sde_step_indices": trained_steps},
            )
        )
    return samples


def test_single_stream_art_bitwise_parity_and_metrics():
    """Catches drift in single-stream reward_guidance, fp32 ART loss, or unsuffixed metric names."""
    args = _art_args(streams=("visual",))
    args.forward_extra_streams = []
    samples = _make_ode_samples(with_audio=False)
    ctx = DiffusionLossContext(
        models={"transformer": nn.Identity()},
        train_pipeline_config=_StubConfig(),
        sde_backends={},
        args=args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    raw = {"visual": [0.2, 0.8]}
    adv = {"visual": [-1.0, 1.0]}
    pairs = attach_reward_guidance(ctx, expand_samples_to_train_pairs(args, samples, adv, raw)["train_data"])
    ref_g = reward_guidance(
        torch.stack([s.dit_trajectory.latents[-1] for s in samples]),
        torch.tensor([0.2, 0.8]),
        2,
    )[0]
    assert torch.equal(pairs[0]["reward_guidance"]["visual"], ref_g)

    win0 = pairs[:2]
    prep0 = prepare_flow_grpo_batch(ctx, win0, microbatch_id=0, optim_step_idx=0).actor
    vel = torch.randn(2, 2, 3, generator=torch.Generator().manual_seed(5))
    metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual",),
        stream_views=args.stream_views,
        stream_view_metric_keys=ART_STREAM_VIEW_METRIC_KEYS,
    )
    loss = art_loss_formula(
        ctx,
        win0,
        prep0,
        new_pred={"visual": vel},
        old_pred=None,
        ref_pred=None,
        metrics=metrics,
        optim_step_idx=0,
        train_output_inputs=[],
        old_log_prob_from_new=True,
    )
    # At v == v_old, each pair contributes its sigma (1.0 + 0.5 = 1.5)
    torch.testing.assert_close(loss, torch.tensor(1.5))
    reduced = metrics.reduce()
    assert "art_guided_frac" in reduced and "art_guided_frac_visual" not in reduced


def test_multistream_art_separate_guidance_and_stream_view_metrics():
    """Catches cross-stream guidance coupling, wrong weighted loss scale, or unsuffixed art_* keys in separate mode."""
    args = _art_args(streams=("visual", "audio"), mode="separate", raw_loss_weight="visual=1.0,audio=0.5")
    samples = _make_ode_samples(with_audio=True)
    ctx = DiffusionLossContext(
        models={"transformer": nn.Identity()},
        train_pipeline_config=_StubConfig(),
        sde_backends={},
        args=args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    # Visual rewards vary (0.1 vs 0.9 -> guided); audio rewards are tied (0.5 vs 0.5 -> unguided!)
    raw = {"visual": [0.1, 0.9], "audio": [0.5, 0.5]}
    adv = {"visual": [-1.0, 1.0], "audio": [0.0, 0.0]}
    pairs = attach_reward_guidance(ctx, expand_samples_to_train_pairs(args, samples, adv, raw)["train_data"])
    assert torch.count_nonzero(pairs[0]["reward_guidance"]["visual"]) > 0
    assert torch.count_nonzero(pairs[0]["reward_guidance"]["audio"]) == 0

    win0, win1 = pairs[:2], pairs[2:]
    prep1 = prepare_flow_grpo_batch(ctx, win1, microbatch_id=1, optim_step_idx=1).actor
    v_old = {"visual": torch.ones(2, 2, 3), "audio": torch.ones(2, 4)}
    metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual", "audio"),
        stream_views=args.stream_views,
        stream_view_metric_keys=ART_STREAM_VIEW_METRIC_KEYS,
    )
    assert (
        art_loss_formula(
            ctx,
            win1,
            prep1,
            new_pred=v_old,
            old_pred=None,
            ref_pred=None,
            metrics=metrics,
            optim_step_idx=1,
            train_output_inputs=[],
            write_old_log_prob=True,
        )
        is None
    )
    assert set(win1[0]["velocity_old"]) == {"visual", "audio"}

    prep0 = prepare_flow_grpo_batch(ctx, win0, microbatch_id=0, optim_step_idx=0).actor
    loss0 = art_loss_formula(
        ctx,
        win0,
        prep0,
        new_pred=v_old,
        old_pred=None,
        ref_pred=None,
        metrics=metrics,
        optim_step_idx=0,
        train_output_inputs=[],
        old_log_prob_from_new=True,
    )
    reduced = metrics.reduce()
    assert reduced["art_guided_frac_visual"] == 1.0
    assert reduced["art_guided_frac_audio"] == 0.0
    assert "art_guided_frac" not in reduced and "art_masked_frac" not in reduced and "art_step_kl" not in reduced
    assert reduced["loss"] == pytest.approx(1.0 * reduced["loss_visual"] + 0.5 * reduced["loss_audio"])
    assert loss0.item() == pytest.approx(1.5)


def test_multistream_art_flatten_joint_guidance_and_mask():
    """Catches per-stream splitting in flatten mode where guidance, masking, and metrics must be joint."""
    args = _art_args(streams=("visual", "audio"), mode="flatten", mask_threshold=1e-5)
    samples = _make_ode_samples(with_audio=True)
    ctx = DiffusionLossContext(
        models={"transformer": nn.Identity()},
        train_pipeline_config=_StubConfig(),
        sde_backends={},
        args=args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    pairs = attach_reward_guidance(
        ctx,
        expand_samples_to_train_pairs(args, samples, {"joint": [-1.0, 1.0]}, {"joint": [0.2, 0.8]})["train_data"],
    )
    assert set(pairs[0]["reward_guidance"]) == {"joint"}
    assert pairs[0]["reward_guidance"]["joint"].shape == (2 * 3 + 4,)

    # Window 0 at v == v_old weights each stream's squared guidance by its own sigma_s (visual: [1.0, 0.5], audio: [1.0, 0.3])
    win0 = pairs[:2]
    prep0 = prepare_flow_grpo_batch(ctx, win0, microbatch_id=0, optim_step_idx=0).actor
    v_zero = {"visual": torch.zeros(2, 2, 3), "audio": torch.zeros(2, 4)}
    joint_unit = pairs[0]["reward_guidance"]["joint"]
    joint_unit = joint_unit / joint_unit.square().mean().sqrt()
    expected_win0 = (1.0 * 1.0) + (
        (6 * 0.5 * joint_unit[:6].square().mean() + 4 * 0.3 * joint_unit[6:].square().mean()) / 10.0
    )
    loss_win0 = art_loss_formula(
        ctx,
        win0,
        prep0,
        new_pred=v_zero,
        old_pred=None,
        ref_pred=None,
        metrics=new_metric_buffer(
            None,
            torch.device("cpu"),
            ["transformer"],
            streams=("visual", "audio"),
            stream_views=args.stream_views,
            stream_view_metric_keys=ART_STREAM_VIEW_METRIC_KEYS,
        ),
        optim_step_idx=0,
        train_output_inputs=[],
        old_log_prob_from_new=True,
    )
    torch.testing.assert_close(loss_win0, expected_win0)

    win1 = pairs[2:]
    prep1 = prepare_flow_grpo_batch(ctx, win1, microbatch_id=1, optim_step_idx=1).actor
    v_old = {"visual": torch.zeros(2, 2, 3), "audio": torch.zeros(2, 4)}
    metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual", "audio"),
        stream_views=args.stream_views,
        stream_view_metric_keys=ART_STREAM_VIEW_METRIC_KEYS,
    )
    art_loss_formula(
        ctx,
        win1,
        prep1,
        new_pred=v_old,
        old_pred=None,
        ref_pred=None,
        metrics=metrics,
        optim_step_idx=1,
        train_output_inputs=[],
        write_old_log_prob=True,
    )
    # Push velocity far outward along -G so joint KL >= threshold masks BOTH streams together
    joint_g = win1[0]["reward_guidance"]["joint"]
    v_pushed = {
        "visual": (-0.5 * joint_g[:6]).view(1, 2, 3).expand(2, 2, 3),
        "audio": (-0.5 * joint_g[6:]).view(1, 4).expand(2, 4),
    }
    masked_loss = art_loss_formula(
        ctx,
        win1,
        prep1,
        new_pred=v_pushed,
        old_pred=None,
        ref_pred=None,
        metrics=metrics,
        optim_step_idx=1,
        train_output_inputs=[],
    )
    reduced = metrics.reduce()
    assert masked_loss.item() == 0.0
    assert reduced["art_masked_frac"] == 1.0 and reduced["art_guided_frac"] == 1.0
    assert not any(key.endswith("_joint") for key in reduced)


def test_tiny_h3_and_ltx_av_joint_art_forward_backward(monkeypatch):
    """Catches runtime forward/recompute/backward bugs on H3 t2va and LTX-AV under multi-stream DiffusionART."""
    # --- Part A: Real H3Transformer t2va packed forward + backward (micro_batch_size=1) ---
    torch.manual_seed(13)
    h3_model = H3Transformer(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=32,
        in_channels=24,
        audio_in_channels=32,
        patch_size=(1, 2, 2),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=24,
        time_embed_dim=16,
        rope_freq_dim=2,
    )
    layout = {
        "img_pos": torch.tensor([2, 3, 4]),
        "audio_pos": torch.tensor([5, 6]),
        "text_pos": torch.tensor([0, 1]),
        "update_mask": torch.tensor([True, True, True]),
        "img_position_ids": torch.arange(24.0).view(8, 3),
        "cu_seqlens": torch.tensor([0, 7, 8]),
    }
    h3_env = DenoisingEnv(
        pos_cond_kwargs=CondKwargs(
            encoder_hidden_states=[torch.ones(2, 8)],
            h3_packed_layout=layout,
            h3_token_tags=torch.tensor([1, 1, 0, 0, 0, 2, 2, -1]),
        ),
        neg_cond_kwargs=None,
    )
    trained_steps, returned_steps, _ = sde_window(
        Namespace(diffusion_num_sde_steps=1, diffusion_sde_window_range=None), Sample(), num_steps=1, seed=0
    )
    sigmas = torch.tensor([1.0, 0.0])
    h3_samples = [
        Sample(
            index=idx,
            prompt="h3",
            rollout_log_probs=torch.zeros(1),
            dit_trajectory=DiTTrajectory(
                latents=torch.randn(len(returned_steps), 3, 96),
                timesteps=sigmas * 1000.0,
                sigmas=sigmas,
                latent_step_indices=torch.tensor(returned_steps),
            ),
            extra_streams={
                "audio": RolloutStreamData(
                    dit_trajectory=DiTTrajectory(
                        latents=torch.randn(len(returned_steps), 2, 32),
                        timesteps=sigmas * 1000.0,
                        sigmas=sigmas,
                        latent_step_indices=torch.tensor(returned_steps),
                    ),
                    rollout_log_probs=torch.zeros(1),
                )
            },
            denoising_env=h3_env,
            train_metadata={"sde_step_indices": trained_steps},
        )
        for idx in range(2)
    ]
    h3_cfg = H3TrainPipelineConfig()
    h3_args = _art_args(streams=("visual", "audio"), mode="separate", raw_loss_weight="visual=1.0,audio=0.5")
    h3_ctx = DiffusionLossContext(
        models={"transformer": h3_model},
        train_pipeline_config=h3_cfg,
        sde_backends={},
        args=h3_args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    h3_pairs = attach_reward_guidance(
        h3_ctx,
        expand_samples_to_train_pairs(
            h3_args,
            h3_samples,
            {"visual": [-1.0, 1.0], "audio": [1.0, -1.0]},
            {"visual": [0.1, 0.9], "audio": [0.8, 0.2]},
        )["train_data"],
    )
    one_pair = [h3_pairs[0]]
    h3_prep = prepare_flow_grpo_batch(h3_ctx, one_pair, microbatch_id=0, optim_step_idx=0).actor
    h3_pred = h3_cfg.compute_noise_pred(
        model=h3_model,
        latents_input=h3_prep.latents,
        timesteps_input=h3_prep.timesteps_for_model,
        pos_cond=h3_prep.pos_cond,
        neg_cond=None,
        joint_cond=None,
        use_cfg=False,
        cfg_batching=False,
        guidance_scale=1.0,
        true_cfg_scale=None,
    )
    h3_metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual", "audio"),
        stream_views=h3_args.stream_views,
        stream_view_metric_keys=ART_STREAM_VIEW_METRIC_KEYS,
    )
    h3_loss = art_loss_formula(
        h3_ctx,
        one_pair,
        h3_prep,
        new_pred=h3_pred,
        old_pred=None,
        ref_pred=None,
        metrics=h3_metrics,
        optim_step_idx=0,
        train_output_inputs=[],
        old_log_prob_from_new=True,
    )
    h3_loss.backward()
    assert h3_model.proj_out.weight.grad is not None and h3_model.proj_out.weight.grad.abs().sum() > 0
    assert h3_model.audio_proj_out.weight.grad is not None and h3_model.audio_proj_out.weight.grad.abs().sum() > 0

    # --- Part B: LTX-AV joint flatten forward + backward ---
    @dataclass(frozen=True)
    class _Modality:
        latent: torch.Tensor
        sigma: torch.Tensor
        timesteps: torch.Tensor
        positions: torch.Tensor
        context: torch.Tensor
        enabled: bool = True
        context_mask: torch.Tensor | None = None

    modality_mod = types.ModuleType("ltx_core.model.transformer.modality")
    modality_mod.Modality = _Modality
    utils_mod = types.ModuleType("ltx_core.utils")
    utils_mod.to_denoised = lambda sample, velocity, sigma, calc_dtype=torch.float32: (
        sample.to(calc_dtype) - velocity.to(calc_dtype) * sigma.to(calc_dtype)
    ).to(sample.dtype)
    for mod_name in ("ltx_core", "ltx_core.model", "ltx_core.model.transformer"):
        monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    monkeypatch.setitem(sys.modules, "ltx_core.model.transformer.modality", modality_mod)
    monkeypatch.setitem(sys.modules, "ltx_core.utils", utils_mod)

    class _TinyLtxAv(nn.Module):
        def __init__(self):
            super().__init__()
            self.v_weight = nn.Parameter(torch.tensor(0.7))
            self.a_weight = nn.Parameter(torch.tensor(0.5))

        def forward(self, *, video, audio, perturbations):
            return video.latent * self.v_weight, audio.latent * self.a_weight

    ltx_cfg = LTXAVTrainPipelineConfig()
    ltx_cfg.configure(
        Namespace(diffusion_height=64, diffusion_width=96, diffusion_output_num_frames=9, diffusion_fps=24)
    )
    ltx_env = DenoisingEnv(
        pos_cond_kwargs=CondKwargs(
            encoder_hidden_states=[torch.randn(4, 8)], audio_encoder_hidden_states=[torch.randn(4, 8)]
        ),
        neg_cond_kwargs=None,
    )
    ltx_samples = [
        Sample(
            index=idx,
            prompt="ltx",
            rollout_log_probs=torch.zeros(1),
            dit_trajectory=DiTTrajectory(
                latents=torch.randn(len(returned_steps), 12, 16),
                timesteps=sigmas * 1000.0,
                sigmas=sigmas,
                latent_step_indices=torch.tensor(returned_steps),
            ),
            extra_streams={
                "audio": RolloutStreamData(
                    dit_trajectory=DiTTrajectory(
                        latents=torch.randn(len(returned_steps), 5, 16),
                        timesteps=sigmas * 1000.0,
                        sigmas=sigmas,
                        latent_step_indices=torch.tensor(returned_steps),
                    ),
                    rollout_log_probs=torch.zeros(1),
                )
            },
            denoising_env=ltx_env,
            train_metadata={"sde_step_indices": trained_steps},
        )
        for idx in range(2)
    ]
    ltx_model = _TinyLtxAv()
    ltx_args = _art_args(streams=("visual", "audio"), mode="flatten")
    ltx_ctx = DiffusionLossContext(
        models={"transformer": ltx_model},
        train_pipeline_config=ltx_cfg,
        sde_backends={},
        args=ltx_args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    ltx_pairs = attach_reward_guidance(
        ltx_ctx,
        expand_samples_to_train_pairs(ltx_args, ltx_samples, {"joint": [-1.0, 1.0]}, {"joint": [0.2, 0.9]})[
            "train_data"
        ],
    )
    ltx_win = [ltx_pairs[0]]
    ltx_prep = prepare_flow_grpo_batch(ltx_ctx, ltx_win, microbatch_id=0, optim_step_idx=0).actor
    ltx_pred = ltx_cfg.compute_noise_pred(
        model=ltx_model,
        latents_input=ltx_prep.latents,
        timesteps_input=ltx_prep.timesteps_for_model,
        pos_cond=ltx_prep.pos_cond,
        neg_cond=None,
        joint_cond=None,
        use_cfg=False,
        cfg_batching=False,
        guidance_scale=1.0,
        true_cfg_scale=None,
    )
    ltx_metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual", "audio"),
        stream_views=ltx_args.stream_views,
        stream_view_metric_keys=ART_STREAM_VIEW_METRIC_KEYS,
    )
    ltx_loss = art_loss_formula(
        ltx_ctx,
        ltx_win,
        ltx_prep,
        new_pred=ltx_pred,
        old_pred=None,
        ref_pred=None,
        metrics=ltx_metrics,
        optim_step_idx=0,
        train_output_inputs=[],
        old_log_prob_from_new=True,
    )
    ltx_loss.backward()
    assert ltx_model.v_weight.grad is not None and ltx_model.v_weight.grad.abs() > 0
    assert ltx_model.a_weight.grad is not None and ltx_model.a_weight.grad.abs() > 0
