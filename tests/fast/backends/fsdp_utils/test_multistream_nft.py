"""StreamGroup / StreamView projections and multi-stream DiffusionNFT on LTX-AV and MiniMax H3.

    supervised streams + --stream-mode / --stream-loss-weight
        │
        ▼
    build_stream_group ──► StreamGroup(streams, views: tuple[StreamView, ...])
        ├── separate / flatten / invalid flags ────► [1] test_stream_group_and_view_projections
        └── dynamic zero-std filter policies ──────► [2] test_dynamic_filter_policies_across_views
        │
        ▼
    expand_samples_to_train_pairs ──► prepare_nft_batch ──► nft_loss_formula
        ├── single-stream seed & fp32 parity ──────► [3] test_single_stream_nft_bitwise_parity
        ├── separate weighted sum vs flatten ──────► [4] test_multistream_nft_separate_vs_flatten_and_stream_view_metrics
        └── real H3 t2va & LTX-AV joint backward ──► [5] test_tiny_h3_and_ltx_av_joint_nft_forward_backward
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
from miles.backends.fsdp_utils.loss_hub import NFT_STREAM_VIEW_METRIC_KEYS
from miles.backends.fsdp_utils.loss_hub.nft import (
    corrupt,
    nft_loss_formula,
    nft_r_from_advantages,
    prepare_nft_batch,
    sample_noise,
)
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext
from miles.backends.fsdp_utils.metrics import new_metric_buffer
from miles.backends.fsdp_utils.models.native.h3.modeling import H3Transformer
from miles.ray.data_conversion_hub.nft import expand_samples_to_train_pairs
from miles.rollout.filter_hub.dynamic_sampling_filters import check_reward_nonzero_std
from miles.streams import build_stream_group
from miles.utils.hash_utils import stable_hash
from miles.utils.types import CondKwargs, DenoisingEnv, DiTTrajectory, RolloutStreamData, Sample

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])


class _StubConfig:
    num_train_timesteps = 1000
    process_sigma_as_timesteps_input = TrainPipelineConfig.process_sigma_as_timesteps_input

    def prepare_cond_kwargs(self, cond, device):
        return {}

    def collate_cond_for_sample_batch(self, conds, device, pad_to_len=None):
        return {}


def _nft_args(*, streams=("visual", "audio"), mode="separate", raw_loss_weight=None, kl_beta=None) -> Namespace:
    stream_group = build_stream_group(
        streams, mode=mode if len(streams) > 1 else None, raw_loss_weight=raw_loss_weight
    )
    return Namespace(
        seed=42,
        primary_stream="visual",
        forward_extra_streams=[s for s in streams if s != "visual"] or (["audio"] if "audio" in streams else []),
        fsdp_supervised_streams=list(streams),
        stream_group=stream_group,
        diffusion_nft_timestep_strategy_path="miles.ray.data_conversion_hub.nft.drop_final_steps",
        diffusion_nft_num_dropped_timesteps=0,
        diffusion_nft_beta=0.5,
        diffusion_adv_clip_max=5.0,
        diffusion_nft_adaptive_weight=False,
        diffusion_kl_beta=kl_beta or {"visual": 0.0, "audio": 0.0},
    )


def _av_samples() -> list[Sample]:
    env = DenoisingEnv(pos_cond_kwargs=CondKwargs(), neg_cond_kwargs=None)
    v_sigmas = torch.tensor([0.8, 0.4, 0.0])
    a_sigmas = torch.tensor([0.6, 0.2, 0.0])
    samples = []
    for idx in range(2):
        v_traj = DiTTrajectory(
            latents=torch.full((3, 2, 3), float(idx + 1)),
            timesteps=v_sigmas * 1000.0,
            sigmas=v_sigmas,
        )
        a_traj = DiTTrajectory(
            latents=torch.full((3, 4), float(idx + 2)),
            timesteps=a_sigmas * 1000.0,
            sigmas=a_sigmas,
        )
        samples.append(
            Sample(
                index=idx,
                prompt=f"p{idx}",
                dit_trajectory=v_traj,
                extra_streams={"audio": RolloutStreamData(dit_trajectory=a_traj)},
                denoising_env=env,
            )
        )
    return samples


def test_stream_group_and_view_projections():
    """Catches silent fallback when --stream-mode is omitted or wrong tensor rank/reduction in StreamView."""
    with pytest.raises(ValueError, match="require explicit --stream-mode"):
        build_stream_group(("visual", "audio"), mode=None)
    with pytest.raises(ValueError, match="only valid with --stream-mode separate"):
        build_stream_group(("visual", "audio"), mode="flatten", raw_loss_weight="visual=1.0,audio=0.5")
    with pytest.raises(ValueError, match="unknown supervised stream"):
        build_stream_group(("visual", "audio"), mode="separate", raw_loss_weight="other=0.5")
    with pytest.raises(ValueError, match="require multiple supervised streams"):
        build_stream_group(("visual",), mode="flatten")
    with pytest.raises(ValueError, match="expected stream=weight"):
        build_stream_group(("visual", "audio"), mode="separate", raw_loss_weight="0.5")
    with pytest.raises(ValueError, match="Empty entry in --stream-loss-weight"):
        build_stream_group(("visual", "audio"), mode="separate", raw_loss_weight="visual=1.0,")

    sep = build_stream_group(("visual", "audio"), mode="separate", raw_loss_weight="visual=1.0,audio=0.25")
    assert sep.view_names == ("visual", "audio")
    assert [v.loss_weight for v in sep.views] == [1.0, 0.25]

    v_tensor = torch.ones(2, 2, 3)
    a_tensor = torch.full((2, 4), 4.0)
    assert sep.views[0].cat_tensor({"visual": v_tensor, "audio": a_tensor}) is v_tensor

    flat = build_stream_group(("visual", "audio"), mode="flatten")
    assert flat.view_names == ("joint",)
    joint = flat.views[0]
    cat = joint.cat_tensor({"visual": v_tensor, "audio": a_tensor})
    assert cat.shape == (2, 6 + 4)
    # Element-count weighted mean: (6 * 1.0 + 4 * 4.0) / 10 = 2.2
    assert torch.allclose(joint.reduce_mean(cat), torch.tensor([2.2, 2.2]))
    bcast = joint.cat_broadcast(
        {"visual": torch.tensor([0.8, 0.4]), "audio": torch.tensor([0.6, 0.2])},
        {"visual": v_tensor, "audio": a_tensor},
    )
    assert bcast.shape == (2, 10)
    assert torch.allclose(bcast[0, :6], torch.full((6,), 0.8)) and torch.allclose(bcast[0, 6:], torch.full((4,), 0.6))


def test_dynamic_filter_policies_across_views():
    """Catches wrong prompt-group keep/drop decisions across stream_filter_policy='any'|'all'|'primary'."""
    weights_by_view = {"visual": {}, "audio": {}}
    # visual varies (1 vs 3), audio is tied (0.5 vs 0.5)
    samples = [
        Sample(prompt="p", reward={"visual": 1.0, "audio": 0.5}),
        Sample(prompt="p", reward={"visual": 3.0, "audio": 0.5}),
    ]

    def filter_args(policy: str) -> Namespace:
        return Namespace(
            primary_stream="visual",
            reward_key=None,
            reward_weights_by_stream_view=weights_by_view,
            stream_filter_policy=policy,
        )

    assert check_reward_nonzero_std(filter_args("any"), samples).keep is True
    all_out = check_reward_nonzero_std(filter_args("all"), samples)
    assert all_out.keep is False and all_out.reason == "zero_std_audio:0.5"
    assert check_reward_nonzero_std(filter_args("primary"), samples).keep is True

    flipped = [
        Sample(prompt="p", reward={"visual": 2.0, "audio": 0.1}),
        Sample(prompt="p", reward={"visual": 2.0, "audio": 0.9}),
    ]
    prim_out = check_reward_nonzero_std(filter_args("primary"), flipped)
    assert prim_out.keep is False and prim_out.reason == "zero_std_visual:2.0"


def test_single_stream_nft_bitwise_parity():
    """Catches drift in single-stream corruption RNG seed, fp32 loss rounding, or metric key names."""
    args = _nft_args(streams=("visual",), kl_beta={"visual": 0.0})
    args.forward_extra_streams = []
    sigmas = torch.tensor([0.75, 0.0])
    traj = DiTTrajectory(latents=torch.tensor([[[1.0, 2.0]], [[0.5, -0.5]]]), timesteps=sigmas * 1000.0, sigmas=sigmas)
    sample = Sample(
        index=0,
        prompt="p",
        dit_trajectory=traj,
        denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs(), neg_cond_kwargs=None),
    )

    pairs = expand_samples_to_train_pairs(args, [sample], {"visual": [1.2]}, {"visual": [0.8]})["train_data"]
    ctx = DiffusionLossContext(
        models={"transformer": nn.Identity()},
        train_pipeline_config=_StubConfig(),
        sde_backends={},
        args=args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    prepared = prepare_nft_batch(ctx, pairs, microbatch_id=3, optim_step_idx=0).actor

    # Reference corruption using the historical 5-tuple seed (without stream name)
    ref_gen = torch.Generator().manual_seed(stable_hash("nft_corrupt", 42, 0, 3, 0))
    x0_ref = traj.latents[-1].float().unsqueeze(0)
    t_ref = torch.tensor([0.75])
    xt_ref = corrupt(x0_ref, t_ref, sample_noise(x0_ref, generator=ref_gen))
    assert torch.equal(prepared.latents["visual"], xt_ref)

    new_v = torch.tensor([[[0.3, -0.2]]])
    old_v = torch.tensor([[[0.1, 0.4]]])
    metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual",),
        stream_group=args.stream_group,
        stream_view_metric_keys=NFT_STREAM_VIEW_METRIC_KEYS,
    )
    loss = nft_loss_formula(
        ctx,
        pairs,
        prepared,
        new_pred={"visual": new_v},
        old_pred={"visual": old_v},
        ref_pred=None,
        metrics=metrics,
        optim_step_idx=0,
        train_output_inputs=[],
    )

    # Exact reference fp32 arithmetic (no * 1.0 weight multiplication)
    beta, clip = 0.5, 5.0
    r_ref = nft_r_from_advantages(torch.tensor([1.2]), adv_clip_max=clip)
    pos_pred = beta * new_v + (1.0 - beta) * old_v
    neg_pred = (1.0 + beta) * old_v - beta * new_v
    pos_mse = ((xt_ref - 0.75 * pos_pred - x0_ref) ** 2).mean(dim=(1, 2))
    neg_mse = ((xt_ref - 0.75 * neg_pred - x0_ref) ** 2).mean(dim=(1, 2))
    expected = ((r_ref * pos_mse / beta + (1.0 - r_ref) * neg_mse / beta) * clip).sum()
    assert torch.equal(loss, expected)

    reduced = metrics.reduce()
    assert "nft_r_mean" in reduced and "nft_r_mean_visual" not in reduced

    # Multi-pair bf16 + kl_beta > 0 must match (per_pair + kl_beta * kl).sum() bit-for-bit.
    kl_beta = 0.37
    kl_args = _nft_args(streams=("visual",), kl_beta={"visual": kl_beta})
    kl_args.forward_extra_streams = []
    kl_args.diffusion_nft_adaptive_weight = False
    kl_ctx = DiffusionLossContext(
        models={"transformer": nn.Identity()},
        train_pipeline_config=_StubConfig(),
        sde_backends={},
        args=kl_args,
        forward_dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    samples_b4 = [
        Sample(
            index=idx,
            prompt="p",
            dit_trajectory=DiTTrajectory(
                latents=torch.randn(2, 2, 3, generator=torch.Generator().manual_seed(20 + idx)),
                timesteps=sigmas * 1000.0,
                sigmas=sigmas,
            ),
            denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs(), neg_cond_kwargs=None),
        )
        for idx in range(4)
    ]
    pairs_b4 = expand_samples_to_train_pairs(
        kl_args, samples_b4, {"visual": [-1.3, 0.7, 2.1, -0.4]}, {"visual": [0.1, 0.5, 0.9, 0.3]}
    )["train_data"]
    prep_b4 = prepare_nft_batch(kl_ctx, pairs_b4, microbatch_id=1, optim_step_idx=0).actor
    gen_b4 = torch.Generator().manual_seed(99)
    new_bf16 = torch.randn(4, 2, 3, generator=gen_b4, dtype=torch.bfloat16)
    old_bf16 = torch.randn(4, 2, 3, generator=gen_b4, dtype=torch.bfloat16)
    ref_bf16 = torch.randn(4, 2, 3, generator=gen_b4, dtype=torch.bfloat16)
    got_bf16 = nft_loss_formula(
        kl_ctx,
        pairs_b4,
        prep_b4,
        new_pred={"visual": new_bf16},
        old_pred={"visual": old_bf16},
        ref_pred={"visual": ref_bf16},
        metrics=new_metric_buffer(
            None,
            torch.device("cpu"),
            ["transformer"],
            streams=("visual",),
            stream_group=kl_args.stream_group,
            stream_view_metric_keys=NFT_STREAM_VIEW_METRIC_KEYS,
        ),
        optim_step_idx=0,
        train_output_inputs=[],
    )
    x0_b4 = prep_b4.extras["x0"]["visual"].to(torch.bfloat16)
    xt_b4 = prep_b4.latents["visual"].to(torch.bfloat16)
    t_b4 = prep_b4.timesteps["visual"].view(4, 1, 1).to(torch.bfloat16)
    r_b4 = nft_r_from_advantages(prep_b4.advantage["visual"], adv_clip_max=clip).to(torch.bfloat16)
    pos_b4 = ((xt_b4 - t_b4 * (beta * new_bf16 + (1.0 - beta) * old_bf16) - x0_b4) ** 2).mean(dim=(1, 2))
    neg_b4 = ((xt_b4 - t_b4 * ((1.0 + beta) * old_bf16 - beta * new_bf16) - x0_b4) ** 2).mean(dim=(1, 2))
    per_pair_b4 = (r_b4 * pos_b4 / beta + (1.0 - r_b4) * neg_b4 / beta) * clip
    kl_b4 = ((new_bf16 - ref_bf16) ** 2).mean(dim=(1, 2))
    assert torch.equal(got_bf16, (per_pair_b4 + kl_beta * kl_b4).sum())


def test_multistream_nft_separate_vs_flatten_and_stream_view_metrics():
    """Catches wrong loss weighting, unsuffixed view metrics under separate, or dropped unsupervised-stream KL."""
    samples = _av_samples()
    new_pred = {"visual": torch.full((4, 2, 3), 0.4), "audio": torch.full((4, 4), -0.3)}
    old_pred = {"visual": torch.full((4, 2, 3), 0.1), "audio": torch.full((4, 4), 0.2)}

    # 1. separate mode with visual=1.0, audio=0.5 -> loss = 1.0 * L_visual + 0.5 * L_audio (no / 1.5)
    sep_args = _nft_args(streams=("visual", "audio"), mode="separate", raw_loss_weight="visual=1.0,audio=0.5")
    sep_pairs = expand_samples_to_train_pairs(
        sep_args,
        samples,
        {"visual": [-1.0, 1.0], "audio": [2.0, -2.0]},
        {"visual": [0.1, 0.9], "audio": [0.8, 0.2]},
    )["train_data"]
    sep_ctx = DiffusionLossContext(
        models={"transformer": nn.Identity()},
        train_pipeline_config=_StubConfig(),
        sde_backends={},
        args=sep_args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    sep_prepared = prepare_nft_batch(sep_ctx, sep_pairs, microbatch_id=0, optim_step_idx=0).actor
    sep_metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual", "audio"),
        stream_group=sep_args.stream_group,
        stream_view_metric_keys=NFT_STREAM_VIEW_METRIC_KEYS,
    )
    sep_loss = nft_loss_formula(
        sep_ctx,
        sep_pairs,
        sep_prepared,
        new_pred=new_pred,
        old_pred=old_pred,
        ref_pred=None,
        metrics=sep_metrics,
        optim_step_idx=0,
        train_output_inputs=[],
    )
    sep_reduced = sep_metrics.reduce()
    # Global totals exist unsuffixed; per-view NFT quantities exist ONLY with _visual / _audio suffixes
    assert "loss" in sep_reduced and "nft_num_timesteps" in sep_reduced
    assert "loss_visual" in sep_reduced and "loss_audio" in sep_reduced
    assert "nft_r_mean_visual" in sep_reduced and "nft_r_mean_audio" in sep_reduced
    assert "nft_r_mean" not in sep_reduced and "nft_pos_loss" not in sep_reduced
    assert sep_reduced["loss"] == pytest.approx(1.0 * sep_reduced["loss_visual"] + 0.5 * sep_reduced["loss_audio"])
    assert sep_loss.item() > 0.0

    # 2. flatten mode -> 1 'joint' view, unsuffixed metrics ONLY (no _joint keys!)
    flat_args = _nft_args(streams=("visual", "audio"), mode="flatten")
    flat_pairs = expand_samples_to_train_pairs(
        flat_args,
        samples,
        {"joint": [-1.0, 1.0]},
        {"joint": [0.1, 0.9]},
    )["train_data"]
    flat_ctx = DiffusionLossContext(
        models={"transformer": nn.Identity()},
        train_pipeline_config=_StubConfig(),
        sde_backends={},
        args=flat_args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    flat_prepared = prepare_nft_batch(flat_ctx, flat_pairs, microbatch_id=0, optim_step_idx=0).actor
    flat_metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual", "audio"),
        stream_group=flat_args.stream_group,
        stream_view_metric_keys=NFT_STREAM_VIEW_METRIC_KEYS,
    )
    flat_loss = nft_loss_formula(
        flat_ctx,
        flat_pairs,
        flat_prepared,
        new_pred=new_pred,
        old_pred=old_pred,
        ref_pred=None,
        metrics=flat_metrics,
        optim_step_idx=0,
        train_output_inputs=[],
    )
    flat_reduced = flat_metrics.reduce()
    assert "loss" in flat_reduced and "nft_r_mean" in flat_reduced and "nft_pos_loss" in flat_reduced
    assert not any(key.endswith("_joint") for key in flat_reduced)
    assert flat_loss.item() > 0.0

    # 3. KL self-regularization applies independently of external supervision (--fsdp-supervised-streams visual,
    #    --diffusion-kl-beta visual=0,audio=0.5 still regularizes audio without scaling by view.loss_weight).
    vis_only_args = _nft_args(streams=("visual",), kl_beta={"visual": 0.0, "audio": 0.5})
    vis_only_args.forward_extra_streams = ["audio"]
    vis_pairs = expand_samples_to_train_pairs(vis_only_args, samples, {"visual": [-1.0, 1.0]}, {"visual": [0.1, 0.9]})[
        "train_data"
    ]
    vis_ctx = DiffusionLossContext(
        models={"transformer": nn.Identity()},
        train_pipeline_config=_StubConfig(),
        sde_backends={},
        args=vis_only_args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    vis_prepared = prepare_nft_batch(vis_ctx, vis_pairs, microbatch_id=0, optim_step_idx=0).actor
    vis_metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual", "audio"),
        stream_group=vis_only_args.stream_group,
        stream_view_metric_keys=NFT_STREAM_VIEW_METRIC_KEYS,
    )
    ref_pred = {"visual": new_pred["visual"], "audio": new_pred["audio"] - 1.0}
    kl_loss = nft_loss_formula(
        vis_ctx,
        vis_pairs,
        vis_prepared,
        new_pred=new_pred,
        old_pred=old_pred,
        ref_pred=ref_pred,
        metrics=vis_metrics,
        optim_step_idx=0,
        train_output_inputs=[],
    )
    no_kl_args = _nft_args(streams=("visual",), kl_beta={"visual": 0.0, "audio": 0.0})
    no_kl_args.forward_extra_streams = ["audio"]
    no_kl_ctx = DiffusionLossContext(
        models={"transformer": nn.Identity()},
        train_pipeline_config=_StubConfig(),
        sde_backends={},
        args=no_kl_args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    no_kl_loss = nft_loss_formula(
        no_kl_ctx,
        vis_pairs,
        vis_prepared,
        new_pred=new_pred,
        old_pred=old_pred,
        ref_pred=ref_pred,
        metrics=new_metric_buffer(
            None,
            torch.device("cpu"),
            ["transformer"],
            streams=("visual", "audio"),
            stream_group=no_kl_args.stream_group,
            stream_view_metric_keys=NFT_STREAM_VIEW_METRIC_KEYS,
        ),
        optim_step_idx=0,
        train_output_inputs=[],
    )
    # 4 pairs, audio new - ref = 1 everywhere -> kl = 1 per pair -> adds 0.5 * 4 = 2.0
    torch.testing.assert_close(kl_loss - no_kl_loss, torch.tensor(0.5 * 4.0))
    vis_reduced = vis_metrics.reduce()
    assert vis_reduced["kl_loss"] == pytest.approx(1.0)
    assert vis_reduced["kl_loss_audio"] == pytest.approx(1.0)


def test_tiny_h3_and_ltx_av_joint_nft_forward_backward(monkeypatch):
    """Catches runtime forward/backward shape or gradient routing bugs on H3 t2va and LTX-AV under multi-stream NFT."""
    # --- Part A: Real H3Transformer t2va packed forward + backward ---
    torch.manual_seed(7)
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
    h3_ema = H3Transformer(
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
    sigmas = torch.tensor([0.6, 0.0])
    h3_sample = Sample(
        index=0,
        prompt="h3",
        dit_trajectory=DiTTrajectory(latents=torch.randn(2, 3, 96), timesteps=sigmas * 1000.0, sigmas=sigmas),
        extra_streams={
            "audio": RolloutStreamData(
                dit_trajectory=DiTTrajectory(latents=torch.randn(2, 2, 32), timesteps=sigmas * 1000.0, sigmas=sigmas)
            )
        },
        denoising_env=h3_env,
    )
    h3_cfg = H3TrainPipelineConfig()
    h3_args = _nft_args(streams=("visual", "audio"), mode="separate", raw_loss_weight="visual=1.0,audio=0.5")
    h3_pairs = expand_samples_to_train_pairs(
        h3_args, [h3_sample], {"visual": [1.5], "audio": [-1.0]}, {"visual": [0.9], "audio": [0.2]}
    )["train_data"]
    h3_ctx = DiffusionLossContext(
        models={"transformer": h3_model},
        train_pipeline_config=h3_cfg,
        sde_backends={},
        args=h3_args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    h3_prep = prepare_nft_batch(h3_ctx, h3_pairs, microbatch_id=0, optim_step_idx=0).actor
    new_out = h3_cfg.compute_noise_pred(
        model=h3_model,
        latents_input=h3_prep.latents,
        timesteps_input=h3_prep.timesteps_for_model,
        pos_cond=h3_prep.pos_cond,
        neg_cond=None,
        joint_cond=None,
        use_cfg=False,
        cfg_batching=False,
        guidance_scale=0.0,
        true_cfg_scale=None,
    )
    with torch.no_grad():
        old_out = h3_cfg.compute_noise_pred(
            model=h3_ema,
            latents_input=h3_prep.latents,
            timesteps_input=h3_prep.timesteps_for_model,
            pos_cond=h3_prep.pos_cond,
            neg_cond=None,
            joint_cond=None,
            use_cfg=False,
            cfg_batching=False,
            guidance_scale=0.0,
            true_cfg_scale=None,
        )
    h3_metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual", "audio"),
        stream_group=h3_args.stream_group,
        stream_view_metric_keys=NFT_STREAM_VIEW_METRIC_KEYS,
    )
    h3_loss = nft_loss_formula(
        h3_ctx,
        h3_pairs,
        h3_prep,
        new_pred=new_out,
        old_pred=old_out,
        ref_pred=None,
        metrics=h3_metrics,
        optim_step_idx=0,
        train_output_inputs=[],
    )
    h3_loss.backward()
    assert h3_model.proj_out.weight.grad is not None and h3_model.proj_out.weight.grad.abs().sum() > 0
    assert h3_model.audio_proj_out.weight.grad is not None and h3_model.audio_proj_out.weight.grad.abs().sum() > 0

    # --- Part B: LTX-AV forward + backward (including visual-only supervised with audio conditioning) ---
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
        def __init__(self, v_scale: float, a_scale: float):
            super().__init__()
            self.v_weight = nn.Parameter(torch.tensor(v_scale))
            self.a_weight = nn.Parameter(torch.tensor(a_scale))

        def forward(self, *, video, audio, perturbations):
            cross = audio.latent.mean(dim=(1, 2), keepdim=True) * 0.1
            return video.latent * self.v_weight + cross, audio.latent * self.a_weight

    ltx_cfg = LTXAVTrainPipelineConfig()
    ltx_cfg.configure(
        Namespace(diffusion_height=64, diffusion_width=96, diffusion_output_num_frames=9, diffusion_fps=24)
    )
    ltx_env = DenoisingEnv(
        pos_cond_kwargs=CondKwargs(
            encoder_hidden_states=[torch.randn(4, 8)],
            audio_encoder_hidden_states=[torch.randn(4, 8)],
        ),
        neg_cond_kwargs=None,
    )
    ltx_sample = Sample(
        index=0,
        prompt="ltx",
        dit_trajectory=DiTTrajectory(latents=torch.randn(2, 12, 16), timesteps=sigmas * 1000.0, sigmas=sigmas),
        extra_streams={
            "audio": RolloutStreamData(
                dit_trajectory=DiTTrajectory(latents=torch.randn(2, 5, 16), timesteps=sigmas * 1000.0, sigmas=sigmas)
            )
        },
        denoising_env=ltx_env,
    )
    ltx_actor, ltx_ema = _TinyLtxAv(0.8, 0.6), _TinyLtxAv(0.3, 0.2)
    ltx_args = _nft_args(streams=("visual",), kl_beta={"visual": 0.0, "audio": 0.0})
    ltx_args.forward_extra_streams = ["audio"]
    ltx_pairs = expand_samples_to_train_pairs(ltx_args, [ltx_sample], {"visual": [1.0]}, {"visual": [0.5]})[
        "train_data"
    ]
    # Unsupervised audio stream is still extracted and corrupted so the joint forward receives audio conditioning
    assert set(ltx_pairs[0]["x0"]) == {"visual", "audio"}
    ltx_ctx = DiffusionLossContext(
        models={"transformer": ltx_actor},
        train_pipeline_config=ltx_cfg,
        sde_backends={},
        args=ltx_args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    ltx_prep = prepare_nft_batch(ltx_ctx, ltx_pairs, microbatch_id=0, optim_step_idx=0).actor
    ltx_new = ltx_cfg.compute_noise_pred(
        model=ltx_actor,
        latents_input=ltx_prep.latents,
        timesteps_input=ltx_prep.timesteps_for_model,
        pos_cond=ltx_prep.pos_cond,
        neg_cond=None,
        joint_cond=None,
        use_cfg=False,
        cfg_batching=False,
        guidance_scale=0.0,
        true_cfg_scale=None,
    )
    with torch.no_grad():
        ltx_old = ltx_cfg.compute_noise_pred(
            model=ltx_ema,
            latents_input=ltx_prep.latents,
            timesteps_input=ltx_prep.timesteps_for_model,
            pos_cond=ltx_prep.pos_cond,
            neg_cond=None,
            joint_cond=None,
            use_cfg=False,
            cfg_batching=False,
            guidance_scale=0.0,
            true_cfg_scale=None,
        )
    ltx_metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual", "audio"),
        stream_group=ltx_args.stream_group,
        stream_view_metric_keys=NFT_STREAM_VIEW_METRIC_KEYS,
    )
    ltx_loss = nft_loss_formula(
        ltx_ctx,
        ltx_pairs,
        ltx_prep,
        new_pred=ltx_new,
        old_pred=ltx_old,
        ref_pred=None,
        metrics=ltx_metrics,
        optim_step_idx=0,
        train_output_inputs=[],
    )
    ltx_loss.backward()
    assert ltx_actor.v_weight.grad is not None and ltx_actor.v_weight.grad.abs() > 0
    assert ltx_actor.a_weight.grad is None
