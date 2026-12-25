"""End-to-end CPU tests for separate vs flatten multi-stream RL/SFT/DMD2/ART switching."""

from __future__ import annotations

import asyncio
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.fsdp_utils.loss_hub.art import art_loss_formula, attach_reward_guidance
from miles.backends.fsdp_utils.loss_hub.dmd2 import critic_loss_formula, dmd2_loss_formula
from miles.backends.fsdp_utils.loss_hub.flow_grpo import flow_grpo_loss_formula, prepare_flow_grpo_batch
from miles.backends.fsdp_utils.loss_hub.nft import nft_loss_formula, prepare_nft_batch
from miles.backends.fsdp_utils.loss_hub.sft import sft_loss_formula
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch
from miles.backends.fsdp_utils.metrics import new_metric_buffer
from miles.backends.fsdp_utils.sde_step_backend import FlowSdeStepBackend
from miles.ray.data_conversion_hub.flow_grpo import expand_samples_to_train_pairs as expand_flow_grpo
from miles.ray.data_conversion_hub.nft import expand_samples_to_train_pairs as expand_nft
from miles.rollout.filter_hub.dynamic_sampling_filters import check_reward_nonzero_std
from miles.streams.groups import (
    active_reward_names,
    parse_per_group_rm_type,
    requires_decoded_media,
    resolve_stream_groups,
)
from miles.streams.reward_router import normalize_rewards_by_group, route_rewards
from miles.streams.view import LogicalStreamView
from miles.plugins.registry import ALGORITHM_REGISTRY
from miles.streams.groups import StreamGroup
from miles.utils.types import DenoisingEnv, DiTTrajectory, RolloutStreamData, Sample
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=["fsdp"])


class _DummyConfig:
    primary_stream = "visual"
    cfg_batching = False
    num_train_timesteps = 1000

    @staticmethod
    def process_timestep_as_input(t: torch.Tensor) -> torch.Tensor:
        return t

    @staticmethod
    def process_sigma_as_timesteps_input(s: torch.Tensor) -> torch.Tensor:
        return s * 1000.0

    @staticmethod
    def prepare_cond_kwargs(cond, device):
        return cond or {}

    @staticmethod
    def collate_cond_for_sample_batch(cond_list, device, pad_to_len=None):
        return {}


def _make_metrics(loss_type: str, args, streams: tuple[str, ...], groups: tuple[StreamGroup, ...]):
    return new_metric_buffer(
        group=None,
        device=torch.device("cpu"),
        components=("transformer",),
        sigma_buckets=getattr(args, "log_loss_sigma_bucket", 0),
        num_rollout_steps=getattr(args, "diffusion_num_steps", 4),
        streams=streams,
        algo_plugin=ALGORITHM_REGISTRY.get(loss_type),
        args=args,
        stream_groups=groups,
    )


def test_resolve_stream_groups_extended_rm_type_and_validation():
    # Single stream needs no --stream-mode.
    args1 = Namespace(
        loss_type="policy_loss",
        primary_stream="visual",
        fsdp_supervised_streams=["visual"],
        stream_mode=None,
        rm_type="pickscore",
        reward_key=None,
        stream_loss_weight=None,
        custom_rm_path=None,
    )
    g1 = resolve_stream_groups(args1)
    assert len(g1) == 1
    assert g1[0].name == "visual"
    assert g1[0].streams == ("visual",)
    assert g1[0].reward_weights == (("pickscore", 1.0),)

    # Multi-stream separate with per-group weighted & unweighted RMs.
    args_sep = Namespace(
        loss_type="policy_loss",
        primary_stream="visual",
        fsdp_supervised_streams=["visual", "audio"],
        stream_mode="separate",
        rm_type="visual=0.7*pickscore+0.3*hps,audio=clap",
        reward_key="visual=weighted,audio=score",
        stream_loss_weight="visual=1.0,audio=0.5",
        custom_rm_path=None,
    )
    g_sep = resolve_stream_groups(args_sep)
    assert [g.name for g in g_sep] == ["visual", "audio"]
    assert g_sep[0].reward_weights == (("pickscore", 0.7), ("hps", 0.3))
    assert g_sep[0].loss_weight == 1.0
    assert g_sep[0].reward_key == "weighted"
    assert g_sep[1].reward_weights == (("clap", 1.0),)
    assert g_sep[1].loss_weight == 0.5
    assert g_sep[1].reward_key == "score"
    assert active_reward_names(g_sep) == {"pickscore", "hps", "clap"}

    # Multi-stream flatten with bare weighted --rm-type or joint=...
    args_flat = Namespace(
        loss_type="nft",
        primary_stream="visual",
        fsdp_supervised_streams=["visual", "audio"],
        stream_mode="flatten",
        rm_type="0.6*pickscore+0.4*clap",
        reward_key=None,
        stream_loss_weight=None,
        custom_rm_path=None,
    )
    g_flat = resolve_stream_groups(args_flat)
    assert len(g_flat) == 1
    assert g_flat[0].name == "joint"
    assert g_flat[0].streams == ("visual", "audio")
    assert g_flat[0].reward_weights == (("pickscore", 0.6), ("clap", 0.4))

    # Multi-stream without --stream-mode fails closed.
    args_missing_mode = Namespace(**{**vars(args_flat), "stream_mode": None})
    with pytest.raises(ValueError, match="requires explicit --stream-mode"):
        resolve_stream_groups(args_missing_mode)

    # Unknown RM fails closed.
    args_bad_rm = Namespace(**{**vars(args_flat), "rm_type": "not_a_rm"})
    with pytest.raises(ValueError, match="Unknown reward 'not_a_rm'"):
        resolve_stream_groups(args_bad_rm)

    # Missing group in per-group --rm-type fails closed.
    args_missing_group = Namespace(**{**vars(args_sep), "rm_type": "visual=pickscore"})
    with pytest.raises(ValueError, match="missing reward assignment.*audio"):
        resolve_stream_groups(args_missing_group)

    # requires_decoded_media respects REWARD_REGISTRY.required_media.
    args_none = Namespace(**{**vars(args1), "rm_type": "none"})
    assert requires_decoded_media(args_none, resolve_stream_groups(args_none)) is False
    assert requires_decoded_media(args_flat, g_flat) is True
    assert parse_per_group_rm_type("joint=0.5*pickscore+0.5*clap") == {
        "joint": (("pickscore", 0.5), ("clap", 0.5))
    }


def test_logical_stream_view_singleton_zero_copy_and_flatten_concat():
    x_v = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    x_a = torch.randn(2, 5, dtype=torch.float32)

    single_view = LogicalStreamView(StreamGroup("visual", ("visual",)))
    assert single_view.cat_tensor({"visual": x_v}) is x_v

    flat_view = LogicalStreamView(StreamGroup("joint", ("visual", "audio")))
    cat = flat_view.cat_tensor({"visual": x_v, "audio": x_a})
    assert cat.shape == (2, 12 + 5)
    assert cat.dtype == torch.float32

    t_v = torch.tensor([0.2, 0.4])
    t_a = torch.tensor([0.6, 0.8])
    bcast = flat_view.cat_broadcast({"visual": t_v, "audio": t_a}, {"visual": x_v, "audio": x_a})
    assert bcast.shape == (2, 17)
    assert torch.allclose(bcast[:, :12], t_v[:, None].expand(2, 12))
    assert torch.allclose(bcast[:, 12:], t_a[:, None].expand(2, 5))

    combined = flat_view.combine_mean_scalar({"visual": t_v, "audio": t_a}, {"visual": x_v, "audio": x_a})
    expected = (t_v * 12.0 + t_a * 5.0) / 17.0
    assert torch.allclose(combined, expected)


def test_route_rewards_union_deduplicates_rm_calls_and_writes_sample_reward():
    calls: list[str] = []

    async def fake_rm(rm_args, samples):
        calls.append(rm_args.rm_type)
        if rm_args.rm_type == "pickscore":
            return [2.0, 4.0]
        if rm_args.rm_type == "clap":
            return [10.0, 20.0]
        raise AssertionError(f"Unexpected rm {rm_args.rm_type}")

    samples = [Sample(index=0, group_index=0), Sample(index=1, group_index=0)]

    # Separate mode where BOTH groups share pickscore: pickscore must run only ONCE!
    groups_sep = (
        StreamGroup("visual", ("visual",), reward_weights=(("pickscore", 1.0),)),
        StreamGroup("audio", ("audio",), reward_weights=(("pickscore", 0.5), ("clap", 0.5))),
    )
    args_sep = Namespace(
        loss_type="policy_loss",
        custom_rm_path=None,
        reward_key=None,
        n_samples_per_prompt=2,
        grpo_std_normalization=True,
        globalize_reward_mean=False,
        globalize_reward_std=False,
        stream_groups=groups_sep,
    )
    out_sep = asyncio.run(route_rewards(args_sep, samples, groups_sep, batched_rm_fn=fake_rm))
    assert calls == ["pickscore", "clap"]
    assert out_sep == [{"visual": 2.0, "audio": 6.0}, {"visual": 4.0, "audio": 12.0}]
    for s, r in zip(samples, out_sep, strict=True):
        s.reward = r
    raw_by_g, norm_by_g = normalize_rewards_by_group(args_sep, samples, groups_sep)
    assert raw_by_g == {"visual": [2.0, 4.0], "audio": [6.0, 12.0]}
    assert norm_by_g["visual"][0] < 0 < norm_by_g["visual"][1]

    # Flatten mode returns single weighted float per sample.
    calls.clear()
    groups_flat = (StreamGroup("joint", ("visual", "audio"), reward_weights=(("pickscore", 0.25), ("clap", 0.75))),)
    out_flat = asyncio.run(route_rewards(args_sep, samples, groups_flat, batched_rm_fn=fake_rm))
    assert calls == ["pickscore", "clap"]
    assert out_flat == [pytest.approx(8.0), pytest.approx(16.0)]

    # Unrewarded algorithm (dmd2) skips RM calls completely.
    calls.clear()
    args_dmd2 = Namespace(loss_type="dmd2", custom_rm_path=None)
    assert asyncio.run(route_rewards(args_dmd2, samples, groups_sep, batched_rm_fn=fake_rm)) == [0.0, 0.0]
    assert calls == []


def test_dynamic_sampling_filter_multi_group_policies():
    groups = (StreamGroup("visual", ("visual",)), StreamGroup("audio", ("audio",)))
    # visual has zero std, audio has nonzero std.
    samples = [
        Sample(index=0, reward={"visual": 1.0, "audio": 0.0}),
        Sample(index=1, reward={"visual": 1.0, "audio": 2.0}),
    ]
    for policy, expected in [("any", True), ("all", False), ("primary", False)]:
        args = Namespace(
            stream_groups=groups,
            primary_stream="visual",
            reward_key=None,
            stream_filter_policy=policy,
        )
        out = check_reward_nonzero_std(args, samples)
        assert out.keep is expected


def test_flow_grpo_separate_vs_flatten_multistream():
    torch.manual_seed(0)
    B = 2
    lat_v = torch.randn(B, 2, 3)
    lat_a = torch.randn(B, 4)
    next_v = lat_v + 0.1 * torch.randn_like(lat_v)
    next_a = lat_a + 0.1 * torch.randn_like(lat_a)
    backend = FlowSdeStepBackend()

    # Build rollout samples for conversion -> prepare -> loss formula.
    samples = []
    for i in range(B):
        sigmas = torch.tensor([0.8, 0.4, 0.0])
        timesteps = torch.tensor([800.0, 400.0, 0.0])
        traj_v = DiTTrajectory(
            latents=torch.stack([lat_v[i], next_v[i], next_v[i]]),
            sigmas=sigmas,
            timesteps=timesteps,
            latent_step_indices=torch.tensor([0, 1, 2]),
        )
        traj_a = DiTTrajectory(
            latents=torch.stack([lat_a[i], next_a[i], next_a[i]]),
            sigmas=sigmas,
            timesteps=timesteps,
            latent_step_indices=torch.tensor([0, 1, 2]),
        )
        samples.append(
            Sample(
                index=i,
                prompt=f"p{i}",
                denoising_env=DenoisingEnv(pos_cond_kwargs={}, neg_cond_kwargs={}),
                dit_trajectory=traj_v,
                rollout_log_probs=torch.tensor([-0.5, -0.5]),
                extra_streams={
                    "audio": RolloutStreamData(
                        dit_trajectory=traj_a,
                        rollout_log_probs=torch.tensor([-0.3, -0.3]),
                    )
                },
                train_metadata={"sde_step_indices": [0]},
            )
        )

    for mode in ("separate", "flatten"):
        groups = (
            (StreamGroup("visual", ("visual",), loss_weight=1.0), StreamGroup("audio", ("audio",), loss_weight=0.5))
            if mode == "separate"
            else (StreamGroup("joint", ("visual", "audio"), loss_weight=1.0),)
        )
        args = Namespace(
            loss_type="policy_loss",
            primary_stream="visual",
            forward_extra_streams=["audio"],
            fsdp_supervised_streams=["visual", "audio"],
            stream_mode=mode,
            stream_groups=groups,
            diffusion_adv_clip_max=5.0,
            diffusion_clip_range=0.2,
            diffusion_guidance_scale=1.0,
            diffusion_true_cfg_scale=None,
            diffusion_kl_beta={"visual": 0.01, "audio": 0.02},
            diffusion_log_prob_weight=None,
            diffusion_noise_level={"visual": 0.7, "audio": 0.5},
            diffusion_score_centering=False,
            diffusion_resolution_bucket_list=(),
            diffusion_num_frames_bucket_list=(),
            sde_step_backend_path={"visual": "sde", "audio": "sde"},
            log_loss_sigma_bucket=0,
            diffusion_num_steps=2,
        )
        rewards = {"visual": [1.0, -1.0], "audio": [-0.5, 0.5]} if mode == "separate" else [1.0, -1.0]
        raw_r = {"visual": [2.0, 0.0], "audio": [0.0, 1.0]} if mode == "separate" else [2.0, 0.0]
        pairs = expand_flow_grpo(args, samples, rewards, raw_r)["train_data"]

        ctx = DiffusionLossContext(
            models={"transformer": torch.nn.Linear(1, 1)},
            train_pipeline_config=_DummyConfig(),
            sde_backends={"visual": backend, "audio": backend},
            args=args,
            forward_dtype=torch.float32,
            device=torch.device("cpu"),
        )
        prepared = prepare_flow_grpo_batch(ctx, pairs, microbatch_id=0, optim_step_idx=0).actor
        new_pred = {
            "visual": torch.randn_like(lat_v, requires_grad=True),
            "audio": torch.randn_like(lat_a, requires_grad=True),
        }
        ref_pred = {
            "visual": torch.randn_like(lat_v),
            "audio": torch.randn_like(lat_a),
        }
        metrics = _make_metrics("policy_loss", args, ("visual", "audio"), groups)
        loss = flow_grpo_loss_formula(
            ctx,
            pairs,
            prepared,
            new_pred=new_pred,
            old_pred=None,
            ref_pred=ref_pred,
            metrics=metrics,
            optim_step_idx=0,
            train_output_inputs=[],
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert new_pred["visual"].grad is not None and new_pred["audio"].grad is not None
        if mode == "separate":
            assert isinstance(prepared.advantage, dict) and set(prepared.advantage) == {"visual", "audio"}
        else:
            assert isinstance(prepared.advantage, torch.Tensor)


def test_nft_separate_vs_flatten_and_single_stream_parity():
    torch.manual_seed(1)
    B = 2
    samples = []
    for i in range(B):
        sigmas = torch.tensor([0.9, 0.5, 0.0])
        samples.append(
            Sample(
                index=i,
                prompt=f"p{i}",
                denoising_env=DenoisingEnv(pos_cond_kwargs={}),
                dit_trajectory=DiTTrajectory(latents=torch.randn(3, 2, 3), sigmas=sigmas, latent_step_indices=torch.tensor([0, 1, 2])),
                extra_streams={
                    "audio": RolloutStreamData(
                        dit_trajectory=DiTTrajectory(latents=torch.randn(3, 4), sigmas=sigmas, latent_step_indices=torch.tensor([0, 1, 2]))
                    )
                },
            )
        )

    for mode in ("separate", "flatten"):
        groups = (
            (StreamGroup("visual", ("visual",), loss_weight=1.0), StreamGroup("audio", ("audio",), loss_weight=0.5))
            if mode == "separate"
            else (StreamGroup("joint", ("visual", "audio"), loss_weight=1.0),)
        )
        args = Namespace(
            loss_type="nft",
            seed=42,
            primary_stream="visual",
            forward_extra_streams=["audio"],
            fsdp_supervised_streams=["visual", "audio"],
            stream_mode=mode,
            stream_groups=groups,
            diffusion_nft_beta=1.0,
            diffusion_adv_clip_max=5.0,
            diffusion_nft_adaptive_weight=True,
            diffusion_nft_timestep_strategy_path="miles.ray.data_conversion_hub.nft.drop_final_steps",
            diffusion_nft_num_dropped_timesteps=1,
            diffusion_kl_beta={"visual": 0.01, "audio": 0.02},
            log_loss_sigma_bucket=0,
            diffusion_num_steps=2,
        )
        rewards = {"visual": [1.0, -1.0], "audio": [-0.5, 0.5]} if mode == "separate" else [1.0, -1.0]
        pairs = expand_nft(args, samples, rewards, rewards)["train_data"]
        ctx = DiffusionLossContext(
            models={"transformer": torch.nn.Linear(1, 1)},
            train_pipeline_config=_DummyConfig(),
            sde_backends={},
            args=args,
            forward_dtype=torch.float32,
            device=torch.device("cpu"),
        )
        prepared = prepare_nft_batch(ctx, pairs, microbatch_id=0, optim_step_idx=0).actor
        new_pred = {s: torch.randn_like(x, requires_grad=True) for s, x in prepared.latents.items()}
        old_pred = {s: torch.randn_like(x) for s, x in prepared.latents.items()}
        ref_pred = {s: torch.randn_like(x) for s, x in prepared.latents.items()}
        metrics = _make_metrics("nft", args, ("visual", "audio"), groups)
        loss = nft_loss_formula(
            ctx,
            pairs,
            prepared,
            new_pred=new_pred,
            old_pred=old_pred,
            ref_pred=ref_pred,
            metrics=metrics,
            optim_step_idx=0,
            train_output_inputs=[],
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert new_pred["visual"].grad is not None and new_pred["audio"].grad is not None


def test_sft_and_dmd2_separate_vs_flatten_produce_distinct_expected_losses():
    torch.manual_seed(2)
    B = 2
    pred_v = torch.randn(B, 2, 4, requires_grad=True)
    pred_a = torch.randn(B, 2, requires_grad=True)
    tgt_v = torch.randn(B, 2, 4)
    tgt_a = torch.randn(B, 2)

    losses = {}
    for mode in ("separate", "flatten"):
        groups = (
            (StreamGroup("visual", ("visual",)), StreamGroup("audio", ("audio",)))
            if mode == "separate"
            else (StreamGroup("joint", ("visual", "audio")),)
        )
        args = Namespace(
            loss_type="sft_loss",
            primary_stream="visual",
            forward_extra_streams=["audio"],
            fsdp_supervised_streams=["visual", "audio"],
            stream_groups=groups,
            log_loss_sigma_bucket=0,
            diffusion_num_steps=2,
        )
        ctx = DiffusionLossContext(
            models={"transformer": torch.nn.Linear(1, 1)},
            train_pipeline_config=_DummyConfig(),
            sde_backends={},
            args=args,
            forward_dtype=torch.float32,
            device=torch.device("cpu"),
        )
        prepared = PreparedBatch(
            latents={"visual": tgt_v, "audio": tgt_a},
            timesteps={"visual": torch.full((B,), 500.0), "audio": torch.full((B,), 500.0)},
            timesteps_for_model={"visual": torch.full((B,), 500.0), "audio": torch.full((B,), 500.0)},
            model=ctx.models["transformer"],
            component_name="transformer",
            guidance_scale=0.0,
            use_cfg=False,
            cfg_batching=False,
            true_cfg_scale=None,
            pos_cond={},
            neg_cond=None,
            joint_cond=None,
            advantage=torch.ones(B),
            extras={
                "target": {"visual": tgt_v, "audio": tgt_a},
                "sigmas": {"visual": torch.full((B,), 0.5), "audio": torch.full((B,), 0.5)},
            },
        )
        metrics = _make_metrics("sft_loss", args, ("visual", "audio"), groups)
        loss = sft_loss_formula(
            ctx,
            [{"sample_index": 0}, {"sample_index": 1}],
            prepared,
            new_pred={"visual": pred_v, "audio": pred_a},
            old_pred=None,
            ref_pred=None,
            metrics=metrics,
            optim_step_idx=0,
            train_output_inputs=[],
        )
        losses[mode] = float(loss.detach())

    mse_v = (pred_v.detach() - tgt_v).square().reshape(B, -1).mean(dim=1).sum()
    mse_a = (pred_a.detach() - tgt_a).square().reshape(B, -1).mean(dim=1).sum()
    mse_flat = (
        torch.cat([(pred_v.detach() - tgt_v).reshape(B, -1), (pred_a.detach() - tgt_a).reshape(B, -1)], dim=1)
        .square()
        .mean(dim=1)
        .sum()
    )
    assert losses["separate"] == pytest.approx(float(mse_v + mse_a), rel=1e-5)
    assert losses["flatten"] == pytest.approx(float(mse_flat), rel=1e-5)
    assert losses["separate"] != pytest.approx(losses["flatten"])

    # DMD2 actor + critic in both separate and flatten modes (including PDMD).
    for mode in ("separate", "flatten"):
        groups = (
            (StreamGroup("visual", ("visual",)), StreamGroup("audio", ("audio",)))
            if mode == "separate"
            else (StreamGroup("joint", ("visual", "audio")),)
        )
        args = Namespace(
            loss_type="dmd2",
            primary_stream="visual",
            forward_extra_streams=["audio"],
            fsdp_supervised_streams=["visual", "audio"],
            stream_groups=groups,
            dmd2_pdmd=True,
            dmd2_critic_loss_space="x0",
            dmd2_critic_scoring="reuse-critic-step",
            num_steps_per_rollout=1,
            log_loss_sigma_bucket=0,
            diffusion_num_steps=2,
            diffusion_resolution_bucket_list=(),
            diffusion_num_frames_bucket_list=(),
        )
        critic_scores = {
            i: {
                "x0_real": {"visual": torch.randn(2, 4), "audio": torch.randn(2)},
                "x0_fake": {"visual": torch.randn(2, 4), "audio": torch.randn(2)},
            }
            for i in range(B)
        }
        ctx = DiffusionLossContext(
            models={"transformer": torch.nn.Linear(1, 1)},
            train_pipeline_config=_DummyConfig(),
            sde_backends={},
            args=args,
            forward_dtype=torch.float32,
            device=torch.device("cpu"),
            external_data={"critic": critic_scores},
        )
        batch = [
            {"sample_index": i, "x0": {"visual": torch.randn(2, 4), "audio": torch.randn(2)}, "step_index": 0}
            for i in range(B)
        ]
        prepared = PreparedBatch(
            latents={"visual": torch.randn(B, 2, 4), "audio": torch.randn(B, 2)},
            timesteps={"visual": torch.full((B,), 500.0), "audio": torch.full((B,), 500.0)},
            timesteps_for_model={"visual": torch.full((B,), 500.0), "audio": torch.full((B,), 500.0)},
            model=ctx.models["transformer"],
            component_name="transformer",
            guidance_scale=1.0,
            use_cfg=False,
            cfg_batching=False,
            true_cfg_scale=None,
            pos_cond={},
            neg_cond=None,
            joint_cond=None,
            advantage=torch.ones(B),
            extras={
                "sigmas": {"visual": torch.full((B,), 0.5), "audio": torch.full((B,), 0.5)},
                "target": {"visual": tgt_v, "audio": tgt_a},
            },
        )
        pv = torch.randn(B, 2, 4, requires_grad=True)
        pa = torch.randn(B, 2, requires_grad=True)
        metrics = _make_metrics("dmd2", args, ("visual", "audio"), groups)
        loss = dmd2_loss_formula(
            ctx,
            batch,
            prepared,
            new_pred={"visual": pv, "audio": pa},
            old_pred=None,
            ref_pred=None,
            metrics=metrics,
            optim_step_idx=0,
            train_output_inputs=[],
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert pv.grad is not None and pa.grad is not None

        # Critic delegates to sft_loss_formula with the same groups.
        pv_c = torch.randn(B, 2, 4, requires_grad=True)
        pa_c = torch.randn(B, 2, requires_grad=True)
        c_loss = critic_loss_formula(
            ctx,
            batch,
            prepared,
            new_pred={"visual": pv_c, "audio": pa_c},
            old_pred=None,
            ref_pred=None,
            teacher_pred={"visual": torch.randn(B, 2, 4), "audio": torch.randn(B, 2)},
            teacher_batch=prepared,
            metrics=metrics,
            optim_step_idx=0,
            train_output_inputs=[],
        )
        assert torch.isfinite(c_loss)


def test_art_separate_vs_flatten_multistream():
    torch.manual_seed(3)
    for mode in ("separate", "flatten"):
        groups = (
            (StreamGroup("visual", ("visual",), loss_weight=1.0), StreamGroup("audio", ("audio",), loss_weight=0.5))
            if mode == "separate"
            else (StreamGroup("joint", ("visual", "audio"), loss_weight=1.0),)
        )
        args = Namespace(
            loss_type="art",
            primary_stream="visual",
            forward_extra_streams=["audio"],
            fsdp_supervised_streams=["visual", "audio"],
            stream_groups=groups,
            n_samples_per_prompt=2,
            num_steps_per_rollout=1,
            diffusion_art_mask_threshold=0.5,
            diffusion_guidance_scale=1.0,
            diffusion_true_cfg_scale=None,
            diffusion_adv_clip_max=5.0,
            log_loss_sigma_bucket=0,
            diffusion_num_steps=1,
        )
        pairs = []
        for idx, (rv, ra) in enumerate([(1.0, 0.2), (3.0, 0.8)]):
            pairs.append(
                {
                    "sample_index": idx,
                    "prompt": "shared prompt",
                    "raw_reward": {"visual": rv, "audio": ra} if mode == "separate" else (rv + ra),
                    "advantage": {"visual": rv, "audio": ra} if mode == "separate" else (rv + ra),
                    "latent": {"visual": torch.randn(2, 3), "audio": torch.randn(4)},
                    "next_latent": {"visual": torch.randn(2, 3), "audio": torch.randn(4)},
                    "timestep": {"visual": torch.tensor(500.0), "audio": torch.tensor(500.0)},
                    "sigma": {"visual": torch.tensor(0.5), "audio": torch.tensor(0.5)},
                    "next_sigma": {"visual": torch.tensor(0.0), "audio": torch.tensor(0.0)},
                    "sigma_max": {"visual": torch.tensor(1.0), "audio": torch.tensor(1.0)},
                    "log_prob_old": {"visual": torch.tensor(0.0), "audio": torch.tensor(0.0)},
                    "denoising_env": DenoisingEnv(pos_cond_kwargs={}),
                }
            )
        ctx = DiffusionLossContext(
            models={"transformer": torch.nn.Linear(1, 1)},
            train_pipeline_config=_DummyConfig(),
            sde_backends={},
            args=args,
            forward_dtype=torch.float32,
            device=torch.device("cpu"),
        )
        dealt = attach_reward_guidance(ctx, pairs)
        prepared = prepare_flow_grpo_batch(ctx, dealt, microbatch_id=0, optim_step_idx=0).actor
        new_pred = {
            "visual": torch.randn(2, 2, 3, requires_grad=True),
            "audio": torch.randn(2, 4, requires_grad=True),
        }
        metrics = _make_metrics("art", args, ("visual", "audio"), groups)
        loss = art_loss_formula(
            ctx,
            dealt,
            prepared,
            new_pred=new_pred,
            old_pred=None,
            ref_pred=None,
            metrics=metrics,
            optim_step_idx=0,
            train_output_inputs=[],
            old_log_prob_from_new=True,
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert new_pred["visual"].grad is not None and new_pred["audio"].grad is not None


def test_eval_reward_routing_handles_weighted_and_per_group_rm_type():
    calls: list[str] = []

    async def fake_rm(rm_args, samples):
        calls.append(rm_args.rm_type)
        base = 2.0 if rm_args.rm_type == "pickscore" else 1.0
        return [base + 0.1 * i for i in range(len(samples))]

    samples = [Sample(prompt="a"), Sample(prompt="b")]

    weighted_args = Namespace(loss_type="dmd2", rm_type="0.6*pickscore+0.4*clap", eval_reward_key=None, reward_key=None)
    weighted = asyncio.run(route_rewards(weighted_args, samples, evaluation=True, batched_rm_fn=fake_rm))
    assert weighted == pytest.approx([0.6 * 2.0 + 0.4 * 1.0, 0.6 * 2.1 + 0.4 * 1.1])
    assert calls == ["pickscore", "clap"]

    calls.clear()
    sep_args = Namespace(
        loss_type="policy_loss", rm_type="visual=pickscore,audio=clap", eval_reward_key=None, reward_key="visual=a,audio=b"
    )
    separated = asyncio.run(route_rewards(sep_args, samples, evaluation=True, batched_rm_fn=fake_rm))
    assert separated == [{"visual": 2.0, "audio": 1.0}, {"visual": 2.1, "audio": 1.1}]


def test_requires_decoded_media_ignores_eval_datasets_on_training_rollouts():
    from miles.streams.groups import requires_decoded_media

    args = Namespace(
        loss_type="dmd2",
        rm_type="none",
        custom_rm_path=None,
        stream_groups=(StreamGroup("visual", ("visual",), reward_weights=()),),
        eval_datasets=[Namespace(rm_type="pickscore")],
    )
    assert requires_decoded_media(args) is False


def test_dynamic_filter_supports_single_group_per_group_reward_key():
    from miles.rollout.filter_hub.dynamic_sampling_filters import check_reward_nonzero_std

    args = Namespace(
        reward_key="joint=weighted",
        stream_groups=(StreamGroup("joint", ("visual", "audio"), reward_key="weighted"),),
    )
    samples = [Sample(prompt="p", reward={"weighted": 0.2}), Sample(prompt="p", reward={"weighted": 0.8})]
    assert check_reward_nonzero_std(args, samples).keep is True


def test_diffusion_log_prob_weight_rejected_under_separate_mode():
    from miles.utils.arguments import resolve_log_prob_weights

    args = Namespace(
        loss_type="policy_loss",
        custom_loss_function_path=None,
        stream_mode="separate",
        diffusion_sde_type={"visual": "sde", "audio": "sde"},
        diffusion_log_prob_weight={"visual": 0.8, "audio": 0.2},
    )
    with pytest.raises(ValueError, match="--stream-loss-weight"):
        resolve_log_prob_weights(args)


def test_score_centering_multistream_rejects_mismatched_rollout_prev_mean_shape():
    from miles.backends.fsdp_utils.loss_hub.score_centering import score_centering_term_multistream
    from miles.backends.fsdp_utils.sde_step_backend import SdeStepOutput

    view = LogicalStreamView(StreamGroup("joint", ("visual", "audio")))
    step_outs = {
        "visual": SdeStepOutput(
            prev_sample=torch.zeros(1, 2, 3),
            log_prob=torch.zeros(1),
            prev_mean=torch.zeros(1, 2, 3),
            std_dev_t=torch.ones(1, 1, 1),
            noise_std=torch.ones(1, 1, 1),
        ),
        "audio": SdeStepOutput(
            prev_sample=torch.zeros(1, 4),
            log_prob=torch.zeros(1),
            prev_mean=torch.zeros(1, 4),
            std_dev_t=torch.ones(1, 1),
            noise_std=torch.ones(1, 1),
        ),
    }
    batch = [
        {
            "rollout_debug_tensors": {
                "visual": {"rollout_step_noise_std_dev": torch.tensor(1.0)},
                "audio": {"rollout_step_noise_std_dev": torch.tensor(1.0)},
            }
        }
    ]
    with pytest.raises(ValueError, match="does not match trainer prev-sample mean shape"):
        score_centering_term_multistream(
            batch,
            view=view,
            step_outs=step_outs,
            rollout_prev_means={"visual": torch.zeros(1, 3, 2), "audio": torch.zeros(1, 4)},
            next_latents={"visual": torch.zeros(1, 2, 3), "audio": torch.zeros(1, 4)},
            log_ratio=torch.zeros(1),
            advantage=torch.ones(1),
            clip_range=0.2,
            loss_dtype=torch.float32,
            metrics=_make_metrics("policy_loss", Namespace(loss_type="policy_loss"), ("visual", "audio"), (view.group,)),
        )
