"""Plugin conformance matrix: 5 built-in algos x 1/2/3 streams x separate/flatten + 0-miles-edit 3-stream plugin."""

from __future__ import annotations

import asyncio
from argparse import Namespace

import pytest
import torch

from miles.backends.fsdp_utils.loss_hub import LossHooks, get_loss_hooks
from miles.backends.fsdp_utils.loss_hub.art import art_loss_formula, attach_reward_guidance
from miles.backends.fsdp_utils.loss_hub.dmd2 import dmd2_loss_formula
from miles.backends.fsdp_utils.loss_hub.flow_grpo import flow_grpo_loss_formula, prepare_flow_grpo_batch
from miles.backends.fsdp_utils.loss_hub.nft import nft_loss_formula, prepare_nft_batch
from miles.backends.fsdp_utils.loss_hub.sft import sft_loss_formula
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch, PreparedBatches
from miles.backends.fsdp_utils.metrics import new_metric_buffer
from miles.backends.fsdp_utils.sde_step_backend import FlowSdeStepBackend
from miles.plugins import AlgorithmPlugin, ModelFamilyPlugin, RewardPlugin
from miles.plugins.registry import ALGORITHM_REGISTRY, MODEL_REGISTRY, REWARD_REGISTRY
from miles.streams.groups import StreamGroup, resolve_stream_groups
from miles.streams.reward_router import route_rewards
from miles.streams.view import iter_stream_views
from miles.utils.metric_buffer import MetricReduce
from miles.utils.trainer_config import TrainerConfig, compute_trainer_configs
from miles.utils.types import DenoisingEnv, Sample
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=["fsdp"])


class _MinimalConfig:
    primary_stream = "s0"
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


@pytest.mark.parametrize("loss_type", ["policy_loss", "nft", "sft_loss", "dmd2", "art"])
@pytest.mark.parametrize("num_streams", [1, 2, 3])
@pytest.mark.parametrize("mode", ["separate", "flatten"])
def test_all_builtin_algorithms_conform_across_stream_counts_and_modes(loss_type, num_streams, mode):
    if num_streams == 1 and mode == "flatten":
        pytest.skip("1-stream flatten is identical to 1-stream singleton")

    torch.manual_seed(10 + num_streams)
    streams = tuple(f"s{i}" for i in range(num_streams))
    shapes = {s: (2, 2 + i) for i, s in enumerate(streams)}
    groups = (
        tuple(StreamGroup(s, (s,), loss_weight=1.0) for s in streams)
        if mode == "separate"
        else (StreamGroup("joint" if num_streams > 1 else streams[0], streams, loss_weight=1.0),)
    )
    B = 2
    args = Namespace(
        loss_type=loss_type,
        seed=7,
        primary_stream=streams[0],
        forward_extra_streams=list(streams[1:]),
        fsdp_supervised_streams=list(streams),
        stream_mode=mode if num_streams > 1 else None,
        stream_groups=groups,
        n_samples_per_prompt=B,
        num_steps_per_rollout=1,
        diffusion_adv_clip_max=5.0,
        diffusion_clip_range=0.2,
        diffusion_guidance_scale=1.0,
        diffusion_true_cfg_scale=None,
        diffusion_kl_beta={s: 0.0 for s in streams},
        diffusion_log_prob_weight=None,
        diffusion_noise_level={s: 0.7 for s in streams},
        diffusion_score_centering=False,
        diffusion_nft_beta=1.0,
        diffusion_nft_adaptive_weight=True,
        diffusion_art_mask_threshold=0.5,
        diffusion_resolution_bucket_list=(),
        diffusion_num_frames_bucket_list=(),
        sde_step_backend_path={s: "sde" for s in streams},
        dmd2_pdmd=False,
        log_loss_sigma_bucket=0,
        diffusion_num_steps=2,
    )
    backend = FlowSdeStepBackend()
    ctx = DiffusionLossContext(
        models={"transformer": torch.nn.Linear(1, 1)},
        train_pipeline_config=_MinimalConfig(),
        sde_backends={s: backend for s in streams},
        args=args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
        external_data={
            "critic": {
                i: {
                    "x0_real": {s: torch.randn(*shapes[s]) for s in streams},
                    "x0_fake": {s: torch.randn(*shapes[s]) for s in streams},
                }
                for i in range(B)
            }
        },
    )
    metrics = new_metric_buffer(
        group=None,
        device=torch.device("cpu"),
        components=("transformer",),
        streams=streams,
        num_rollout_steps=2,
        algo_plugin=ALGORITHM_REGISTRY.get(loss_type),
        args=args,
        stream_groups=groups,
    )
    adv_vals = (
        [{g.name: float(i + 1) for g in groups} for i in range(B)] if len(groups) > 1 else [1.0, -1.0]
    )
    raw_vals = (
        [{g.name: float(i + 1) for g in groups} for i in range(B)] if len(groups) > 1 else [1.0, 3.0]
    )

    if loss_type == "policy_loss":
        pairs = [
            {
                "sample_index": i,
                "prompt": "p",
                "advantage": adv_vals[i],
                "raw_reward": raw_vals[i],
                "latent": {s: torch.randn(*shapes[s]) for s in streams},
                "next_latent": {s: torch.randn(*shapes[s]) for s in streams},
                "timestep": {s: torch.tensor(500.0) for s in streams},
                "sigma": {s: torch.tensor(0.5) for s in streams},
                "next_sigma": {s: torch.tensor(0.25) for s in streams},
                "sigma_max": {s: torch.tensor(1.0) for s in streams},
                "log_prob_old": {s: torch.tensor(-0.4) for s in streams},
                "denoising_env": DenoisingEnv(pos_cond_kwargs={}),
            }
            for i in range(B)
        ]
        prepared = prepare_flow_grpo_batch(ctx, pairs, microbatch_id=0, optim_step_idx=0).actor
        new_pred = {s: torch.randn(B, *shapes[s], requires_grad=True) for s in streams}
        loss = flow_grpo_loss_formula(
            ctx, pairs, prepared, new_pred=new_pred, old_pred=None, ref_pred=None,
            metrics=metrics, optim_step_idx=0, train_output_inputs=[],
        )
    elif loss_type == "nft":
        pairs = [
            {
                "sample_index": i,
                "prompt": "p",
                "advantage": adv_vals[i],
                "raw_reward": raw_vals[i],
                "x0": (
                    {s: torch.randn(*shapes[s]) for s in streams}
                    if num_streams > 1
                    else torch.randn(*shapes[streams[0]])
                ),
                "timestep": {s: 0.5 for s in streams} if num_streams > 1 else 0.5,
                "denoising_env": DenoisingEnv(pos_cond_kwargs={}),
                "nft_num_timesteps": 1,
            }
            for i in range(B)
        ]
        prepared = prepare_nft_batch(ctx, pairs, microbatch_id=0, optim_step_idx=0).actor
        new_pred = {s: torch.randn(B, *shapes[s], requires_grad=True) for s in streams}
        old_pred = {s: torch.randn(B, *shapes[s]) for s in streams}
        loss = nft_loss_formula(
            ctx, pairs, prepared, new_pred=new_pred, old_pred=old_pred, ref_pred=None,
            metrics=metrics, optim_step_idx=0, train_output_inputs=[],
        )
    elif loss_type == "sft_loss":
        targets = {s: torch.randn(B, *shapes[s]) for s in streams}
        prepared = PreparedBatch(
            latents=targets,
            timesteps={s: torch.full((B,), 500.0) for s in streams},
            timesteps_for_model={s: torch.full((B,), 500.0) for s in streams},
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
            extras={"target": targets, "sigmas": {s: torch.full((B,), 0.5) for s in streams}},
        )
        new_pred = {s: torch.randn(B, *shapes[s], requires_grad=True) for s in streams}
        loss = sft_loss_formula(
            ctx, [{"sample_index": i} for i in range(B)], prepared, new_pred=new_pred, old_pred=None, ref_pred=None,
            metrics=metrics, optim_step_idx=0, train_output_inputs=[],
        )
    elif loss_type == "dmd2":
        batch = [
            {"sample_index": i, "x0": {s: torch.randn(*shapes[s]) for s in streams}, "step_index": 0}
            for i in range(B)
        ]
        prepared = PreparedBatch(
            latents={s: torch.randn(B, *shapes[s]) for s in streams},
            timesteps={s: torch.full((B,), 500.0) for s in streams},
            timesteps_for_model={s: torch.full((B,), 500.0) for s in streams},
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
            extras={"sigmas": {s: torch.full((B,), 0.5) for s in streams}},
        )
        new_pred = {s: torch.randn(B, *shapes[s], requires_grad=True) for s in streams}
        loss = dmd2_loss_formula(
            ctx, batch, prepared, new_pred=new_pred, old_pred=None, ref_pred=None,
            metrics=metrics, optim_step_idx=0, train_output_inputs=[],
        )
    else:
        pairs = [
            {
                "sample_index": i,
                "prompt": "shared",
                "advantage": adv_vals[i],
                "raw_reward": raw_vals[i],
                "latent": {s: torch.randn(*shapes[s]) for s in streams},
                "next_latent": {s: torch.randn(*shapes[s]) for s in streams},
                "timestep": {s: torch.tensor(500.0) for s in streams},
                "sigma": {s: torch.tensor(0.5) for s in streams},
                "next_sigma": {s: torch.tensor(0.0) for s in streams},
                "sigma_max": {s: torch.tensor(1.0) for s in streams},
                "log_prob_old": {s: torch.tensor(0.0) for s in streams},
                "denoising_env": DenoisingEnv(pos_cond_kwargs={}),
            }
            for i in range(B)
        ]
        dealt = attach_reward_guidance(ctx, pairs)
        prepared = prepare_flow_grpo_batch(ctx, dealt, microbatch_id=0, optim_step_idx=0).actor
        new_pred = {s: torch.randn(B, *shapes[s], requires_grad=True) for s in streams}
        loss = art_loss_formula(
            ctx, dealt, prepared, new_pred=new_pred, old_pred=None, ref_pred=None,
            metrics=metrics, optim_step_idx=0, train_output_inputs=[], old_log_prob_from_new=True,
        )

    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    for s in streams:
        assert new_pred[s].grad is not None and torch.isfinite(new_pred[s].grad).all()


def test_zero_miles_edit_synthetic_3stream_multirole_plugin_end_to_end():
    """Prove a brand-new 3-stream model + 2-role algorithm + custom reward plugs in with zero miles/ edits."""

    async def _score_motion(args, samples):
        return [float(i + 1) * 0.5 for i in range(len(samples))]

    def _synth_trainer_configs(args):
        return [
            TrainerConfig(role="critic", syncs_weights_to_rollout=False),
            TrainerConfig(role="actor", syncs_weights_to_rollout=True),
        ]

    def _synth_prepare(ctx, batch, **kwargs):
        bsz = len(batch)
        latents = {s: torch.stack([p["latent"][s] for p in batch]) for s in ("pose", "hand", "depth")}
        return PreparedBatches(
            actor=PreparedBatch(
                latents=latents,
                timesteps={s: torch.full((bsz,), 0.5) for s in latents},
                timesteps_for_model={s: torch.full((bsz,), 500.0) for s in latents},
                model=ctx.models["transformer"],
                component_name="transformer",
                guidance_scale=1.0,
                use_cfg=False,
                cfg_batching=False,
                true_cfg_scale=None,
                pos_cond={},
                neg_cond=None,
                joint_cond=None,
                advantage=torch.ones(bsz),
            )
        )

    def _synth_formula(ctx, batch, prepared, *, new_pred, metrics, **kwargs):
        total = None
        for group, view, _, suffix in iter_stream_views(ctx.args.stream_groups):
            pred = view.cat_tensor(new_pred)
            g_loss = pred.square().mean(dim=1).sum() * group.loss_weight
            total = g_loss if total is None else total + g_loss
            if suffix:
                metrics.emit_mean(f"synth_norm_{suffix}", total=g_loss.detach(), count=len(batch))
        metrics.emit_mean("loss", total=total.detach(), count=len(batch))
        return total

    algo = AlgorithmPlugin(
        loss_type="_synth_3stream_algo",
        uses_rewards=True,
        metric_schema={"synth_norm": MetricReduce.MEAN},
        stream_metric_schema={"synth_norm": MetricReduce.MEAN},
        trainer_configs_fn=_synth_trainer_configs,
        loss_hooks_fn=lambda args, role: LossHooks(prepare=_synth_prepare, formula=_synth_formula),
    )
    model = ModelFamilyPlugin(
        model_family="_synth_3stream_model",
        config_cls_path="miles.backends.fsdp_utils.configs.ltx.LTXTrainPipelineConfig",
    )
    reward = RewardPlugin(
        rm_type="_synth_motion_rm",
        required_media=frozenset({"pose", "hand"}),
        rm_fn=_score_motion,
    )

    ALGORITHM_REGISTRY.register(algo.loss_type, algo)
    MODEL_REGISTRY.register(model.model_family, model)
    REWARD_REGISTRY.register(reward.rm_type, reward)
    try:
        for mode, rm_spec in [
            ("separate", "pose=_synth_motion_rm,hand=_synth_motion_rm,depth=none"),
            ("flatten", "_synth_motion_rm"),
        ]:
            args = Namespace(
                loss_type=algo.loss_type,
                primary_stream="pose",
                forward_extra_streams=["hand", "depth"],
                fsdp_supervised_streams=["pose", "hand", "depth"],
                stream_mode=mode,
                rm_type=rm_spec,
                reward_key=None,
                stream_loss_weight=None,
                custom_rm_path=None,
            )
            groups = resolve_stream_groups(args)
            args.stream_groups = groups
            assert [c.role for c in compute_trainer_configs(args)] == ["critic", "actor"]
            hooks = get_loss_hooks(args, "actor")
            samples = [Sample(index=0), Sample(index=1)]
            scored = asyncio.run(route_rewards(args, samples, groups))
            assert len(scored) == 2

            ctx = DiffusionLossContext(
                models={"transformer": torch.nn.Linear(1, 1)},
                train_pipeline_config=_MinimalConfig(),
                sde_backends={},
                args=args,
                forward_dtype=torch.float32,
                device=torch.device("cpu"),
            )
            batch = [
                {"latent": {"pose": torch.randn(3), "hand": torch.randn(2), "depth": torch.randn(4)}}
                for _ in range(2)
            ]
            prepared = hooks.prepare(ctx, batch).actor
            new_pred = {s: torch.randn_like(t, requires_grad=True) for s, t in prepared.latents.items()}
            metrics = new_metric_buffer(
                group=None,
                device=torch.device("cpu"),
                components=("transformer",),
                streams=("pose", "hand", "depth"),
                algo_plugin=algo,
                args=args,
                stream_groups=groups,
            )
            loss = hooks.formula(ctx, batch, prepared, new_pred=new_pred, metrics=metrics)
            assert torch.isfinite(loss)
            loss.backward()
            assert all(t.grad is not None for t in new_pred.values())
    finally:
        ALGORITHM_REGISTRY.unregister(algo.loss_type)
        MODEL_REGISTRY.unregister(model.model_family)
        REWARD_REGISTRY.unregister(reward.rm_type)
