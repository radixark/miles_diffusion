"""SDE noise replay via snapshotted RNG states inside Flow-GRPO.

    rollout:  state_t = gen.get_state();  eps_t ~ N(0, I);  x_{t+1} = mu_q + s_t * eps_t
    trainer:  eps_t = replay(state_t)  -->  residual = (mu_{theta_0}.detach() - mu_theta) + s_t * eps_t

    - Bit-exact variance noise replay from 1D uint8 RNG state snapshots (including views with non-zero storage_offset)
    - Step 0 (theta == theta_0): even when mu_q != mu_{theta_0}, ratio == 1 and gradient equals unbiased
      d/d(mu) log N(mu_{theta_0} + s * eps | mu, s^2) with zero drift toward mu_q (for both FlowSDE and CPS)
    - Multi-step (num_steps_per_rollout > 1): pre-pass (write_old_log_prob=True) anchors sde_replay_prev_mean_old
      at theta_0 so later optimizer steps reflect true policy movement (theta - theta_0) and PPO clipping
    - Multi-stream (scored visual + ode audio, and scored visual + scored audio)
    - Wire protocol roundtrip: RolloutImageResponse -> Sample -> expand_samples_to_train_pairs -> flow_grpo_batch
    - Loud failure on missing RNG states, missing pre-update anchors, or mismatched noise / rollout log-probs
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save

from miles.backends.fsdp_utils.loss_hub.flow_grpo import flow_grpo_batch, flow_grpo_loss_formula
from miles.backends.fsdp_utils.sde_step_backend import (
    CpsSdeStepBackend,
    FlowSdeStepBackend,
    replay_sde_variance_noise,
)
from miles.ray.data_conversion_hub.flow_grpo import expand_samples_to_train_pairs
from miles.rollout.sglang_diffusion_rollout import build_rollout_sampling_params
from miles.utils.diffusion_rollout_response import apply_rollout_image_response
from miles.utils.types import CondKwargs, DenoisingEnv, DiTTrajectory, RolloutSdeRngStates, Sample


class _MetricRecorder:
    def __init__(self):
        self.means: dict[str, list[tuple[float, int]]] = {}
        self.maxes: dict[str, list[float]] = {}

    def emit_mean(self, key, *, total, count):
        self.means.setdefault(key, []).append((float(total.detach().item()), int(count)))

    def emit_max(self, key, value):
        self.maxes.setdefault(key, []).append(float(value.detach().item()))


def _encode_tensor(t: torch.Tensor) -> dict:
    return {"__tensor__": True, "data": save({"t": t.contiguous()})}


def _snapshot_and_draw(
    seed: int, *, num_steps: int, sample_shape: tuple[int, ...], sde_steps: list[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulate FlowRolloutController._rollout_variance_noise on CPU, returning (states, step_indices, full_noises)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Advance the generator as initial latent sampling would before the denoising loop.
    torch.randn((1, 5), generator=gen)
    states = []
    noises = []
    for step in range(num_steps):
        if step in sde_steps:
            states.append(gen.get_state().cpu().clone())
            noises.append(torch.randn((1, *sample_shape), dtype=torch.float32, generator=gen)[0])
        else:
            noises.append(torch.zeros(sample_shape, dtype=torch.float32))
    return (
        torch.stack(states, dim=0),
        torch.tensor(sde_steps, dtype=torch.long),
        torch.stack(noises, dim=0),
    )


def _dummy_pipeline_config():
    return SimpleNamespace(
        cfg_batching=False,
        process_timestep_as_input=lambda t: t,
        prepare_cond_kwargs=lambda cond, device: cond,
        collate_cond_for_sample_batch=lambda items, device, pad_to_len=None: items,
    )


def test_replay_sde_variance_noise_is_bitwise_exact_including_nonzero_offset_views():
    sample_shape = (2, 4, 4)
    states, _, full_noises = _snapshot_and_draw(123, num_steps=4, sample_shape=sample_shape, sde_steps=[0, 1, 2, 3])
    # Pass direct views from a stacked [K, S] tensor so rows 1..3 have non-zero storage_offset.
    replayed = replay_sde_variance_noise(
        sample_shape,
        [states[i] for i in range(4)],
        ["cpu"] * 4,
        device=torch.device("cpu"),
    )
    torch.testing.assert_close(replayed, full_noises, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("sde_type,backend_cls", [("sde", FlowSdeStepBackend), ("cps", CpsSdeStepBackend)])
def test_step0_eliminates_single_step_train_rollout_mismatch_in_ratio_and_gradient(sde_type, backend_cls):
    """When engine mean mu_q != trainer mean mu_theta0, replay yields ratio == 1 and unbiased gradient at theta0."""
    backend = backend_cls()
    stream = "visual"
    noise_level = 0.7
    sample_shape = (2, 3, 3)
    sigmas = torch.tensor([0.8, 0.55])
    next_sigmas = torch.tensor([0.55, 0.25])
    sigma_max = torch.tensor([0.8, 0.8])
    view = (-1, 1, 1, 1)

    states, _, noises = _snapshot_and_draw(7, num_steps=2, sample_shape=sample_shape, sde_steps=[0, 1])
    latents = torch.randn((2, *sample_shape))
    # Simulate a large engine/trainer numerical discrepancy (v_rollout != v_trainer).
    v_rollout = torch.zeros_like(latents)
    v_trainer = torch.full_like(latents, 1.5)

    mu_q, noise_std, _ = backend.prev_sample_mean_and_std(
        v_rollout, latents, sigmas.view(view), next_sigmas.view(view), sigma_max=sigma_max.view(view), noise_level=noise_level
    )
    x_next_rollout = mu_q + noise_std * noises
    rollout_log_prob = backend.log_prob(x_next_rollout, mu_q, noise_std).detach()

    args = SimpleNamespace(
        diffusion_clip_range=0.2,
        diffusion_noise_level={stream: noise_level},
        sde_step_backend_path={stream: "backend"},
        diffusion_kl_beta={stream: 0.0},
        diffusion_log_prob_weight=None,
        diffusion_score_centering=False,
        diffusion_sde_noise_replay=True,
        diffusion_recompute_old_log_prob=True,
        diffusion_guidance_scale=1.0,
        diffusion_true_cfg_scale=None,
        diffusion_adv_clip_max=5.0,
        diffusion_resolution_bucket_list=(),
        diffusion_num_frames_bucket_list=(),
        primary_stream=stream,
    )
    ctx = SimpleNamespace(
        args=args,
        sde_backends={stream: backend},
        models={"dit": object()},
        device=torch.device("cpu"),
        train_pipeline_config=_dummy_pipeline_config(),
    )
    env = DenoisingEnv(pos_cond_kwargs=CondKwargs(), neg_cond_kwargs=None)
    batch = [
        {
            "latent": {stream: latents[i]},
            "next_latent": {stream: x_next_rollout[i]},
            "timestep": {stream: sigmas[i] * 1000.0},
            "sigma": {stream: sigmas[i]},
            "next_sigma": {stream: next_sigmas[i]},
            "sigma_max": {stream: sigma_max[i]},
            "log_prob_old": {stream: rollout_log_prob[i]},
            "log_prob_rollout": {stream: rollout_log_prob[i]},
            "sde_rng_state": {stream: states[i]},
            "sde_rng_device": {stream: "cpu"},
            "rollout_debug_tensors": {stream: {"rollout_step_variance_noise": noises[i]}},
            "advantage": 1.5 if i == 0 else -0.8,
            "denoising_env": env,
        }
        for i in range(2)
    ]
    prepared = flow_grpo_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
    pred = v_trainer.clone().requires_grad_(True)
    metrics = _MetricRecorder()
    loss = flow_grpo_loss_formula(
        ctx,
        batch,
        prepared,
        new_pred={stream: pred},
        old_pred=None,
        ref_pred=None,
        metrics=metrics,
        optim_step_idx=0,
        train_output_inputs=[],
        old_log_prob_from_new=True,
    )
    (grad_replayed,) = torch.autograd.grad(loss, pred)

    # Compare against an oracle where rollout had NO mismatch (mu_q == mu_theta0).
    oracle_pred = v_trainer.clone().requires_grad_(True)
    mu_theta0, noise_std_o, _ = backend.prev_sample_mean_and_std(
        oracle_pred,
        latents,
        sigmas.view(view),
        next_sigmas.view(view),
        sigma_max=sigma_max.view(view),
        noise_level=noise_level,
    )
    x_next_oracle = (mu_theta0.detach() + noise_std_o * noises).detach()
    lp_oracle = backend.log_prob(x_next_oracle, mu_theta0, noise_std_o)
    ratio_oracle = torch.exp(lp_oracle - lp_oracle.detach())
    adv = torch.tensor([1.5, -0.8])
    loss_oracle = (-adv * ratio_oracle).sum()
    (grad_oracle,) = torch.autograd.grad(loss_oracle, oracle_pred)

    torch.testing.assert_close(grad_replayed, grad_oracle, rtol=1e-5, atol=1e-6)
    assert metrics.means["ratio_abs_minus_1"][0][0] == pytest.approx(0.0, abs=1e-7)
    assert metrics.means["sde_noise_replay_log_prob_abs_diff"][0][0] < 1e-5
    assert metrics.maxes["sde_noise_replay_noise_max_abs_diff"][0] == 0.0

    # Without noise replay (even with recompute_old_log_prob=True), gradient is biased by mu_q - mu_theta0.
    args.diffusion_sde_noise_replay = False
    prepared_plain = flow_grpo_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
    pred_plain = v_trainer.clone().requires_grad_(True)
    loss_plain = flow_grpo_loss_formula(
        ctx,
        batch,
        prepared_plain,
        new_pred={stream: pred_plain},
        old_pred=None,
        ref_pred=None,
        metrics=_MetricRecorder(),
        optim_step_idx=0,
        train_output_inputs=[],
        old_log_prob_from_new=True,
    )
    (grad_plain,) = torch.autograd.grad(loss_plain, pred_plain)
    # Every element of the plain recompute gradient is systematically shifted by (mu_q - mu_theta0) / D.
    assert (grad_plain - grad_oracle).abs().min().item() > 1e-2


def test_multistep_prepass_anchors_theta0_so_ppo_ratio_tracks_policy_update():
    """For optim_step_idx >= 1, pre-pass stores theta0 prev_mean so ratio reflects theta_1 - theta_0, not 1.0."""
    backend = FlowSdeStepBackend()
    stream = "visual"
    noise_level = 0.7
    sample_shape = (2, 2, 2)
    sigmas = torch.tensor([0.8, 0.55])
    next_sigmas = torch.tensor([0.55, 0.25])
    sigma_max = torch.tensor([0.8, 0.8])
    view = (-1, 1, 1, 1)

    states, _, noises = _snapshot_and_draw(99, num_steps=2, sample_shape=sample_shape, sde_steps=[0, 1])
    latents = torch.randn((2, *sample_shape))
    v_rollout = torch.zeros_like(latents)
    v_theta0 = torch.full_like(latents, 1.0)
    v_theta1 = torch.full_like(latents, 1.3)

    mu_q, noise_std, _ = backend.prev_sample_mean_and_std(
        v_rollout, latents, sigmas.view(view), next_sigmas.view(view), sigma_max=sigma_max.view(view), noise_level=noise_level
    )
    x_next_rollout = mu_q + noise_std * noises
    rollout_log_prob = backend.log_prob(x_next_rollout, mu_q, noise_std).detach()

    args = SimpleNamespace(
        diffusion_clip_range=0.2,
        diffusion_noise_level={stream: noise_level},
        sde_step_backend_path={stream: "backend"},
        diffusion_kl_beta={stream: 0.0},
        diffusion_log_prob_weight=None,
        diffusion_score_centering=False,
        diffusion_sde_noise_replay=True,
        diffusion_recompute_old_log_prob=True,
        diffusion_guidance_scale=1.0,
        diffusion_true_cfg_scale=None,
        diffusion_adv_clip_max=5.0,
        diffusion_resolution_bucket_list=(),
        diffusion_num_frames_bucket_list=(),
        primary_stream=stream,
    )
    ctx = SimpleNamespace(
        args=args,
        sde_backends={stream: backend},
        models={"dit": object()},
        device=torch.device("cpu"),
        train_pipeline_config=_dummy_pipeline_config(),
    )
    env = DenoisingEnv(pos_cond_kwargs=CondKwargs(), neg_cond_kwargs=None)
    batch = [
        {
            "latent": {stream: latents[i]},
            "next_latent": {stream: x_next_rollout[i]},
            "timestep": {stream: sigmas[i] * 1000.0},
            "sigma": {stream: sigmas[i]},
            "next_sigma": {stream: next_sigmas[i]},
            "sigma_max": {stream: sigma_max[i]},
            "log_prob_old": {stream: rollout_log_prob[i]},
            "log_prob_rollout": {stream: rollout_log_prob[i]},
            "sde_rng_state": {stream: states[i]},
            "sde_rng_device": {stream: "cpu"},
            "advantage": 1.0,
            "denoising_env": env,
        }
        for i in range(2)
    ]

    # Step 1a: Pre-pass on theta0 (write_old_log_prob=True), before step 0 updates weights.
    prepared_pre = flow_grpo_batch(ctx, batch, microbatch_id=1, optim_step_idx=1)
    assert (
        flow_grpo_loss_formula(
            ctx,
            batch,
            prepared_pre,
            new_pred={stream: v_theta0},
            old_pred=None,
            ref_pred=None,
            metrics=_MetricRecorder(),
            optim_step_idx=1,
            train_output_inputs=[],
            write_old_log_prob=True,
        )
        is None
    )
    assert all("sde_replay_prev_mean_old" in pair for pair in batch)

    # Step 1b: Training forward on updated theta1 (old_log_prob_from_new=False).
    prepared_step1 = flow_grpo_batch(ctx, batch, microbatch_id=1, optim_step_idx=1)
    pred1 = v_theta1.clone().requires_grad_(True)
    metrics_step1 = _MetricRecorder()
    loss_step1 = flow_grpo_loss_formula(
        ctx,
        batch,
        prepared_step1,
        new_pred={stream: pred1},
        old_pred=None,
        ref_pred=None,
        metrics=metrics_step1,
        optim_step_idx=1,
        train_output_inputs=[],
        old_log_prob_from_new=False,
    )
    # Ratio must deviate from 1.0 because theta1 != theta0 (not collapse to 1.0!).
    assert metrics_step1.means["ratio_abs_minus_1"][0][0] > 1e-4

    # Verify exact agreement with oracle anchored at mu_theta0 + noise_std * noises.
    mu_theta0, noise_std_o, _ = backend.prev_sample_mean_and_std(
        v_theta0, latents, sigmas.view(view), next_sigmas.view(view), sigma_max=sigma_max.view(view), noise_level=noise_level
    )
    x_anchor = (mu_theta0 + noise_std_o * noises).detach()
    lp_old_o = backend.log_prob(x_anchor, mu_theta0, noise_std_o).detach()
    pred1_o = v_theta1.clone().requires_grad_(True)
    mu_theta1, _, _ = backend.prev_sample_mean_and_std(
        pred1_o, latents, sigmas.view(view), next_sigmas.view(view), sigma_max=sigma_max.view(view), noise_level=noise_level
    )
    lp_new_o = backend.log_prob(x_anchor, mu_theta1, noise_std_o)
    ratio_o = torch.exp(lp_new_o - lp_old_o)
    loss_o = torch.maximum(-ratio_o, -torch.clamp(ratio_o, 0.8, 1.2)).sum()
    torch.testing.assert_close(loss_step1, loss_o, rtol=1e-5, atol=1e-6)
    (grad1,) = torch.autograd.grad(loss_step1, pred1)
    (grad1_o,) = torch.autograd.grad(loss_o, pred1_o)
    torch.testing.assert_close(grad1, grad1_o, rtol=1e-5, atol=1e-6)


def test_wire_protocol_response_parsing_and_data_conversion_roundtrip_multistream():
    """Verify request flag, response parsing, and Flow-GRPO data conversion for scored visual + ode audio."""
    rollout_args = Namespace(
        diffusion_negative_prompt=None,
        diffusion_eval_num_steps=None,
        diffusion_num_steps=4,
        diffusion_generator_device="cpu",
        diffusion_width=64,
        diffusion_height=64,
        diffusion_guidance_scale=1.0,
        diffusion_true_cfg_scale=None,
        rollout_video_dtype=None,
        diffusion_sde_type={"visual": "sde", "audio": "ode"},
        diffusion_noise_level={"visual": 0.7, "audio": 0.0},
        diffusion_log_prob_no_const={"visual": False, "audio": True},
        diffusion_debug_mode=False,
        forward_extra_streams=["audio"],
        rollout_extra_stream_sde_args={"audio": {"rollout_sde_type": "ode", "rollout_log_prob_no_const": True}},
        diffusion_sde_noise_replay=True,
        use_output_store=False,
        rm_type="none",
        custom_rm_path=None,
        diffusion_output_num_frames=None,
        diffusion_fps=None,
        diffusion_quality="default",
        diffusion_guidance_scale_2=None,
        train_pipeline_config_path=None,
        primary_stream="visual",
        sde_step_backend_path={"visual": "miles.backends.fsdp_utils.sde_step_backend.FlowSdeStepBackend"},
    )
    train_params = build_rollout_sampling_params(rollout_args, evaluation=False)
    assert train_params["rollout_return_sde_rng_states"] is True
    eval_params = build_rollout_sampling_params(rollout_args, evaluation=True)
    assert "rollout_return_sde_rng_states" not in eval_params

    sde_steps = [1, 2]
    states, step_indices, full_noises = _snapshot_and_draw(55, num_steps=4, sample_shape=(2, 4, 4), sde_steps=sde_steps)
    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
    timesteps = sigmas[:-1] * 1000.0
    body = {
        "request_id": "req-1",
        "prompt": "a cat",
        "seed": 55,
        "rollout_log_probs": _encode_tensor(torch.tensor([0.0, -1.2, -1.3, 0.0])),
        "denoising_env": {"pos_cond_kwargs": {"fps": 24.0}, "neg_cond_kwargs": None},
        "dit_trajectory": {
            "latents": _encode_tensor(torch.randn(5, 2, 4, 4)),
            "timesteps": _encode_tensor(timesteps),
            "sigmas": _encode_tensor(sigmas),
            "latent_step_indices": None,
        },
        "rollout_sde_rng_states": {
            "states": _encode_tensor(states),
            "step_indices": _encode_tensor(step_indices),
            "generator_device": "cpu",
        },
        "extra_streams": {
            "audio": {
                "generated_output": None,
                "rollout_log_probs": _encode_tensor(torch.zeros(4)),
                "rollout_debug_tensors": None,
                "dit_trajectory": {
                    "latents": _encode_tensor(torch.randn(5, 1, 8)),
                    "timesteps": _encode_tensor(timesteps),
                    "sigmas": _encode_tensor(sigmas),
                    "latent_step_indices": None,
                },
                "rollout_sde_rng_states": None,
                "rollout_sde_kernel": {"rollout_sde_type": "ode", "rollout_log_prob_no_const": True},
            }
        },
    }
    sample = apply_rollout_image_response(Sample(index=0, prompt="a cat"), body)
    sample.train_metadata = {"sde_step_indices": sde_steps}
    assert isinstance(sample.rollout_sde_rng_states, RolloutSdeRngStates)
    assert sample.extra_streams["audio"].rollout_sde_rng_states is None

    converted = expand_samples_to_train_pairs(rollout_args, [sample], rewards=[1.0], raw_rewards=[1.0])
    pairs = converted["train_data"]
    assert len(pairs) == 2
    assert "log_prob_rollout" in pairs[0]
    replayed = replay_sde_variance_noise(
        (2, 4, 4),
        [p["sde_rng_state"]["visual"] for p in pairs],
        [p["sde_rng_device"]["visual"] for p in pairs],
        device=torch.device("cpu"),
    )
    torch.testing.assert_close(replayed, full_noises[sde_steps], rtol=0.0, atol=0.0)
    assert "audio" not in pairs[0]["sde_rng_state"]


def test_fails_loudly_on_missing_rng_states_or_mismatched_replay():
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    timesteps = sigmas[:-1] * 1000.0
    sample = Sample(
        index=0,
        prompt="x",
        denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs()),
        rollout_log_probs=torch.tensor([-1.0, -1.0]),
        dit_trajectory=DiTTrajectory(latents=torch.zeros(3, 2, 2, 2), timesteps=timesteps, sigmas=sigmas),
        rollout_sde_rng_states=None,
        train_metadata={"sde_step_indices": [0]},
    )
    args = Namespace(
        primary_stream="visual",
        forward_extra_streams=[],
        diffusion_sde_noise_replay=True,
        sde_step_backend_path={"visual": "backend"},
    )
    with pytest.raises(ValueError, match="requires rollout_sde_rng_states"):
        expand_samples_to_train_pairs(args, [sample], rewards=[1.0], raw_rewards=[1.0])

    # Mismatched rollout_log_probs fails loudly at step 0.
    backend = FlowSdeStepBackend()
    states, _, _ = _snapshot_and_draw(1, num_steps=1, sample_shape=(2, 2, 2), sde_steps=[0])
    latents = torch.zeros((1, 2, 2, 2))
    loss_args = SimpleNamespace(
        diffusion_clip_range=0.2,
        diffusion_noise_level={"visual": 0.7},
        sde_step_backend_path={"visual": "backend"},
        diffusion_kl_beta={"visual": 0.0},
        diffusion_log_prob_weight=None,
        diffusion_score_centering=False,
        diffusion_sde_noise_replay=True,
        diffusion_recompute_old_log_prob=True,
        diffusion_guidance_scale=1.0,
        diffusion_true_cfg_scale=None,
        diffusion_adv_clip_max=5.0,
        diffusion_resolution_bucket_list=(),
        diffusion_num_frames_bucket_list=(),
        primary_stream="visual",
    )
    ctx = SimpleNamespace(
        args=loss_args,
        sde_backends={"visual": backend},
        models={"dit": object()},
        device=torch.device("cpu"),
        train_pipeline_config=_dummy_pipeline_config(),
    )
    bad_batch = [
        {
            "latent": {"visual": latents[0]},
            "next_latent": {"visual": latents[0]},
            "timestep": {"visual": torch.tensor(800.0)},
            "sigma": {"visual": torch.tensor(0.8)},
            "next_sigma": {"visual": torch.tensor(0.5)},
            "sigma_max": {"visual": torch.tensor(0.8)},
            "log_prob_old": {"visual": torch.tensor(-99.0)},
            "log_prob_rollout": {"visual": torch.tensor(-99.0)},
            "sde_rng_state": {"visual": states[0]},
            "sde_rng_device": {"visual": "cpu"},
            "advantage": 1.0,
            "denoising_env": DenoisingEnv(pos_cond_kwargs=CondKwargs()),
        }
    ]
    prepared = flow_grpo_batch(ctx, bad_batch, microbatch_id=0, optim_step_idx=0)
    with pytest.raises(ValueError, match="SDE noise replay log-prob mismatch"):
        flow_grpo_loss_formula(
            ctx,
            bad_batch,
            prepared,
            new_pred={"visual": torch.zeros_like(latents)},
            old_pred=None,
            ref_pred=None,
            metrics=_MetricRecorder(),
            optim_step_idx=0,
            train_output_inputs=[],
            old_log_prob_from_new=True,
        )

    # Missing pre-update anchor on optim_step_idx > 0 (old_log_prob_from_new=False) fails loudly.
    with pytest.raises(ValueError, match="requires pre-update prev_mean anchors"):
        flow_grpo_loss_formula(
            ctx,
            bad_batch,
            prepared,
            new_pred={"visual": torch.zeros_like(latents)},
            old_pred=None,
            ref_pred=None,
            metrics=_MetricRecorder(),
            optim_step_idx=1,
            train_output_inputs=[],
            old_log_prob_from_new=False,
        )
