"""DiffusionART (arXiv:2610.12572, --loss-type art): per-prompt reward guidance, train-input hook and loss formula.

    a rank's pairs --attach_reward_guidance--> every pair carries its prompt's G(c),
                                               samples dealt round-robin to the rollout's optimizer steps
        G(c) = cov_k(reward, final x0) / rms(cov)       unit RMS above a 1e-5 floor; zeros for equal rewards
        a group of n_samples_per_prompt samples that is short, mixes prompts or lacks a final x0 --> ValueError
    recompute pass (optimizer steps 1..) --> pair["velocity_old"], the prediction before the first optimizer step
    loss per pair = sigma * mean((v_old - G - v)^2)
        v == v_old (first step)             sigma                      gradient 2 sigma G / D
        v == v_old + d (later steps)        sigma mean((G + d)^2)      gradient 2 sigma (G + d) / D
        SDE-step KL >= delta and outward    masked: no loss, no gradient
        prompt without guidance             no loss, no gradient; the pair still counts in the mean
    + --diffusion-art-reference-mse-beta * mean((v - v_ref)^2) for every pair, a masked one's too
    SDE-step KL = KL per element of the two velocities' FlowSdeStepBackend steps at noise level 0.8
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import math
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.fsdp_utils.loss_hub import LOSS_HOOKS
from miles.backends.fsdp_utils.loss_hub.art import (
    art_loss_formula,
    attach_reward_guidance,
    reward_guidance,
    sde_step_kl,
)
from miles.backends.fsdp_utils.metrics import new_metric_buffer
from miles.backends.fsdp_utils.sde_step_backend import FlowSdeStepBackend
from miles.ray.data_conversion_hub.art import expand_samples_to_train_pairs
from miles.rollout.step_strategy_hub import sde_window
from miles.streams.view import build_stream_views
from miles.utils.types import DenoisingEnv, DiTTrajectory, Sample

# A name no model gives a stream: the hooks must take it from args.primary_stream.
STREAM = "main"
# A second stream of the forward, all NaN: anything read from it would show in every result.
OTHER = "other"
LATENT = (2, 3, 3)
NUM_ELEMENTS = math.prod(LATENT)
VIEW = (-1, 1, 1, 1)
# --diffusion-art-mask-threshold's default.
MASK_THRESHOLD = 1e-5


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(1).square().mean(dim=1).sqrt()


def test_guidance_is_each_prompts_reward_x0_covariance_at_unit_rms():
    # G_p = cov_p / rms(cov_p),  cov_p = mean_k (r_pk - mean_k r_pk) x_pk; the opposite rewards --> -G
    generator = torch.Generator().manual_seed(0)
    x0 = torch.randn(3, 4, *LATENT, generator=generator)
    rewards = torch.randn(3, 4, generator=generator)

    guidance = reward_guidance(x0.flatten(0, 1), rewards.flatten(), 4)

    assert guidance.shape == (3, *LATENT)
    torch.testing.assert_close(_rms(guidance), torch.ones(3), rtol=1e-5, atol=0)
    covariance = ((rewards - rewards.mean(dim=1, keepdim=True)).view(3, 4, 1, 1, 1) * x0).mean(dim=1)
    torch.testing.assert_close(guidance, covariance / _rms(covariance).view(VIEW), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(reward_guidance(x0.flatten(0, 1), -rewards.flatten(), 4), -guidance)
    # A prompt's guidance does not depend on the prompts beside it.
    torch.testing.assert_close(reward_guidance(x0[1], rewards[1], 4)[0], guidance[1])


@pytest.mark.parametrize(
    ("x0", "rewards"),
    [
        # The fp32 mean of three 0.11s is not 0.11: the centered rewards are rounding noise, not a direction.
        pytest.param(torch.arange(54.0).view(3, *LATENT), [0.11] * 3, id="equal rewards"),
        pytest.param(torch.zeros(2, *LATENT), [0.2, 0.8], id="a zero covariance"),
    ],
)
def test_a_prompt_without_a_direction_gets_zeros(x0, rewards):
    guidance = reward_guidance(x0, torch.tensor(rewards), len(rewards))
    assert guidance.shape == (1, *LATENT) and torch.count_nonzero(guidance) == 0


def test_a_covariance_under_the_floor_is_not_scaled_up_to_unit_rms():
    # x0 = (0, 5e-6), rewards (0.2, 0.8): the covariance over the mean |centered reward| is 5e-6, under the 1e-5 floor
    x0 = torch.stack([torch.zeros(LATENT), torch.full(LATENT, 5e-6)])
    guidance = reward_guidance(x0, torch.tensor([0.2, 0.8]), 2)
    torch.testing.assert_close(guidance, torch.full((1, *LATENT), 0.5))


def test_a_nan_reward_gives_a_nan_direction_to_its_prompt_only():
    """Zeros would leave the prompt untrained without a word; NaN reaches the loss, as under Flow-GRPO."""
    x0 = torch.randn(4, *LATENT, generator=torch.Generator().manual_seed(0))
    guidance = reward_guidance(x0, torch.tensor([math.nan, 0.5, 0.2, 0.8]), 2)
    assert guidance[0].isnan().all() and guidance[1].isfinite().all() and guidance[1].any()


@pytest.mark.parametrize(
    ("sigma", "next_sigma", "kl_per_energy"),
    [
        # At pure noise the mean gap is h |v - v_old| under the variance 0.8^2. FlowUniPC at shift 12 starts at
        # 0.999993, and the engine's isclose still takes it for 1.
        pytest.param(0.999993, 0.9, 0.099993**2 / (2 * 0.64), id="within isclose of pure noise"),
        pytest.param(1.0, 0.0, 1.0 / (2 * 0.64), id="a one-step schedule"),
    ],
)
def test_sde_step_kl_at_pure_noise(sigma, next_sigma, kl_per_energy):
    energy = 0.02
    kl = sde_step_kl(torch.tensor([energy]), torch.tensor([sigma]), torch.tensor([next_sigma]))
    assert kl.item() == pytest.approx(kl_per_energy * energy, rel=1e-5)


def test_sde_step_kl_is_the_kl_of_two_flow_sde_steps_at_noise_level_0_8():
    """The closed form stands in for the SDE step backend an ode stream does not have: a changed kernel, or another
    sigma_max convention at sigma == 1, would leave the mask threshold on a scale the backend does not share."""
    # Every step of a 10-step grid at shift 3: sigma == 1 first (the backend swaps in sigma_max = sigmas[1]), 0 last.
    base = torch.linspace(1.0, 0.0, 11)
    sigmas = 3.0 * base / (1 + 2.0 * base)
    generator = torch.Generator().manual_seed(0)
    latent, velocity, velocity_old = (torch.randn(10, *LATENT, generator=generator) for _ in range(3))

    def flow_sde_step(model_output):
        prev_mean, noise_std, _ = FlowSdeStepBackend().prev_sample_mean_and_std(
            model_output,
            latent,
            sigmas[:-1].view(VIEW),
            sigmas[1:].view(VIEW),
            sigma_max=sigmas[1].expand(10).view(VIEW),
            noise_level=0.8,
        )
        return prev_mean, noise_std

    prev_mean, noise_std = flow_sde_step(velocity)
    prev_mean_old, _ = flow_sde_step(velocity_old)
    backend_kl = (prev_mean - prev_mean_old).square().flatten(1).mean(dim=1) / (2 * noise_std.flatten() ** 2)

    energy = (velocity - velocity_old).square().flatten(1).mean(dim=1)
    torch.testing.assert_close(sde_step_kl(energy, sigmas[:-1], sigmas[1:]), backend_kl, rtol=1e-5, atol=0)


def _metrics():
    """The train loop's buffer: it raises on a key its schema lacks."""
    return new_metric_buffer(None, torch.device("cpu"), ("dit",), streams=(STREAM,))


@pytest.fixture
def step():
    """Four pairs at sigmas 1.0, 0.7, 0.4 and 0.1 (the last one steps to sigma 0), each with a unit-RMS guidance."""
    generator = torch.Generator().manual_seed(0)
    guidance = torch.randn(4, *LATENT, generator=generator)
    return SimpleNamespace(
        velocity_old=torch.randn(4, *LATENT, generator=generator),
        guidance=guidance / _rms(guidance).view(VIEW),
        sigmas=torch.tensor([1.0, 0.7, 0.4, 0.1]),
        next_sigmas=torch.tensor([0.9, 0.6, 0.3, 0.0]),
    )


def _batch(step, *, with_velocity_old=True):
    batch = [{"reward_guidance": {STREAM: guidance}} for guidance in step.guidance]
    if with_velocity_old:
        for pair, velocity_old in zip(batch, step.velocity_old, strict=True):
            pair["velocity_old"] = {STREAM: velocity_old}
    return batch


def _loss(
    step,
    velocity,
    *,
    batch=None,
    metrics=None,
    mask_threshold=math.inf,
    reference_mse_beta=0.0,
    ref_pred=None,
    **kwargs,
):
    """The formula on ``step``'s pairs; no pair is masked unless the test sets the trust region."""
    nan = torch.full((4,), math.nan)
    return art_loss_formula(
        SimpleNamespace(
            args=Namespace(
                primary_stream=STREAM,
                forward_extra_streams=[],
                stream_views=build_stream_views((STREAM,)),
                fsdp_supervised_streams=[STREAM],
                diffusion_art_mask_threshold=mask_threshold,
                diffusion_art_reference_mse_beta=reference_mse_beta,
            ),
            device=torch.device("cpu"),
        ),
        _batch(step) if batch is None else batch,
        SimpleNamespace(
            extras={"sigmas": {STREAM: step.sigmas, OTHER: nan}, "next_sigmas": {STREAM: step.next_sigmas, OTHER: nan}}
        ),
        new_pred={STREAM: velocity, OTHER: nan},
        old_pred=None,
        ref_pred=ref_pred,
        metrics=_metrics() if metrics is None else metrics,
        optim_step_idx=0,
        train_output_inputs=[],
        **kwargs,
    )


def _loss_and_grad(step, velocity, **kwargs):
    velocity = velocity.detach().clone().requires_grad_(True)
    loss = _loss(step, velocity, **kwargs)
    (grad,) = torch.autograd.grad(loss, velocity)
    return loss, grad


def test_at_the_old_policy_each_pair_contributes_its_sigma(step):
    # v == v_old --> residual == -G, mean(G^2) == 1 --> loss == 1.0 + 0.7 + 0.4 + 0.1, gradient == 2 sigma G / D:
    # descent moves v along -G, and x0 = x_t - sigma v along +G.
    # The first optimizer step is never recomputed: its pairs carry no velocity_old.
    loss, grad = _loss_and_grad(
        step,
        step.velocity_old,
        batch=_batch(step, with_velocity_old=False),
        mask_threshold=MASK_THRESHOLD,
        old_log_prob_from_new=True,
    )

    torch.testing.assert_close(loss, torch.tensor(2.2))
    torch.testing.assert_close(grad, 2 * step.sigmas.view(VIEW) * step.guidance / NUM_ELEMENTS)


@pytest.mark.parametrize(
    ("scale", "loss"),
    [
        # The guidance is normalized again where it is used: its scale does not reach the loss ...
        pytest.param(3.0, 2.2, id="scaled to unit RMS"),
        # ... down to the 1e-5 floor: an RMS of 5e-6 counts 0.5, so each pair contributes 0.25 sigma.
        pytest.param(5e-6, 0.25 * 2.2, id="floored"),
        pytest.param(math.nan, math.nan, id="a NaN guidance is a NaN loss, not an untrained pair"),
    ],
)
def test_the_loss_takes_the_direction_of_the_guidance_not_its_scale(step, scale, loss):
    step.guidance *= scale
    torch.testing.assert_close(_loss(step, step.velocity_old), torch.tensor(loss), equal_nan=True)


def test_the_recompute_pass_stores_each_pairs_velocity_and_a_later_step_reads_it(step):
    # bf16 forward --> fp32 velocity_old on the CPU; later v == v_old + 0.5 G --> loss == 1.5^2 (1.0 + 0.7 + 0.4 + 0.1)
    batch = _batch(step, with_velocity_old=False)
    forward = step.velocity_old.bfloat16()

    with torch.no_grad():
        assert _loss(step, forward, batch=batch, write_old_log_prob=True) is None

    stored = torch.stack([pair["velocity_old"][STREAM] for pair in batch])
    assert stored.dtype == torch.float32 and stored.device.type == "cpu"
    assert torch.equal(stored, forward.float())
    torch.testing.assert_close(_loss(step, stored + 0.5 * step.guidance, batch=batch), torch.tensor(1.5**2 * 2.2))


def test_a_later_step_descends_along_the_guidance_and_back_toward_v_old(step):
    # v == v_old + d --> residual == -(G + d) --> gradient == 2 sigma (G + d) / D
    drift = 0.3 * torch.randn(4, *LATENT, generator=torch.Generator().manual_seed(1))

    loss, grad = _loss_and_grad(step, step.velocity_old + drift)

    pull = step.guidance + drift
    torch.testing.assert_close(loss, (step.sigmas * pull.square().flatten(1).mean(dim=1)).sum())
    torch.testing.assert_close(grad, 2 * step.sigmas.view(VIEW) * pull / NUM_ELEMENTS, rtol=1e-5, atol=1e-6)


def test_the_trust_region_masks_a_large_outward_drift_only(step):
    # Descent moves v along the residual -(G + d); SDE-step KLs at delta = 1e-5:
    #   pair 0  d = -0.5 G    residual -0.5 G: further out, KL 2e-3        --> masked
    #   pair 1  d = +0.5 G    residual -1.5 G: back toward v_old           --> kept, 0.7 * 1.5^2
    #   pair 2  d = -1e-4 G   residual -G: further out, KL 2e-9            --> kept, 0.4 * (1 - 1e-4)^2
    #   pair 3  d = -2 G      residual +G: past the target, back           --> kept, 0.1 * 1^2
    drift = torch.tensor([-0.5, 0.5, -1e-4, -2.0]).view(VIEW) * step.guidance
    metrics = _metrics()

    loss, grad = _loss_and_grad(step, step.velocity_old + drift, metrics=metrics, mask_threshold=MASK_THRESHOLD)

    torch.testing.assert_close(loss, torch.tensor(0.7 * 1.5**2 + 0.4 * (1 - 1e-4) ** 2 + 0.1))
    assert torch.count_nonzero(grad[0]) == 0
    assert all(torch.count_nonzero(grad[pair]) > 0 for pair in (1, 2, 3))
    logged = metrics.reduce()
    assert logged["art_masked_frac"] == 0.25
    # Each pair's KL on its own sigmas, masked or not.
    kl = sde_step_kl(drift.square().flatten(1).mean(dim=1), step.sigmas, step.next_sigmas)
    assert logged["art_step_kl"] == pytest.approx(kl.mean().item())


def test_a_pair_of_a_prompt_without_guidance_trains_nothing_and_still_counts(step):
    # Pair 1 has no direction: it is not pulled back to v_old either. The mean is over all 4 pairs, 3 of them guided.
    step.guidance[1] = 0
    drift = 0.3 * torch.randn(4, *LATENT, generator=torch.Generator().manual_seed(1))
    metrics = _metrics()

    loss, grad = _loss_and_grad(step, step.velocity_old + drift, metrics=metrics)

    guided = [0, 2, 3]
    pull = (step.guidance + drift)[guided]
    torch.testing.assert_close(loss, (step.sigmas[guided] * pull.square().flatten(1).mean(dim=1)).sum())
    assert torch.count_nonzero(grad[1]) == 0
    assert all(torch.count_nonzero(grad[pair]) > 0 for pair in guided)
    logged = metrics.reduce()
    assert logged["loss"] == pytest.approx(loss.item() / 4)
    assert logged["art_guided_frac"] == 0.75


def test_the_anchor_to_the_reference_model_also_holds_a_masked_pair(step):
    """Half way along the guidance every pair still moves outward, so a zero threshold leaves the anchor alone."""
    velocity = step.velocity_old - 0.5 * step.guidance
    reference = {STREAM: velocity - 0.5, OTHER: torch.full((4,), math.nan)}
    metrics = _metrics()

    masked = _loss(step, velocity, mask_threshold=1e-12, reference_mse_beta=0.1, ref_pred=reference, metrics=metrics)

    torch.testing.assert_close(masked, torch.tensor(0.1 * 4 * 0.25))
    logged = metrics.reduce()
    assert logged["art_masked_frac"] == 1 and logged["art_reference_mse"] == pytest.approx(0.25)
    torch.testing.assert_close(
        _loss(step, velocity, reference_mse_beta=0.1, ref_pred=reference),
        _loss(step, velocity) + torch.tensor(0.1 * 4 * 0.25),
    )
    with pytest.raises(ValueError, match="--ref-mode"):
        _loss(step, velocity, reference_mse_beta=0.1)


def test_debug_mode_compares_v_old_with_the_engines_velocity(step):
    # engine velocity == v_old + 0.25 while the trained velocity has moved on: the diff is 0.25, not the drift
    batch = _batch(step)
    for pair, velocity_old in zip(batch, step.velocity_old, strict=True):
        pair["rollout_debug_tensors"] = {STREAM: {"rollout_step_model_output": velocity_old + 0.25}}
    metrics = _metrics()

    _loss(step, step.velocity_old + 1.0, batch=batch, metrics=metrics)

    logged = metrics.reduce()
    assert logged["model_output_mean_abs_diff"] == pytest.approx(0.25)
    assert logged["model_output_max_abs_diff"] == pytest.approx(0.25)


def _hook_ctx(num_steps_per_rollout=1):
    return SimpleNamespace(
        args=Namespace(
            primary_stream=STREAM,
            stream_views=build_stream_views((STREAM,)),
            fsdp_supervised_streams=[STREAM],
            n_samples_per_prompt=4,
            num_steps_per_rollout=num_steps_per_rollout,
        )
    )


def _rank_pairs():
    """A rank's converted pairs, sample-major: 2 prompts x 4 samples (10 .. 17) x 3 rollout steps."""
    generator = torch.Generator().manual_seed(1)
    pairs = []
    for position in range(8):
        reward = torch.rand((), generator=generator).item()
        step_next_latents = [torch.randn(*LATENT, generator=generator) for _ in range(3)]
        final_x0 = step_next_latents[-1]
        pairs += [
            {
                "sample_index": 10 + position,
                "prompt": f"prompt {position // 4}",
                "view_reward": {STREAM: reward},
                # The opposite sign: a direction taken from the advantages would point down the reward.
                "advantage": {STREAM: -reward},
                "final_x0": {STREAM: final_x0},
                "next_latent": {STREAM: step_next_latents[step_index], OTHER: torch.tensor(math.nan)},
                "next_sigma": {STREAM: torch.tensor(next_sigma), OTHER: torch.tensor(math.nan)},
                "step": step_index,
            }
            for step_index, next_sigma in enumerate([2 / 3, 1 / 3, 0.0])
        ]
    return pairs


def test_every_pair_gets_the_guidance_of_its_prompts_final_x0s():
    # A sample's final x0 is its last pair's next latent; samples 10..13 are prompt 0, 14..17 prompt 1.
    pairs = _rank_pairs()
    x0 = torch.stack([pair["next_latent"][STREAM] for pair in pairs[2::3]])
    rewards = torch.tensor([pair["view_reward"][STREAM] for pair in pairs[2::3]])
    guidance = reward_guidance(x0, rewards, 4)

    out = attach_reward_guidance(_hook_ctx(), pairs)

    # One optimizer step: the converter's order.
    assert len(out) == len(pairs) and all(got is pair for got, pair in zip(out, pairs, strict=True))
    for pair in out:
        prompt = (pair["sample_index"] - 10) // 4
        assert torch.equal(pair["reward_guidance"][STREAM], guidance[prompt])
    # One dict per prompt, not a copy per pair.
    assert len({id(pair["reward_guidance"]) for pair in out}) == 2


def test_each_optimizer_step_gets_samples_of_every_prompt():
    # 2 optimizer steps. Samples a0 a1 a2 a3 b0 b1 b2 b3 -->
    #   step 0: a0 a2 b0 b2     step 1: a1 a3 b1 b3     (a sample's 3 pairs stay together, in rollout order)
    out = attach_reward_guidance(_hook_ctx(num_steps_per_rollout=2), _rank_pairs())

    assert [(pair["sample_index"], pair["step"]) for pair in out] == [
        (sample_index, step_index) for sample_index in (10, 12, 14, 16, 11, 13, 15, 17) for step_index in range(3)
    ]


@pytest.mark.parametrize(
    "held",
    [
        pytest.param(lambda pair: pair["sample_index"] < 17, id="part of a prompt's samples"),
        # a0 a2 b0 b2: four samples, as many as a prompt has, of two prompts.
        pytest.param(lambda pair: pair["sample_index"] % 2 == 0, id="a stride shard"),
    ],
)
def test_a_rank_without_all_final_x0s_of_each_prompt_is_rejected(held):
    pairs = [pair for pair in _rank_pairs() if held(pair)]
    with pytest.raises(ValueError, match="aggregates the final x0s of all of a prompt's samples on one DP rank"):
        attach_reward_guidance(_hook_ctx(), pairs)


def test_pairs_without_final_x0_are_rejected():
    pairs = _rank_pairs()
    for pair in pairs:
        pair.pop("final_x0")
    with pytest.raises(ValueError, match="aggregates the final x0s of all of a prompt's samples on one DP rank"):
        attach_reward_guidance(_hook_ctx(), pairs)


NUM_ROLLOUT_STEPS = 4


def _rollout_samples(rewards):
    """Two samples per prompt of a 4-step ODE rollout (sigmas 1.0, 0.75, 0.5, 0.25), as the sde_window strategy asks
    for it when every step is trained: all states and the final x0."""
    trained_steps, returned_steps, _ = sde_window(
        Namespace(diffusion_num_sde_steps=NUM_ROLLOUT_STEPS, diffusion_sde_window_range=None),
        Sample(),
        num_steps=NUM_ROLLOUT_STEPS,
        seed=0,
    )
    generator = torch.Generator().manual_seed(2)
    return [
        Sample(
            index=10 + position,
            prompt=f"prompt {position // 2}",
            reward=reward,
            rollout_log_probs=torch.zeros(NUM_ROLLOUT_STEPS),
            denoising_env=DenoisingEnv(),
            dit_trajectory=DiTTrajectory(
                latents=torch.randn(len(returned_steps), *LATENT, generator=generator),
                timesteps=torch.linspace(1000.0, 0.0, NUM_ROLLOUT_STEPS + 1),
                sigmas=torch.linspace(1.0, 0.0, NUM_ROLLOUT_STEPS + 1),
                latent_step_indices=torch.tensor(returned_steps),
            ),
            train_metadata={"sde_step_indices": trained_steps},
        )
        for position, reward in enumerate(rewards)
    ]


def test_converted_pairs_run_through_the_hooks_in_the_trunks_order():
    """The hooks meet only in the train loop: a field one writes and the next reads otherwise fails on a GPU run."""
    # 2 prompts x 2 samples x 4 rollout steps (sigmas 1.0, 0.75, 0.5, 0.25), 2 optimizer steps; prompt b's rewards
    # are equal.
    #   K = 2 --> G(a) = (x0 of the better sample - x0 of the worse) / rms
    #   step 0: a0 b0   v == v_old              --> 1.0 + 0.75 + 0.5 + 0.25
    #   step 1: a1 b1   v == v_old + 0.1 G      --> 1.1^2 * 2.5                  (back toward v_old: not masked)
    hooks = LOSS_HOOKS[("art", "actor")]
    rewards = [0.2, 0.8, 0.5, 0.5]
    samples = _rollout_samples(rewards)
    ctx = SimpleNamespace(
        args=Namespace(
            primary_stream=STREAM,
            forward_extra_streams=[],
            stream_views=build_stream_views((STREAM,)),
            fsdp_supervised_streams=[STREAM],
            n_samples_per_prompt=2,
            num_steps_per_rollout=2,
            diffusion_art_mask_threshold=MASK_THRESHOLD,
            diffusion_art_reference_mse_beta=0.0,
            diffusion_adv_clip_max=5.0,
            diffusion_guidance_scale=1.0,
            diffusion_true_cfg_scale=None,
        ),
        device=torch.device("cpu"),
        train_pipeline_config=SimpleNamespace(
            cfg_batching=False,
            process_timestep_as_input=lambda timesteps: timesteps / 1000.0,
            prepare_cond_kwargs=lambda cond, device: {},
            collate_cond_for_sample_batch=lambda conds, device, pad_to_len=None: {},
        ),
        models={"dit": object()},
    )

    pairs = hooks.train_input(
        ctx, expand_samples_to_train_pairs(ctx.args, samples, {STREAM: rewards}, {STREAM: rewards})["train_data"]
    )

    assert [pair["sample_index"] for pair in pairs] == [10] * 4 + [12] * 4 + [11] * 4 + [13] * 4
    better_minus_worse = samples[1].dit_trajectory.latents[-1] - samples[0].dit_trajectory.latents[-1]
    torch.testing.assert_close(
        pairs[0]["reward_guidance"][STREAM], better_minus_worse / better_minus_worse.square().mean().sqrt()
    )
    assert torch.count_nonzero(pairs[4]["reward_guidance"][STREAM]) == 0

    def formula(window, velocity, **kwargs):
        return hooks.formula(
            ctx,
            window,
            hooks.prepare(ctx, window, microbatch_id=0, optim_step_idx=0).actor,
            new_pred={STREAM: velocity},
            old_pred=None,
            ref_pred=None,
            metrics=_metrics(),
            optim_step_idx=0,
            train_output_inputs=[],
            **kwargs,
        )

    first_window, second_window = pairs[:8], pairs[8:]
    velocity_old = torch.randn(8, *LATENT, generator=torch.Generator().manual_seed(3))
    assert formula(second_window, velocity_old, write_old_log_prob=True) is None
    torch.testing.assert_close(
        formula(
            first_window,
            torch.randn(8, *LATENT, generator=torch.Generator().manual_seed(4)),
            old_log_prob_from_new=True,
        ),
        torch.tensor(2.5),
    )
    guidance = torch.stack([pair["reward_guidance"][STREAM] for pair in second_window])
    torch.testing.assert_close(formula(second_window, velocity_old + 0.1 * guidance), torch.tensor(1.1**2 * 2.5))
