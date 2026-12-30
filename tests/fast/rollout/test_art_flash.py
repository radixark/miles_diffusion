"""ART-Flash: `random_step_subset_and_return_last` sparse high-noise rollout, `final_x0` conversion, and loss parity."""

from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci

from miles.backends.fsdp_utils.loss_hub.art import (
    ART_STREAM_VIEW_METRIC_KEYS,
    art_loss_formula,
    attach_reward_guidance,
    reward_guidance,
)
from miles.backends.fsdp_utils.metrics import new_metric_buffer
from miles.ray.data_conversion_hub import resolve_conversion
from miles.ray.data_conversion_hub.art import expand_samples_to_train_pairs
from miles.rollout.step_strategy_hub import random_step_subset_and_return_last
from miles.streams.view import build_stream_views
from miles.utils.types import CondKwargs, DenoisingEnv, DiTTrajectory, RolloutStreamData, Sample

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])


def test_random_step_subset_and_return_last_selects_high_noise_steps_and_always_returns_final_x0():
    """Catches missing terminal x0 index or out-of-range / duplicate steps in ART-Flash step selection."""
    args = Namespace(diffusion_num_sde_steps=2, diffusion_sde_window_range="0,4")
    sde_1, ret_1, stop_1 = random_step_subset_and_return_last(args, Sample(), num_steps=10, seed=42)
    sde_2, ret_2, stop_2 = random_step_subset_and_return_last(args, Sample(), num_steps=10, seed=42)

    assert (sde_1, ret_1, stop_1) == (sde_2, ret_2, stop_2)
    assert len(sde_1) == 2 and len(set(sde_1)) == 2
    assert all(0 <= step < 4 for step in sde_1)
    assert 10 in ret_1
    assert set(sde_1) | {step + 1 for step in sde_1} <= set(ret_1)
    assert stop_1 is None

    with pytest.raises(ValueError, match="requires --diffusion-num-sde-steps > 0"):
        random_step_subset_and_return_last(
            Namespace(diffusion_num_sde_steps=0, diffusion_sde_window_range="0,4"), Sample(), 10, 0
        )
    with pytest.raises(ValueError, match="does not fit in window range"):
        random_step_subset_and_return_last(
            Namespace(diffusion_num_sde_steps=5, diffusion_sde_window_range="0,4"), Sample(), 10, 0
        )


def test_resolve_conversion_selects_art_converter_by_default():
    """Catches ART silently falling back to flow_grpo converter without final_x0."""
    args = Namespace(
        loss_type="art",
        custom_convert_samples_to_train_data_path=None,
        custom_expand_samples_to_train_pairs_path=None,
    )
    conv = resolve_conversion(args)
    assert conv.kind == "pairs" and conv.fn is expand_samples_to_train_pairs


def test_art_flash_sparse_high_noise_guidance_and_loss_parity():
    """Catches broken sparse final_x0 extraction or wrong sigma weighting when the final step is not trained."""
    num_steps = 10
    strat_args = Namespace(diffusion_num_sde_steps=2, diffusion_sde_window_range="0,4")
    trained_steps, returned_steps, _ = random_step_subset_and_return_last(
        strat_args, Sample(), num_steps=num_steps, seed=7
    )
    # Confirm the final denoising step is genuinely absent from the trained subset.
    assert (num_steps - 1) not in trained_steps
    assert num_steps in returned_steps

    v_sigmas = torch.linspace(1.0, 0.0, num_steps + 1)
    a_sigmas = torch.linspace(1.0, 0.0, num_steps + 1) ** 0.5
    gen = torch.Generator().manual_seed(11)
    env = DenoisingEnv(pos_cond_kwargs=CondKwargs(), neg_cond_kwargs=None)
    samples = []
    final_v_x0s, final_a_x0s = [], []
    for idx in range(2):
        v_latents = torch.randn(len(returned_steps), 2, 3, generator=gen)
        a_latents = torch.randn(len(returned_steps), 4, generator=gen)
        final_v_x0s.append(v_latents[-1])
        final_a_x0s.append(a_latents[-1])
        samples.append(
            Sample(
                index=idx,
                prompt="p0",
                rollout_log_probs=torch.zeros(num_steps),
                denoising_env=env,
                dit_trajectory=DiTTrajectory(
                    latents=v_latents,
                    timesteps=v_sigmas * 1000.0,
                    sigmas=v_sigmas,
                    latent_step_indices=torch.tensor(returned_steps),
                ),
                extra_streams={
                    "audio": RolloutStreamData(
                        rollout_log_probs=torch.zeros(num_steps),
                        dit_trajectory=DiTTrajectory(
                            latents=a_latents,
                            timesteps=a_sigmas * 1000.0,
                            sigmas=a_sigmas,
                            latent_step_indices=torch.tensor(returned_steps),
                        ),
                    )
                },
                train_metadata={"sde_step_indices": trained_steps},
            )
        )

    stream_views = build_stream_views(("visual", "audio"), mode="separate", raw_loss_weight="visual=1.0,audio=0.5")
    args = Namespace(
        primary_stream="visual",
        forward_extra_streams=["audio"],
        fsdp_supervised_streams=["visual", "audio"],
        stream_views=stream_views,
        n_samples_per_prompt=2,
        num_steps_per_rollout=1,
        diffusion_art_mask_threshold=1e-5,
        diffusion_art_reference_mse_beta=0.0,
    )
    raw = {"visual": [0.2, 0.8], "audio": [0.9, 0.1]}
    adv = {"visual": [-1.0, 1.0], "audio": [1.0, -1.0]}
    pairs = expand_samples_to_train_pairs(args, samples, adv, raw)["train_data"]
    assert len(pairs) == 4
    assert all("final_x0" in pair and pair["next_sigma"]["visual"] > 0 for pair in pairs)

    ctx = SimpleNamespace(args=args, device=torch.device("cpu"))
    guided = attach_reward_guidance(ctx, pairs)

    expected_v_g = reward_guidance(torch.stack(final_v_x0s), torch.tensor(raw["visual"]), 2)[0]
    expected_a_g = reward_guidance(torch.stack(final_a_x0s), torch.tensor(raw["audio"]), 2)[0]
    torch.testing.assert_close(guided[0]["reward_guidance"]["visual"], expected_v_g)
    torch.testing.assert_close(guided[0]["reward_guidance"]["audio"], expected_a_g)

    # At v == v_old, residual = -G with unit RMS, so loss = sum_step (1.0 * sigma_v + 0.5 * sigma_a) per sample.
    v_pred = torch.randn(4, 2, 3, generator=gen)
    a_pred = torch.randn(4, 4, generator=gen)
    prepared = SimpleNamespace(
        extras={
            "sigmas": {
                "visual": torch.stack([p["sigma"]["visual"] for p in guided]),
                "audio": torch.stack([p["sigma"]["audio"] for p in guided]),
            },
            "next_sigmas": {
                "visual": torch.stack([p["next_sigma"]["visual"] for p in guided]),
                "audio": torch.stack([p["next_sigma"]["audio"] for p in guided]),
            },
        }
    )
    metrics = new_metric_buffer(
        None,
        torch.device("cpu"),
        ["transformer"],
        streams=("visual", "audio"),
        stream_views=stream_views,
        stream_view_metric_keys=ART_STREAM_VIEW_METRIC_KEYS,
    )
    loss = art_loss_formula(
        ctx,
        guided,
        prepared,
        new_pred={"visual": v_pred, "audio": a_pred},
        old_pred=None,
        ref_pred=None,
        metrics=metrics,
        optim_step_idx=0,
        train_output_inputs=[],
        old_log_prob_from_new=True,
    )
    expected_loss = 1.0 * prepared.extras["sigmas"]["visual"].sum() + 0.5 * prepared.extras["sigmas"]["audio"].sum()
    torch.testing.assert_close(loss, expected_loss)


def test_art_converter_rejects_trajectory_missing_final_x0():
    """Catches silent wrongness when a sparse rollout omits the final clean step num_steps."""
    sigmas = torch.linspace(1.0, 0.0, 5)
    sample = Sample(
        index=0,
        prompt="p0",
        rollout_log_probs=torch.zeros(4),
        denoising_env=DenoisingEnv(),
        dit_trajectory=DiTTrajectory(
            latents=torch.randn(2, 2, 3),
            timesteps=sigmas * 1000.0,
            sigmas=sigmas,
            latent_step_indices=torch.tensor([0, 1]),
        ),
        train_metadata={"sde_step_indices": [0]},
    )
    args = Namespace(
        primary_stream="visual",
        forward_extra_streams=[],
        fsdp_supervised_streams=["visual"],
        stream_views=build_stream_views(("visual",)),
    )
    with pytest.raises(ValueError, match="lacks final step 4"):
        expand_samples_to_train_pairs(args, [sample], {"visual": [1.0]}, {"visual": [1.0]})
