"""RAM noise-level draw, pair expansion and loss, against the reference code's formulas.

    rollout sample --> K pairs (one shared x0, K drawn noise levels) --NFT prepare--> x_t, noise --> RAM loss
    unshifted level s with density 2 s, warped to t = shift s / (1 + (shift - 1) s)
    target = v_ref + c A ((noise - x0) - v_old), loss = mean((v_new - target)^2) per pair, summed over the pairs
    seed + sample index --> repeatable per-sample noise levels
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.backends.fsdp_utils.loss_hub import get_loss_hooks
from miles.backends.fsdp_utils.loss_hub.ram import ram_loss_formula
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext
from miles.ray.data_conversion_hub.ram import draw_sigmas, expand_samples_to_train_pairs
from miles.utils.types import Sample

LATENT_SHAPE = (4, 8, 8)


def _args(**overrides):
    base = dict(
        loss_type="ram",
        primary_stream="visual",
        seed=42,
        fsdp_flow_shift={"visual": 3.0},
        diffusion_ram_num_targets=8,
        diffusion_ram_reward_multiplier=100.0,
    )
    return Namespace(**{**base, **overrides})


def _sample(index, final_latent=None):
    final_latent = torch.randn(LATENT_SHAPE) if final_latent is None else final_latent
    trajectory = SimpleNamespace(latents=final_latent[None], latent_step_indices=torch.tensor([10]), sigmas=None)
    denoising_env = SimpleNamespace(pos_cond_kwargs=None, neg_cond_kwargs=None)
    return Sample(index=index, prompt="a", dit_trajectory=trajectory, denoising_env=denoising_env)


def _reference_loss(velocity, latent, noise, base_v, old_v, advantages, reward_multiplier, num_targets):
    """``compute_loss`` of AndreasBergmeister/ram@9b7002fb scripts/training_sd3.py, given the three velocities."""
    reward_direction = noise - latent
    scaled_adv = reward_multiplier * advantages.view(-1, 1, 1, 1)
    target_velocity = scaled_adv * (reward_direction - old_v) + base_v
    per_sample = ((velocity - target_velocity.detach()) ** 2).mean(dim=tuple(range(1, velocity.ndim)))
    return per_sample.view(-1, num_targets).mean(dim=1).mean()


def _run_formula(prepared, new_pred, old_pred, ref_pred, **args):
    emitted = {}
    metrics = SimpleNamespace(emit_mean=lambda key, *, total, count: emitted.update({key: float(total) / count}))
    loss = ram_loss_formula(
        SimpleNamespace(args=_args(**args)),
        [{}] * len(new_pred),
        prepared,
        new_pred={"visual": new_pred},
        old_pred={"visual": old_pred},
        ref_pred={"visual": ref_pred},
        metrics=metrics,
        optim_step_idx=0,
        train_output_inputs=[],
    )
    return loss, emitted


@pytest.mark.parametrize("reward_multiplier", [100.0, 1000.0])
def test_loss_and_gradient_match_the_reference(reward_multiplier):
    generator = torch.Generator().manual_seed(0)
    num_samples, num_targets = 3, 4
    x0, noise, velocity, old, ref = torch.randn(5, num_samples * num_targets, *LATENT_SHAPE, generator=generator)
    # 7: past --diffusion-adv-clip-max, which RAM does not apply
    advantage = torch.tensor([7.0, -0.3, 1.2]).repeat_interleave(num_targets)
    prepared = SimpleNamespace(extras={"x0": x0, "noise": noise}, advantage=advantage)
    ours, theirs = velocity.clone().requires_grad_(), velocity.clone().requires_grad_()

    loss_sum, metrics = _run_formula(prepared, ours, old, ref, diffusion_ram_reward_multiplier=reward_multiplier)
    # the actor divides a step's summed loss by its pair count
    loss = loss_sum / len(velocity)
    reference = _reference_loss(theirs, x0, noise, ref, old, advantage, reward_multiplier, num_targets)
    loss.backward()
    reference.backward()

    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(ours.grad, theirs.grad)
    assert metrics["loss"] == pytest.approx(float(reference))
    assert metrics["ram_ref_gap_sq_mean"] == pytest.approx(float((velocity - ref).square().mean()))


def test_zero_advantage_regresses_onto_the_reference_model():
    x0, noise, old, ref = torch.randn(4, 2, *LATENT_SHAPE)
    prepared = SimpleNamespace(extras={"x0": x0, "noise": noise}, advantage=torch.zeros(2))

    loss, metrics = _run_formula(prepared, ref, old, ref)

    assert float(loss) == 0.0
    assert metrics["ram_target_sq_mean"] == pytest.approx(float(ref.square().mean()))


def test_sigmas_follow_the_reference_sampler():
    """The reference draws grid point i of n = 1000 with weight ``1 - i / n`` and reads it through the shift."""
    num_draws, shift = 200_000, 3.0
    sigmas = draw_sigmas(num_draws, shift, torch.Generator().manual_seed(0))
    grid = 1.0 - torch.arange(1000) / 1000
    indices = torch.multinomial(grid, num_draws, replacement=True, generator=torch.Generator().manual_seed(1))
    reference = shift * grid[indices] / (1.0 + (shift - 1.0) * grid[indices])

    quantiles = torch.tensor([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    torch.testing.assert_close(sigmas.quantile(quantiles), reference.quantile(quantiles), atol=5e-3, rtol=0)
    assert 0.0 <= sigmas.min() and sigmas.max() <= 1.0


def test_convert_expands_each_sample_to_its_own_noise_levels():
    samples = [_sample(5), _sample(6)]

    pairs = expand_samples_to_train_pairs(_args(), samples, [-1.0, 1.0], [0.2, 0.4])["train_data"]

    assert [pair["sample_index"] for pair in pairs] == [5] * 8 + [6] * 8
    assert [pair["advantage"] for pair in pairs] == [-1.0] * 8 + [1.0] * 8
    assert [pair["raw_reward"] for pair in pairs] == [0.2] * 8 + [0.4] * 8
    # one tensor object per sample, so a sample's x0 crosses Ray once
    assert len({id(pair["x0"]) for pair in pairs}) == 2
    assert len({pair["timestep"] for pair in pairs}) == 16


def test_noise_levels_depend_on_the_sample_and_the_seed_alone():
    def timesteps(samples, **args):
        pairs = expand_samples_to_train_pairs(_args(**args), samples, [0.0] * len(samples), [0.0] * len(samples))
        return [pair["timestep"] for pair in pairs["train_data"] if pair["sample_index"] == 6]

    drawn = timesteps([_sample(5), _sample(6)])
    assert timesteps([_sample(6)]) == drawn
    assert timesteps([_sample(6)], seed=43) != drawn


def test_pair_noise_levels_are_warped_by_the_flow_shift():
    def timesteps(shift):
        pairs = expand_samples_to_train_pairs(_args(fsdp_flow_shift={"visual": shift}), [_sample(0)], [0.0], [0.0])
        return torch.tensor([pair["timestep"] for pair in pairs["train_data"]])

    unshifted = timesteps(1.0)
    assert 0.0 <= unshifted.min() and unshifted.max() <= 1.0
    torch.testing.assert_close(timesteps(3.0), 3.0 * unshifted / (1.0 + 2.0 * unshifted))


class _StubConfig:
    num_train_timesteps = 1000
    process_sigma_as_timesteps_input = TrainPipelineConfig.process_sigma_as_timesteps_input

    def prepare_cond_kwargs(self, cond, device):
        return {}

    def collate_cond_for_sample_batch(self, per_sample_cond_kwargs, device, pad_to_len=None):
        return {}


def test_a_policy_that_predicts_the_samples_own_velocity_has_nothing_to_learn():
    """Through the real conversion and prepare hook: with v_ref = v_old = noise - x0 the target is that velocity,
    whatever the advantage, so the formula must see the noise that made x_t."""
    args = _args()
    pairs = expand_samples_to_train_pairs(args, [_sample(0), _sample(1)], [2.0, -2.0], [1.0, 0.0])["train_data"]
    ctx = DiffusionLossContext(
        models={"transformer": torch.nn.Identity()},
        train_pipeline_config=_StubConfig(),
        sde_backends={},
        args=args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
    )

    prepared = get_loss_hooks(args, "actor").prepare(ctx, pairs, microbatch_id=0, optim_step_idx=0).actor

    pair_sigmas = torch.tensor([pair["timestep"] for pair in pairs])
    torch.testing.assert_close(prepared.timesteps_for_model["visual"], 1000 * pair_sigmas)
    t = prepared.timesteps["visual"].view(-1, 1, 1, 1)
    sample_velocity = (prepared.latents["visual"] - prepared.extras["x0"]) / t
    loss, _ = _run_formula(prepared, sample_velocity, sample_velocity, sample_velocity)
    assert float(loss) == pytest.approx(0.0, abs=1e-3)
