"""DRaFT-LV end to end on a linear DiT, decoder and reward, where the reward's gradient is known in closed form.

    rollout x0 --n pairs--> x_sigma = (1 - sigma) x0 + sigma eps --> v = cfg(v_cond, sg(v_uncond))
    x0_hat = x_sigma - sigma v --decode--> image --> reward,   loss = -sum of rewards
    d loss / d v_cond = sigma * guidance * d reward / d x0_hat;   nothing reaches v_uncond
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from diffusers import AutoencoderKL

from miles.backends.fsdp_utils.configs.sd3 import SD3TrainPipelineConfig
from miles.backends.fsdp_utils.loss_hub import draft, get_loss_hooks
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext
from miles.ray.data_conversion_hub.draft import expand_samples_to_train_pairs
from miles.utils.types import CondKwargs, Sample

LATENT_SHAPE = (4, 8, 8)
SIGMA = 0.12


def _args(**overrides):
    base = dict(
        loss_type="draft",
        seed=42,
        diffusion_draft_reward="pickscore",
        diffusion_draft_sigma=SIGMA,
        diffusion_draft_num_noises=2,
        diffusion_guidance_scale=3.5,
        diffusion_true_cfg_scale=None,
    )
    return Namespace(**{**base, **overrides})


def _cond(value):
    return CondKwargs(encoder_hidden_states=[torch.full((1, 2, 3), value)], pooled_projections=[torch.zeros(1, 3)])


def _sample(index, *, negative=True):
    trajectory = SimpleNamespace(
        latents=torch.randn(1, *LATENT_SHAPE), latent_step_indices=torch.tensor([10]), sigmas=torch.linspace(1, 0, 11)
    )
    value = index + 1.0
    env = SimpleNamespace(pos_cond_kwargs=_cond(value), neg_cond_kwargs=_cond(-value) if negative else None)
    return Sample(index=index, prompt=f"prompt {index}", dit_trajectory=trajectory, denoising_env=env)


class _LinearDecoderConfig(SD3TrainPipelineConfig):
    """SD3's conds, timesteps and CFG; the decoder only scales the latents."""

    def decode_latents(self, vae, latents):
        return 3.0 * latents


class _LinearReward(torch.nn.Module):
    """Prompt i's reward is ``(i + 1)`` times the image's sum."""

    def forward(self, prompts, images):
        weights = torch.tensor([float(prompt.split()[-1]) + 1 for prompt in prompts])
        return weights * images.flatten(1).sum(dim=1)


def _context(args, config=None, loss_models=None, **fields):
    return DiffusionLossContext(
        models={"transformer": torch.nn.Identity()},
        train_pipeline_config=config or _LinearDecoderConfig(),
        sde_backends={},
        args=args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
        loss_models=loss_models or {"vae": torch.nn.Identity(), "reward": _LinearReward()},
        **fields,
    )


def _formula(ctx, pairs, prepared, new_pred, negative_pred=None):
    emitted = {}
    metrics = SimpleNamespace(emit_mean=lambda key, *, total, count: emitted.update({key: float(total) / count}))
    loss = get_loss_hooks(ctx.args, "actor").formula(
        ctx,
        pairs,
        prepared,
        new_pred={"visual": new_pred},
        old_pred=None,
        ref_pred=None,
        actor_forward_pred=None if negative_pred is None else {"visual": negative_pred},
        metrics=metrics,
        optim_step_idx=0,
        train_output_inputs=[],
    )
    return loss, emitted


def _prepare(ctx, pairs, microbatch_id=0):
    return get_loss_hooks(ctx.args, "actor").prepare(ctx, pairs, microbatch_id=microbatch_id, optim_step_idx=0)


def _pairs(args, samples):
    return expand_samples_to_train_pairs(args, samples, [0.0] * len(samples), [0.5] * len(samples))["train_data"]


def test_each_sample_gives_its_noisy_copies_at_the_flag_sigma():
    pairs = _pairs(_args(diffusion_draft_num_noises=3), [_sample(5), _sample(6)])

    assert [pair["sample_index"] for pair in pairs] == [5] * 3 + [6] * 3
    assert {pair["timestep"] for pair in pairs} == {SIGMA}
    # one tensor object per sample, so a sample's x0 crosses Ray once
    assert len({id(pair["x0"]) for pair in pairs}) == 2


def test_copies_of_one_image_get_their_own_noise():
    args = _args()
    ctx = _context(args)
    pairs = _pairs(args, [_sample(0)])

    first, second = _prepare(ctx, pairs).actor.latents["visual"]
    noise = (torch.stack([first, second]) - (1 - SIGMA) * pairs[0]["x0"]) / SIGMA

    assert not torch.equal(noise[0], noise[1])
    # unit noise of 256 elements each
    assert 0.8 < noise.std() < 1.2
    for other in (
        _prepare(ctx, pairs, microbatch_id=1),
        _prepare(_context(args, dp_rank=1), pairs),
        _prepare(_context(args, rollout_id=1), pairs),
    ):
        assert not torch.equal(other.actor.latents["visual"][0], first)


def test_the_negative_branch_is_the_no_grad_stage_on_the_same_input():
    args = _args()
    pairs = _pairs(args, [_sample(0), _sample(1)])

    prepared = _prepare(_context(args), pairs)

    actor, negative = prepared.actor, prepared.actor_forward
    assert not actor.use_cfg and not negative.use_cfg
    assert negative.latents["visual"] is actor.latents["visual"]
    torch.testing.assert_close(negative.timesteps_for_model["visual"], torch.full((4,), 1000 * SIGMA))
    # two copies of each sample, in the order of the pairs
    assert actor.pos_cond["encoder_hidden_states"][:, 0, 0].tolist() == [1.0, 1.0, 2.0, 2.0]
    assert negative.pos_cond["encoder_hidden_states"][:, 0, 0].tolist() == [-1.0, -1.0, -2.0, -2.0]


@pytest.mark.parametrize(
    "guidance", [dict(diffusion_guidance_scale=1.0), dict(diffusion_guidance_scale=4.0, diffusion_true_cfg_scale=1.0)]
)
def test_an_unguided_rollout_trains_one_branch(guidance):
    args = _args(**guidance)
    assert _prepare(_context(args), _pairs(args, [_sample(0, negative=False)])).actor_forward is None


def test_a_guided_rollout_without_a_negative_cond_is_rejected():
    args = _args()
    with pytest.raises(ValueError, match="negative cond"):
        _prepare(_context(args), _pairs(args, [_sample(0, negative=False)]))


@pytest.mark.parametrize("guidance_scale", [1.0, 3.5])
def test_loss_and_gradient_match_the_closed_form(guidance_scale):
    args = _args(diffusion_guidance_scale=guidance_scale)
    ctx = _context(args)
    pairs = _pairs(args, [_sample(0), _sample(1)])
    prepared = _prepare(ctx, pairs).actor
    positive, negative = torch.randn(2, 4, *LATENT_SHAPE)
    positive.requires_grad_()
    negative.requires_grad_()

    loss, metrics = _formula(ctx, pairs, prepared, positive, negative if guidance_scale > 1 else None)
    loss.backward()

    velocity = negative + guidance_scale * (positive - negative) if guidance_scale > 1 else positive
    x0_hat = prepared.latents["visual"] - SIGMA * velocity
    prompt_weights = torch.tensor([1.0, 1.0, 2.0, 2.0])
    rewards = prompt_weights * 3 * x0_hat.flatten(1).sum(dim=1)
    torch.testing.assert_close(loss, -rewards.sum())
    assert metrics["draft_reward"] == pytest.approx(float(rewards.detach().mean()), rel=1e-4)
    assert metrics["loss"] == pytest.approx(-metrics["draft_reward"])
    # d(-reward)/dv_cond = sigma * guidance * 3 * prompt weight
    expected = SIGMA * guidance_scale * 3 * prompt_weights.view(-1, 1, 1, 1).expand_as(positive)
    torch.testing.assert_close(positive.grad, expected)


def test_the_true_velocity_recovers_the_rollout_image():
    """x_sigma - sigma (eps - x0) = x0: the reward sees the rollout's own image when the model predicts it."""
    args = _args(diffusion_guidance_scale=1.0)
    seen = []

    class Reward(torch.nn.Module):
        def forward(self, prompts, images):
            seen.append((prompts, images))
            return images.flatten(1).sum(dim=1)

    ctx = _context(args, loss_models={"vae": torch.nn.Identity(), "reward": Reward()})
    pairs = _pairs(args, [_sample(0), _sample(1)])
    prepared = _prepare(ctx, pairs).actor
    x0 = torch.stack([pair["x0"] for pair in pairs])

    _formula(ctx, pairs, prepared, (prepared.latents["visual"] - x0) / SIGMA)

    ((prompts, images),) = seen
    assert prompts == ["prompt 0", "prompt 0", "prompt 1", "prompt 1"]
    torch.testing.assert_close(images, 3 * x0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sd3_decodes_like_the_diffusers_pipeline(dtype):
    torch.manual_seed(0)
    vae = AutoencoderKL(block_out_channels=(8,), norm_num_groups=2, scaling_factor=1.5305, shift_factor=0.0609)
    vae.requires_grad_(False).to(dtype)
    latents = torch.randn(2, *LATENT_SHAPE, requires_grad=True)

    images = SD3TrainPipelineConfig().decode_latents(vae, latents)

    # StableDiffusion3Pipeline's decode, then VaeImageProcessor's denormalize
    decoded = vae.decode((latents / 1.5305 + 0.0609).to(dtype), return_dict=False)[0].float()
    torch.testing.assert_close(images, (decoded * 0.5 + 0.5).clamp(0, 1))
    images.sum().backward()
    assert latents.grad.abs().sum() > 0


@pytest.mark.parametrize("reward", ["pickscore", "hps"])
def test_the_reward_model_is_loaded_from_the_rollout_rewards_paths(monkeypatch, reward):
    from miles.rollout.rm_hub import hps, pickscore

    calls = {}
    monkeypatch.setattr(pickscore, "DifferentiablePickScore", lambda **kwargs: calls.update(pickscore=kwargs))
    monkeypatch.setattr(hps, "DifferentiableHPS", lambda **kwargs: calls.update(hps=kwargs))
    config = SimpleNamespace(load_vae=lambda path, dtype: calls.update(vae=(path, dtype)))
    args = _args(
        diffusion_draft_reward=reward,
        hf_checkpoint="checkpoint",
        pickscore_processor_path="processor",
        pickscore_model_path="model",
        hps_version="v2.0",
        hps_checkpoint_path=None,
    )

    assert set(draft.load_draft_models(args, config)) == {"vae", "reward"}

    expected = {
        "pickscore": dict(processor_path="processor", model_path="model"),
        "hps": dict(hps_version="v2.0", checkpoint_path=None),
    }
    assert calls.pop("vae") == ("checkpoint", torch.bfloat16)
    assert calls == {reward: expected[reward]}
