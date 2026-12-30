"""
FLUX.3 image config validation and native attention backend selection.

CFG off needs the rollout patch group: unpatched, the engine runs the CFG pair even at a scale of 1 and mixes
``uncond + 1 * (cond - uncond)``, while the trainer runs the conditional branch alone. The true CFG scale, when set,
is the one checked.

Attention selection shares ``models/native/attention.py`` with H3: ``native`` (SDPA) runs on CPU or any GPU without
requiring ``flash_attn_interface``, and ``_flash_3`` / ``_flash_4`` bind the installed flash package dynamically so
deterministic-mode patching takes effect.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from miles.backends.fsdp_utils.configs.flux3_image import Flux3ImageTrainPipelineConfig
from miles.backends.fsdp_utils.model_backend import MilesModelBackend
from miles.backends.fsdp_utils.models.diffusers.installed_flash_attn import INSTALLED_FLASH_ATTN
from miles.backends.fsdp_utils.models.native.flux3_image.modeling import Flux3ImageTransformer


def _args(
    guidance_scale,
    true_cfg_scale=None,
    patch_groups=(),
    micro_batch_size=1,
    rollout_microgroup_size=1,
    loss_type="policy_loss",
    rollout_denoise_backend="engine",
):
    return SimpleNamespace(
        rollout_microgroup_size=rollout_microgroup_size,
        micro_batch_size=micro_batch_size,
        loss_type=loss_type,
        diffusion_guidance_scale=guidance_scale,
        diffusion_true_cfg_scale=true_cfg_scale,
        rollout_patch_groups=list(patch_groups),
        rollout_denoise_backend=rollout_denoise_backend,
    )


def _tiny_flux3_dit() -> Flux3ImageTransformer:
    return Flux3ImageTransformer(
        hidden_size=16,
        num_heads=2,
        depth=1,
        depth_single_blocks=1,
        mlp_ratio=2.0,
        axes_dim=(2, 2, 2, 2),
        theta=10000,
        image_channels=4,
        context_in_dim=8,
    )


def test_micro_batch_size_must_be_one_and_microgroup_above_one_is_allowed():
    with pytest.raises(ValueError, match="--micro-batch-size 1"):
        Flux3ImageTrainPipelineConfig.validate_args(_args(3.5, micro_batch_size=2))
    Flux3ImageTrainPipelineConfig.validate_args(_args(3.5, rollout_microgroup_size=4))
    assert Flux3ImageTrainPipelineConfig.resolution_granularity == 16


@pytest.mark.parametrize(
    "args",
    [
        _args(1.0),
        _args(3.5, true_cfg_scale=1.0),
    ],
)
def test_cfg_off_without_the_patch_group_is_rejected(args):
    with pytest.raises(ValueError, match="--rollout-patch-group flux3_image"):
        Flux3ImageTrainPipelineConfig.validate_args(args)


@pytest.mark.parametrize(
    "args",
    [
        _args(1.0, patch_groups=["flux3_image"]),
        _args(3.5),
        _args(1.0, true_cfg_scale=3.5),
        _args(1.0, loss_type="sft_loss"),
    ],
)
def test_cfg_on_patched_cfg_off_or_sft_is_accepted(args):
    Flux3ImageTrainPipelineConfig.validate_args(args)


def test_native_attention_backend_switches_and_runs_cpu_sdpa(monkeypatch):
    backend = MilesModelBackend(Flux3ImageTrainPipelineConfig())
    model = _tiny_flux3_dit()

    # native SDPA runs cleanly on CPU without flash_attn_interface installed.
    backend.set_attention_backend(model, "native")
    out = model(
        image=torch.randn(1, 4, 4),
        sigmas=torch.tensor([0.5]),
        encoder_hidden_states=torch.randn(1, 3, 8),
        flux3_txt_4d_rope_pos_ids=torch.zeros(1, 3, 4),
        flux3_img_4d_rope_pos_ids=torch.zeros(1, 4, 4),
    )
    assert out.shape == (1, 4, 4)

    # Installed flash backends look up package.flash_attn_func per call and unwrap FA4's (out, lse) tuple.
    for attn_backend, (module_name, _) in INSTALLED_FLASH_ATTN.items():
        calls = []
        fake_mod = ModuleType(module_name)

        def _fake_flash_attn(*, q, k, v, _calls=calls, _backend=attn_backend):
            _calls.append(_backend)
            return v, None

        fake_mod.flash_attn_func = _fake_flash_attn
        monkeypatch.setitem(sys.modules, module_name, fake_mod)
        backend.set_attention_backend(model, attn_backend)
        out = model(
            image=torch.randn(1, 4, 4),
            sigmas=torch.tensor([0.5]),
            encoder_hidden_states=torch.randn(1, 3, 8),
            flux3_txt_4d_rope_pos_ids=torch.zeros(1, 3, 4),
            flux3_img_4d_rope_pos_ids=torch.zeros(1, 4, 4),
        )
        assert out.shape == (1, 4, 4)
        assert len(calls) == 3  # 1 image mode block + 1 text mode block + 1 joint block

    with pytest.raises(ValueError, match="not supported"):
        backend.set_attention_backend(model, "bogus")
