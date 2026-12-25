"""Architecture tests for stdlib-only plugin registries, manifests, and arg ownership."""

from __future__ import annotations

import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from miles.utils.metric_buffer import MetricReduce
from miles.plugins.registry import (
    ALGORITHM_REGISTRY,
    MODEL_REGISTRY,
    REWARD_REGISTRY,
    SDE_BACKEND_REGISTRY,
    PluginRegistry,
    all_rollout_patch_appliers,
    validate_plugin_arg_ownership,
)
from miles.plugins import AlgorithmPlugin, ModelFamilyPlugin, RewardPlugin
from miles.streams.groups import StreamGroup
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_builtin_registries_discover_all_plugins():
    assert set(ALGORITHM_REGISTRY.names()) == {
        "art",
        "custom_loss",
        "dmd2",
        "nft",
        "policy_loss",
        "sft_loss",
    }
    assert set(MODEL_REGISTRY.names()) == {
        "cosmos3",
        "h3",
        "krea2",
        "ltx",
        "ltx_av",
        "qwen_image",
        "qwen_image21",
        "sd3",
        "wan2_2",
    }
    assert set(REWARD_REGISTRY.names()) == {
        "audiobox",
        "clap",
        "custom_api",
        "dover",
        "geneval",
        "hps",
        "hpsv3",
        "none",
        "ocr",
        "openai_api",
        "pickscore",
    }
    assert set(SDE_BACKEND_REGISTRY.names()) == {"cps", "sde"}


def test_manifest_discovery_imports_zero_heavy_modules_in_fresh_subprocess():
    code = """
import sys
from miles.plugins.registry import (
    ALGORITHM_REGISTRY,
    MODEL_REGISTRY,
    REWARD_REGISTRY,
    SDE_BACKEND_REGISTRY,
    all_rollout_patch_appliers,
)
assert len(ALGORITHM_REGISTRY) == 6
assert len(MODEL_REGISTRY) == 9
assert len(REWARD_REGISTRY) == 11
assert len(SDE_BACKEND_REGISTRY) == 2
appliers = all_rollout_patch_appliers()
assert set(appliers) == {"ltx", "qwen_image", "qwen_image21", "wan"}
heavy = [m for m in ("torch", "diffusers", "sglang", "triton", "ray") if m in sys.modules]
assert not heavy, f"Heavy modules leaked during manifest discovery: {heavy}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_plugin_registry_rejects_duplicate_names_and_supports_unregister():
    reg: PluginRegistry[str] = PluginRegistry(
        kind="demo",
        subdir="_nonexistent_subdir",
        entry_point_group="miles.diffusion.demo_test_only",
    )
    reg.register("alpha", "a")
    assert reg.get("ALPHA") == "a"
    # Idempotent registration of identical object succeeds.
    reg.register("alpha", "a")
    with pytest.raises(ValueError, match="Duplicate demo plugin name"):
        reg.register("alpha", "b")
    reg.register("alpha", "b", override=True)
    assert reg.get("alpha") == "b"
    reg.unregister("alpha")
    assert reg.maybe_get("alpha") is None


def test_duplicate_rollout_patch_group_raises():
    dup = ModelFamilyPlugin(
        model_family="_dup_patch_test",
        config_cls_path="miles.backends.fsdp_utils.configs.ltx.LTXTrainPipelineConfig",
        rollout_patch_modules={
            "ltx": "miles.backends.sglang_diffusion_utils.monkey_patches.patch_ltx2_disable_av_cross"
        },
    )
    MODEL_REGISTRY.register(dup.model_family, dup)
    try:
        with pytest.raises(ValueError, match="Duplicate rollout patch group 'ltx'"):
            all_rollout_patch_appliers()
    finally:
        MODEL_REGISTRY.unregister(dup.model_family)


def test_validate_plugin_arg_ownership_rejects_inactive_and_allows_active():
    algos = ALGORITHM_REGISTRY.all()
    rewards = REWARD_REGISTRY.all()
    models = MODEL_REGISTRY.all()
    defaults = {
        "diffusion_nft_beta": 1.0,
        "diffusion_art_mask_threshold": 0.5,
        "clap_batch_size": 8,
        "pickscore_batch_size": 8,
    }

    # Active NFT + pickscore passes.
    ok_args = Namespace(
        diffusion_nft_beta=0.5,
        diffusion_art_mask_threshold=0.5,
        clap_batch_size=8,
        pickscore_batch_size=16,
    )
    validate_plugin_arg_ownership(
        ok_args,
        defaults=defaults,
        algorithm_plugins=algos,
        reward_plugins=rewards,
        model_plugins=models,
        active_loss_type="nft",
        active_model_family="wan2_2",
        active_rm_types={"pickscore"},
    )

    # Inactive algorithm flag rejected.
    bad_algo_args = Namespace(
        diffusion_nft_beta=0.5,
        diffusion_art_mask_threshold=0.5,
        clap_batch_size=8,
        pickscore_batch_size=8,
    )
    with pytest.raises(ValueError, match="--diffusion-nft-beta.*owned by algorithm 'nft'"):
        validate_plugin_arg_ownership(
            bad_algo_args,
            defaults=defaults,
            algorithm_plugins=algos,
            reward_plugins=rewards,
            model_plugins=models,
            active_loss_type="policy_loss",
            active_model_family="wan2_2",
            active_rm_types={"pickscore"},
        )

    # Inactive reward flag rejected (even when explicitly set to default!).
    bad_rm_args = Namespace(
        diffusion_nft_beta=1.0,
        diffusion_art_mask_threshold=0.5,
        clap_batch_size=8,
        pickscore_batch_size=8,
    )
    with pytest.raises(ValueError, match="--clap-batch-size.*owned by reward 'clap'"):
        validate_plugin_arg_ownership(
            bad_rm_args,
            defaults=defaults,
            algorithm_plugins=algos,
            reward_plugins=rewards,
            model_plugins=models,
            active_loss_type="policy_loss",
            active_model_family="wan2_2",
            active_rm_types={"pickscore"},
            explicit_dests={"clap_batch_size"},
        )

    # Exempt custom RM skips reward ownership check.
    validate_plugin_arg_ownership(
        bad_rm_args,
        defaults=defaults,
        algorithm_plugins=algos,
        reward_plugins=rewards,
        model_plugins=models,
        active_loss_type="policy_loss",
        active_model_family="wan2_2",
        active_rm_types=set(),
        exempt_rewards=True,
        explicit_dests={"clap_batch_size"},
    )


def test_trainer_configs_and_loss_hooks_delegate_to_algorithm_registry():
    from miles.backends.fsdp_utils.loss_hub import LOSS_HOOKS, LossHooks, get_loss_hooks
    from miles.utils.trainer_config import TrainerConfig, compute_trainer_configs

    dmd2_args = Namespace(
        loss_type="dmd2",
        dmd2_critic_steps_per_rollout=5,
        critic_load="/tmp/critic",
        critic_lr=1e-5,
        load=None,
        save=None,
        global_batch_size=10,
    )
    cfgs = compute_trainer_configs(dmd2_args)
    assert [c.role for c in cfgs] == ["critic", "actor"]
    assert [c.syncs_weights_to_rollout for c in cfgs] == [False, True]
    assert all(isinstance(c, TrainerConfig) for c in cfgs)

    sft_cfgs = compute_trainer_configs(Namespace(loss_type="sft_loss", train_only=True))
    assert len(sft_cfgs) == 1 and sft_cfgs[0].syncs_weights_to_rollout is False
    sft_eval_cfgs = compute_trainer_configs(Namespace(loss_type="sft_loss", train_only=False))
    assert len(sft_eval_cfgs) == 1 and sft_eval_cfgs[0].syncs_weights_to_rollout is True

    nft_hooks = get_loss_hooks(Namespace(loss_type="nft"), "actor")
    assert isinstance(nft_hooks, LossHooks)
    assert nft_hooks.needs_ema_pred is True
    assert nft_hooks.requires_sample_aligned_windows is True

    art_hooks = get_loss_hooks(Namespace(loss_type="art"), "actor")
    assert art_hooks.recompute_old is True
    assert art_hooks.train_input is not None
    assert ("art", "actor") in LOSS_HOOKS


def test_rm_hub_resolve_rm_type_respects_sample_metadata():
    from miles.rollout.rm_hub import _resolve_rm_type
    from miles.utils.types import Sample

    args = Namespace(rm_type="pickscore")
    assert _resolve_rm_type(args, Sample(prompt="p", metadata={"rm_type": "clap"})) == "clap"
    assert _resolve_rm_type(args, Sample(prompt="p", metadata={})) == "pickscore"


def test_new_metric_buffer_expands_algorithm_plugin_schema():
    import torch

    from miles.backends.fsdp_utils.metrics import new_metric_buffer

    groups = (StreamGroup(name="visual", streams=("visual",)), StreamGroup(name="audio", streams=("audio",)))
    buf = new_metric_buffer(
        group=None,
        device=torch.device("cpu"),
        components=("transformer",),
        streams=("visual", "audio"),
        algo_plugin=ALGORITHM_REGISTRY.get("nft"),
        args=SimpleNamespace(primary_stream="visual", forward_extra_streams=["audio"]),
        stream_groups=groups,
    )
    assert "nft_loss" in buf._schema
    assert "nft_loss_visual" in buf._schema
    assert "nft_loss_audio" in buf._schema
    assert "dmd2_grad_abs_mean" not in buf._schema
    assert buf._schema["loss"] is MetricReduce.MEAN


def test_atomic_groups_and_encoder_hub_delegate_to_model_registry():
    from miles.backends.training_utils.weight_update.hf_weight_iterator.atomic_groups import (
        get_hf_atomic_update_groups,
    )
    from miles.rollout.encoder_hub import get_encoder

    assert [g.key for g in get_hf_atomic_update_groups("h3")] == ["qkv_proj"]
    assert [g.key for g in get_hf_atomic_update_groups("qwen_image")] == ["to_added_qkv"]
    assert get_hf_atomic_update_groups("unknown_family") == []
    assert get_encoder("h3", "ref2va").__name__.endswith(".ref2va")
    assert get_encoder("h3", None).__name__.endswith(".t2va")
    assert get_encoder("wan2_2", None).__name__.endswith(".wan2_2")


def test_monkey_patches_and_weighted_mixture_preserve_monkeypatch_isolation(monkeypatch):
    from miles.backends.sglang_diffusion_utils import monkey_patches
    from miles.rollout.rm_hub import weighted_mixture_rm

    # Replacing module dicts isolates test monkeypatches cleanly.
    monkeypatch.setattr(monkey_patches, "_ROLLOUT_PATCH_APPLIERS", {"only_test": lambda: None})
    monkey_patches.validate_rollout_patch_groups(["only_test"])
    with pytest.raises(ValueError, match="Unknown rollout patch group"):
        monkey_patches.validate_rollout_patch_groups(["ltx"])

    monkeypatch.setattr(weighted_mixture_rm, "_REWARDS", {"only_rm": lambda a, s: [1.0]})
    assert weighted_mixture_rm.parse_weights("only_rm=1.0") == [("only_rm", 1.0)]
    with pytest.raises(ValueError, match="unknown reward 'pickscore'"):
        weighted_mixture_rm.parse_weights("pickscore=1.0")
