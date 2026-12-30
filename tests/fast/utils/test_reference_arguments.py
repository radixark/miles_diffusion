"""Model roles are independent of the actor's full-parameter or LoRA training mode.

    actor: full / LoRA ---> ref: base / base + LoRA, teacher: base / base + LoRA
    actor: LoRA        ---> lora_base: reuse actor with its adapter disabled
    teacher            ---> run by the trunk when a prepare hook asks for it; nothing in args says which will
    teacher: LoRA base ---> the group that runs the teacher trains LoRA over --teacher-load, its base left as loaded
    actor LoRA enabled --> adapter config --> checkpoint A/B support + uniform IPC scaling + CLI r/alpha match
    adapter paths      ---> one plain PEFT directory per component, in order; any other count is rejected

Validation rejects incomplete role sources and unused options without changing args.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=["fsdp"])

from argparse import Namespace

import pytest
from peft import LoraConfig

from miles.utils.arguments import (
    validate_actor_lora_adapter,
    validate_reference_model_args,
    validate_teacher_from_lora_base_args,
)


def _args(**overrides):
    values = dict(
        ref_mode="none",
        ref_load=None,
        teacher_load=None,
        lora_adapter_paths=None,
        lora_ipc_weight_sync=False,
        colocate=True,
        train_only=False,
        lora_rank=2,
        lora_alpha=4,
        update_weight_target_modules=["transformer", "transformer_2"],
        ref_lora_adapter_paths=None,
        teacher_lora_adapter_paths=None,
        ref_cpu_offload=False,
        teacher_cpu_offload=False,
        use_lora=False,
        use_ema=False,
        sglang_tp_size=1,
        sglang_sp_degree=None,
        sglang_enable_cfg_parallel=False,
        loss_type="policy_loss",
        diffusion_kl_beta={None: 0.0},
        custom_prepare_train_batch_path=None,
        custom_loss_function_path=None,
        custom_train_output_function_path=None,
        rollout_denoise_backend="engine",
    )
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize("use_lora", [False, True])
@pytest.mark.parametrize("role_has_adapter", [False, True])
def test_frozen_models_do_not_inherit_actor_training_mode(use_lora, role_has_adapter):
    args = _args(
        use_lora=use_lora,
        lora_adapter_paths=["actor-high", "actor-low"] if use_lora else None,
        ref_mode="ref",
        ref_load="reference-base",
        teacher_load="teacher-base",
        ref_lora_adapter_paths=["reference-high", "reference-low"] if role_has_adapter else None,
        teacher_lora_adapter_paths=["teacher-high", "teacher-low"] if role_has_adapter else None,
        ref_cpu_offload=True,
        teacher_cpu_offload=True,
    )
    original = vars(args).copy()
    validate_reference_model_args(args)
    assert vars(args) == original


def test_lora_base_needs_no_separate_reference_checkpoint():
    args = _args(use_lora=True, lora_adapter_paths=["actor-high", "actor-low"], ref_mode="lora_base")
    validate_reference_model_args(args)
    assert args.ref_load is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ref_mode": "ref"}, "--ref-mode ref requires --ref-load"),
        ({"ref_load": "reference"}, "--ref-load requires --ref-mode ref"),
        ({"ref_lora_adapter_paths": ["high", "low"]}, "--ref-lora-adapter-path requires --ref-load"),
        ({"teacher_lora_adapter_paths": ["high", "low"]}, "--teacher-lora-adapter-path requires --teacher-load"),
        # two components, one adapter --> the adapter/component pairing is ambiguous
        (
            {"ref_mode": "ref", "ref_load": "reference", "ref_lora_adapter_paths": ["only-one"]},
            "needs one adapter per",
        ),
        ({"ref_cpu_offload": True}, "--ref-cpu-offload requires --ref-load"),
        ({"teacher_cpu_offload": True}, "--teacher-cpu-offload requires --teacher-load"),
        ({"ref_mode": "lora_base"}, "--ref-mode lora_base requires --use-lora"),
    ],
)
def test_incomplete_model_roles_are_rejected(overrides, message):
    args = _args(**overrides)
    original = vars(args).copy()
    with pytest.raises(ValueError, match=message):
        validate_reference_model_args(args)
    assert vars(args) == original


def _lora_base_teacher_args(**overrides):
    values = dict(
        teacher_from_lora_base=True,
        loss_type="custom_loss",
        hf_checkpoint="teacher",
        teacher_load="teacher",
        use_lora=True,
        lora_init_weights="gaussian",
        lora_adapter_paths=None,
        teacher_lora_adapter_paths=None,
        teacher_cpu_offload=False,
    )
    values.update(overrides)
    return Namespace(**values)


# The critic group runs the teacher; the actor group, which trains the student, never does.
_DMD2 = dict(
    loss_type="dmd2",
    hf_checkpoint="student",
    critic_load="teacher",
    lr=2e-6,
    critic_lr=8e-6,
    load=None,
    save=None,
    num_steps_per_rollout=1,
    dmd2_critic_steps_per_rollout=5,
    global_batch_size=40,
    use_ema=True,
)


@pytest.mark.parametrize(
    "overrides", [{}, _DMD2, {"lora_init_weights": "kaiming-uniform"}], ids=["custom", "dmd2", "init"]
)
def test_a_teacher_that_is_the_trained_lora_base_passes_unchanged(overrides):
    args = _lora_base_teacher_args(**overrides)
    original = vars(args).copy()
    validate_teacher_from_lora_base_args(args)
    assert vars(args) == original


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"teacher_load": None}, "requires --teacher-load"),
        ({"use_lora": False}, "requires --use-lora"),
        ({"teacher_lora_adapter_paths": ["high", "low"]}, "drop --teacher-lora-adapter-path"),
        ({"teacher_cpu_offload": True}, "drop --teacher-cpu-offload"),
        # PiSSA moves the principal components of the base weights into the adapters
        ({"lora_init_weights": "pissa"}, "leaves the base weights as loaded"),
        ({"lora_init_weights": "olora"}, "leaves the base weights as loaded"),
        ({"hf_checkpoint": "student"}, "the actor group trains LoRA over student, not over --teacher-load teacher"),
        (
            {**_DMD2, "critic_load": "critic-init"},
            "the critic group trains LoRA over critic-init, not over --teacher-load teacher",
        ),
    ],
)
def test_a_teacher_that_is_not_the_trained_lora_base_is_rejected(overrides, message):
    args = _lora_base_teacher_args(**overrides)
    original = vars(args).copy()
    with pytest.raises(ValueError, match=message):
        validate_teacher_from_lora_base_args(args)
    assert vars(args) == original


@pytest.mark.parametrize(
    ("adapter_options", "message"),
    [
        ({"init_lora_weights": "gaussian"}, None),
        ({"init_lora_weights": True}, None),
        # PEFT runs a saved adapter's init again as it loads it, on the base weights
        ({"init_lora_weights": "pissa"}, "init_lora_weights='pissa'"),
        ({"layer_replication": [(0, 2), (1, 3)]}, "layer_replication=.+0, 2"),
    ],
)
def test_a_lora_base_teacher_reads_the_init_of_a_loaded_adapter(tmp_path, adapter_options, message):
    """--lora-init-weights builds no adapter when one is loaded, so the saved config is what tells."""
    LoraConfig(r=2, lora_alpha=4, target_modules=["proj"], **adapter_options).save_pretrained(tmp_path)
    args = _lora_base_teacher_args(lora_adapter_paths=[str(tmp_path)], lora_init_weights="pissa")
    if message is None:
        validate_teacher_from_lora_base_args(args)
        return
    with pytest.raises(ValueError, match=message):
        validate_teacher_from_lora_base_args(args)


def test_loaded_adapter_matching_actor_cli_passes_without_changing_args(tmp_path):
    # adapter r=2 alpha=4 == --lora-rank 2 --lora-alpha 4 -> accepted, args untouched
    adapter_paths = [str(tmp_path / "high"), str(tmp_path / "low")]
    for adapter_path in adapter_paths:
        LoraConfig(r=2, lora_alpha=4, target_modules=["proj"]).save_pretrained(adapter_path)
    args = _args(use_lora=True, lora_adapter_paths=adapter_paths, lora_ipc_weight_sync=True)
    original = vars(args).copy()
    validate_actor_lora_adapter(args)
    assert vars(args) == original


@pytest.mark.parametrize("cli", [{"lora_rank": 64}, {"lora_alpha": 64}])
def test_loaded_adapter_rejects_mismatched_actor_cli(tmp_path, cli):
    # adapter r=2 alpha=4 vs CLI 64 -> rejected instead of silently ignoring the CLI values
    LoraConfig(r=2, lora_alpha=4, target_modules=["proj"]).save_pretrained(tmp_path)
    args = _args(
        use_lora=True, lora_adapter_paths=[str(tmp_path)], update_weight_target_modules=["transformer"], **cli
    )
    with pytest.raises(ValueError, match="set --lora-rank 2 --lora-alpha 4"):
        validate_actor_lora_adapter(args)


def test_actor_adapter_count_must_match_the_components():
    # components [transformer, transformer_2], one adapter --> rejected before any config is read
    args = _args(use_lora=True, lora_adapter_paths=["unread-adapter-checkpoint"])
    with pytest.raises(ValueError, match="--lora-adapter-path needs one adapter per"):
        validate_actor_lora_adapter(args)


def test_actor_adapter_requires_lora_training_before_loading_config():
    args = _args(lora_adapter_paths=["unread-adapter-checkpoint"])
    with pytest.raises(ValueError, match="--lora-adapter-path requires --use-lora"):
        validate_actor_lora_adapter(args)


@pytest.mark.parametrize(
    ("config_options", "ipc", "colocate", "message"),
    [
        ({"use_dora": True}, False, True, "must contain only LoRA A/B matrices"),
        ({"use_rslora": True}, True, True, "requires uniform standard LoRA"),
        ({"use_rslora": True}, False, False, "requires uniform standard LoRA"),  # adapters over NCCL
    ],
)
def test_loaded_adapter_rejects_unsupported_export_state(tmp_path, config_options, ipc, colocate, message):
    LoraConfig(r=2, lora_alpha=4, target_modules=["proj"], **config_options).save_pretrained(tmp_path)
    args = _args(
        use_lora=True,
        lora_adapter_paths=[str(tmp_path)],
        lora_ipc_weight_sync=ipc,
        colocate=colocate,
        update_weight_target_modules=["transformer"],
    )
    with pytest.raises(ValueError, match=message):
        validate_actor_lora_adapter(args)


def test_layer_specific_scaling_is_allowed_without_ipc(tmp_path):
    LoraConfig(
        r=2, lora_alpha=4, use_rslora=True, rank_pattern={"proj": 4}, alpha_pattern={"proj": 8}
    ).save_pretrained(tmp_path)
    validate_actor_lora_adapter(
        _args(use_lora=True, lora_adapter_paths=[str(tmp_path)], update_weight_target_modules=["transformer"])
    )
