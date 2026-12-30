"""Native LoRA (lora_implementation = "native" on the family's TrainPipelineConfig) and the flags it cannot serve.

    colocated, merged sync                         --> accepted, also with frozen parameters in the forward dtype
    a rollout that merges lora_A/lora_B itself     --> ValueError
    a PEFT adapter for the actor, reference, teacher --> ValueError
    split experts whose expert_fsdp does not divide the rank --> ValueError
    an init that is not gaussian / kaiming-uniform --> ValueError
    a merged forward under PEFT, or without gradient checkpointing --> ValueError
    PEFT                                           --> none of these checks
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.utils.arguments import validate_frozen_params_in_forward_dtype_args, validate_native_lora_args


def make_args(**overrides):
    args = dict(
        use_lora=True,
        lora_implementation="native",
        train_only=False,
        colocate=True,
        lora_ipc_weight_sync=False,
        lora_adapter_paths=None,
        ref_lora_adapter_paths=None,
        teacher_lora_adapter_paths=None,
        lora_init_weights="gaussian",
        fsdp_frozen_params_in_forward_dtype=True,
        fsdp_master_dtype="fp32",
        ref_load=None,
        teacher_load=None,
        lora_rank=16,
        lora_forward="unmerged",
        gradient_checkpointing=False,
        expert_parallel_size=1,
        expert_fsdp_size=1,
        rollout_denoise_backend="engine",
    )
    return Namespace(**(args | overrides))


def test_a_colocated_merged_sync_is_accepted():
    args = make_args()
    validate_native_lora_args(args)
    validate_frozen_params_in_forward_dtype_args(args)


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param(dict(lora_ipc_weight_sync=True), id="ipc adapter sync"),
        pytest.param(dict(colocate=False), id="adapter sync over nccl"),
    ],
)
def test_a_rollout_that_merges_the_adapters_itself_is_rejected(overrides):
    with pytest.raises(ValueError, match="cannot do itself"):
        validate_native_lora_args(make_args(**overrides))


@pytest.mark.parametrize("flag", ["lora_adapter_paths", "ref_lora_adapter_paths", "teacher_lora_adapter_paths"])
def test_a_peft_adapter_is_rejected(flag):
    with pytest.raises(ValueError, match="reads no PEFT adapter"):
        validate_native_lora_args(make_args(**{flag: ["adapter"]}))


def test_an_init_native_lora_cannot_draw_is_rejected():
    with pytest.raises(ValueError, match="initializes with"):
        validate_native_lora_args(make_args(lora_init_weights="pissa"))


@pytest.mark.parametrize("expert_fsdp_size, accepted", [(8, True), (16, True), (32, False)])
def test_split_experts_shard_the_rank_of_their_adapters(expert_fsdp_size, accepted):
    args = make_args(expert_parallel_size=8, expert_fsdp_size=expert_fsdp_size)
    if accepted:
        validate_native_lora_args(args)
    else:
        with pytest.raises(ValueError, match="multiple of --expert-fsdp-size 32"):
            validate_native_lora_args(args)


def test_a_merged_forward_is_native_loras_alone_and_checkpoints_its_blocks():
    with pytest.raises(ValueError, match="--lora-forward merged is native LoRA's"):
        validate_native_lora_args(make_args(lora_implementation="peft", lora_forward="merged"))
    with pytest.raises(ValueError, match="add --gradient-checkpointing"):
        validate_native_lora_args(make_args(lora_forward="merged"))
    validate_native_lora_args(make_args(lora_forward="merged", gradient_checkpointing=True))


def test_peft_is_left_to_its_own_checks():
    validate_native_lora_args(
        make_args(lora_implementation="peft", lora_ipc_weight_sync=True, lora_init_weights="pissa")
    )
