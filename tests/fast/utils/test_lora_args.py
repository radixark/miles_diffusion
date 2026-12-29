from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from types import SimpleNamespace

import pytest

from miles.backends.sglang_diffusion_utils.sglang_diffusion_engine import _compute_server_args
from miles.utils.arguments import validate_native_lora_args


def _server_args(**overrides):
    base = dict(
        hf_checkpoint="Qwen/Qwen-Image",
        diffusion_flow_shift=None,
        rollout_num_gpus_per_engine=1,
        num_gpus_per_node=8,
        sglang_tp_size=1,
        sglang_sp_degree=None,
        sglang_enable_cfg_parallel=False,
        use_lora=True,
        lora_ipc_weight_sync=True,
        colocate=True,
        train_only=False,
        lora_target_modules=["to_q", "to_k"],
        use_output_store=False,
    )
    base.update(overrides)
    return Namespace(**base)


class TestLoRATargetModulesServerArgs:
    def test_lora_ipc_uses_resolved_args(self):
        args = _server_args()
        kwargs = _compute_server_args(args, "127.0.0.1", 15000, 15001)
        assert kwargs["lora_target_modules"] == ["to_q", "to_k"]

    def test_lora_ipc_omitted_when_disabled(self):
        args = _server_args(lora_ipc_weight_sync=False)
        kwargs = _compute_server_args(args, "127.0.0.1", 15000, 15001)
        assert "lora_target_modules" not in kwargs

    def test_lora_without_colocate_uses_resolved_args(self):
        args = _server_args(lora_ipc_weight_sync=False, colocate=False)
        kwargs = _compute_server_args(args, "127.0.0.1", 15000, 15001)
        assert kwargs["lora_target_modules"] == ["to_q", "to_k"]

    def test_an_engine_that_takes_an_admin_key_gets_one(self):
        """The engine refuses weight updates and sleep requests without it; a build without the field gets none."""
        assert "admin_api_key" not in _compute_server_args(_server_args(), "127.0.0.1", 15000, 15001)
        first, second = (
            _compute_server_args(_server_args(sglang_admin_api_key=None), "127.0.0.1", 15000, 15001) for _ in range(2)
        )
        assert first["admin_api_key"] and first["admin_api_key"] != second["admin_api_key"]
        given = _compute_server_args(_server_args(sglang_admin_api_key="mine"), "127.0.0.1", 15000, 15001)
        assert given["admin_api_key"] == "mine"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"lora_ipc_weight_sync": True}, "drop --lora-ipc-weight-sync"),
        ({"colocate": False}, "pass --colocate"),
        ({"lora_init_weights": "pissa"}, "gaussian or kaiming-uniform, got pissa"),
    ],
)
def test_a_model_that_merges_its_lora_itself_refuses_what_needs_peft(overrides, message):
    values = dict(lora_ipc_weight_sync=False, teacher_from_lora_base=False, lora_init_weights="gaussian")
    values["debug_rollout_only"] = False
    native, peft = (SimpleNamespace(merges_lora_in_forward=merges, __name__="Config") for merges in (True, False))
    validate_native_lora_args(_server_args(**values), native)
    validate_native_lora_args(_server_args(**values | dict(teacher_from_lora_base=True)), native)
    validate_native_lora_args(_server_args(**values | dict(debug_rollout_only=True, colocate=False)), native)
    args = _server_args(**values | overrides)
    validate_native_lora_args(args, peft)
    with pytest.raises(ValueError, match=message):
        validate_native_lora_args(args, native)
