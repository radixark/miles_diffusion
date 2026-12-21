from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])

from argparse import ArgumentParser, Namespace

import pytest

from miles.backends.sglang_diffusion_utils.arguments import add_sglang_diffusion_arguments
from miles.backends.sglang_diffusion_utils.sglang_diffusion_engine import _compute_server_args


def _server_args(**overrides):
    base = dict(
        hf_checkpoint="Qwen/Qwen-Image",
        diffusion_flow_shift=None,
        rollout_num_gpus_per_engine=1,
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

    def test_skip_dit_load_set_when_skipping_denoising_without_eval(self):
        args = _server_args(dmd2_skip_engine_denoising=True, eval_interval=None)
        kwargs = _compute_server_args(args, "127.0.0.1", 15000, 15001)
        assert kwargs["skip_dit_load"] is True
        assert "lora_target_modules" not in kwargs

    def test_skip_dit_load_omitted_when_online_eval_enabled(self):
        args = _server_args(dmd2_skip_engine_denoising=True, eval_interval=10)
        kwargs = _compute_server_args(args, "127.0.0.1", 15000, 15001)
        assert "skip_dit_load" not in kwargs
        assert kwargs["lora_target_modules"] == ["to_q", "to_k"]

    def test_sglang_skip_dit_load_cli_is_not_exposed(self):
        parser = ArgumentParser()
        add_sglang_diffusion_arguments(parser)
        parsed = parser.parse_args([])
        assert not hasattr(parsed, "sglang_skip_dit_load")
        with pytest.raises(SystemExit):
            parser.parse_args(["--sglang-skip-dit-load"])

        # Feeding real add_sglang_diffusion_arguments defaults into _compute_server_args
        # keeps skip_dit_load controlled exclusively by rollout_skips_dit(args).
        for key, value in vars(_server_args(dmd2_skip_engine_denoising=True, eval_interval=10)).items():
            setattr(parsed, key, value)
        kwargs = _compute_server_args(parsed, "127.0.0.1", 15000, 15001)
        assert "skip_dit_load" not in kwargs

        parsed.eval_interval = None
        kwargs_skip = _compute_server_args(parsed, "127.0.0.1", 15000, 15001)
        assert kwargs_skip["skip_dit_load"] is True

    def test_actor_update_weights_skips_sync_when_rollout_skips_dit(self):
        from miles.backends.fsdp_utils.actor import FSDPTrainRayActor

        actor = object.__new__(FSDPTrainRayActor)
        actor.args = Namespace(
            train_only=False,
            debug_rollout_only=False,
            dmd2_skip_engine_denoising=True,
            eval_interval=None,
        )
        actor.weight_updater = None
        actor.rollout_manager = None
        # Should return immediately without touching rollout_manager or dist.barrier.
        actor.update_weights()
