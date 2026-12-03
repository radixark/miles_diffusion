from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.backends.fsdp_utils import arguments as fsdp_args
from miles.backends.fsdp_utils.models.diffusers import installed_flash_attn


def _args(deterministic_mode, fsdp_attention_backend):
    return Namespace(deterministic_mode=deterministic_mode, fsdp_attention_backend=fsdp_attention_backend)


class TestValidateAttentionArgs:
    def test_disabled_is_noop(self):
        # deterministic_mode off -> no validation, any backend is accepted
        fsdp_args.validate_attention_args(_args(False, "sage"))

    @pytest.mark.parametrize("backend", [None, "native", "_native_efficient", "NATIVE"])
    def test_native_backends_ok(self, backend):
        # torch's global flag covers SDPA/native
        fsdp_args.validate_attention_args(_args(True, backend))

    @pytest.mark.parametrize("backend", ["sage", "xformers", "flex", "aiter", "flash", "_flash_3_hub"])
    def test_custom_kernels_rejected(self, backend):
        # opaque to torch's flag, no hook -> refuse rather than run nondeterministic
        with pytest.raises(ValueError):
            fsdp_args.validate_attention_args(_args(True, backend))

    def test_installed_flash_rejected_when_its_flash_attn_func_lacks_deterministic(self, monkeypatch):
        monkeypatch.setattr(installed_flash_attn, "installed_flash_attn_takes_deterministic", lambda backend: False)
        with pytest.raises(RuntimeError):
            fsdp_args.validate_attention_args(_args(True, "_flash_3"))

    def test_installed_flash_ok_when_its_flash_attn_func_takes_deterministic(self, monkeypatch):
        monkeypatch.setattr(installed_flash_attn, "installed_flash_attn_takes_deterministic", lambda backend: True)
        fsdp_args.validate_attention_args(_args(True, "_flash_4"))  # no raise


def test_fsdp_args_expose_new_flags():
    import dataclasses

    from miles.backends.fsdp_utils.arguments import FSDPArgs

    names = {f.name for f in dataclasses.fields(FSDPArgs)}
    assert "fsdp_attention_backend" in names
    assert "deterministic_mode" in names
