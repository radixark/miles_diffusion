from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])

import pytest
import torch

import miles.backends.sglang_diffusion_utils.monkey_patches as mp
import miles.backends.sglang_diffusion_utils.sglang_diffusion_engine as engine


@pytest.fixture
def booted(monkeypatch):
    """Stub sglang's half of the scheduler bootstrap; yields (spec, deterministic flag) per sglang bootstrap call."""
    import sglang.multimodal_gen.runtime.managers.worker_bootstrap as worker_bootstrap
    import sglang.multimodal_gen.runtime.platforms as platforms

    saved = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )
    torch.use_deterministic_algorithms(False)

    calls = []
    monkeypatch.setattr(
        worker_bootstrap,
        "bootstrap_scheduler_process",
        lambda spec: calls.append((spec, torch.are_deterministic_algorithms_enabled())),
    )
    monkeypatch.setattr(platforms, "initialize_current_platform", lambda: None)
    monkeypatch.delenv(mp.ROLLOUT_PATCH_GROUPS_ENV, raising=False)
    yield calls

    torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[2], saved[3]


class TestDeterministicRolloutBootstrap:
    # The scheduler grandchild re-imports torch fresh, so the flags must be set by the bootstrap wrapper
    # itself, from the env the engine was spawned with, before sglang's bootstrap builds the model.
    def test_env_set_enables_torch_determinism_before_bootstrap(self, booted, monkeypatch):
        monkeypatch.setenv(engine.ROLLOUT_DETERMINISTIC_ENV, "1")

        engine._bootstrap_scheduler_process_for_miles("spec")

        assert booted == [("spec", True)]
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert torch.backends.cudnn.deterministic
        assert not torch.backends.cudnn.benchmark

    def test_env_unset_leaves_torch_untouched(self, booted, monkeypatch):
        monkeypatch.delenv(engine.ROLLOUT_DETERMINISTIC_ENV, raising=False)

        engine._bootstrap_scheduler_process_for_miles("spec")

        assert booted == [("spec", False)]
