from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])

import pytest

import miles.backends.sglang_diffusion_utils.monkey_patches as mp


@pytest.fixture
def isolated_registry(monkeypatch):
    # Swap the registry for a copy (auto-restored) so the real public decorator
    # can be exercised without leaking the dummy group into other tests.
    monkeypatch.setattr(mp, "_ROLLOUT_PATCH_APPLIERS", dict(mp._ROLLOUT_PATCH_APPLIERS))


class TestRolloutPatchGroups:
    # End-to-end group mechanics: a dummy group registered through the public
    # decorator is applied iff its name is listed in MILES_ROLLOUT_PATCH_GROUPS.
    def test_dummy_group_applied_when_selected(self, isolated_registry, monkeypatch):
        calls = []

        @mp.register_rollout_patch_group("dummy")
        def apply_dummy() -> None:
            calls.append("dummy")

        monkeypatch.setenv(mp.ROLLOUT_PATCH_GROUPS_ENV, "dummy")
        mp.apply_env_selected_rollout_patches()
        # Only the selected group ran (built-in appliers would import sglang and fail here).
        assert calls == ["dummy"]

    def test_no_selection_applies_nothing(self, isolated_registry, monkeypatch):
        calls = []
        mp.register_rollout_patch_group("dummy")(lambda: calls.append("dummy"))
        monkeypatch.delenv(mp.ROLLOUT_PATCH_GROUPS_ENV, raising=False)
        mp.apply_env_selected_rollout_patches()
        assert calls == []

    def test_unknown_group_fails_loud(self, monkeypatch):
        monkeypatch.setenv(mp.ROLLOUT_PATCH_GROUPS_ENV, "bogus")
        with pytest.raises(ValueError, match="Unknown rollout patch group"):
            mp.apply_env_selected_rollout_patches()

    def test_builtin_group_registered(self):
        # The decorator ran at import time for the in-repo groups.
        assert "qwen_image" in mp._ROLLOUT_PATCH_APPLIERS
        assert "wan" in mp._ROLLOUT_PATCH_APPLIERS
        assert "ltx" in mp._ROLLOUT_PATCH_APPLIERS
        assert "flux3_image" in mp._ROLLOUT_PATCH_APPLIERS


class TestLtxPatchGroups:
    # The LTX group only turns AV cross-attention off, for the video-only training forward.
    def test_group_applies_its_patches(self, monkeypatch):
        from miles.backends.sglang_diffusion_utils.monkey_patches import patch_ltx2_disable_av_cross

        calls = []
        monkeypatch.setattr(patch_ltx2_disable_av_cross, "apply", lambda: calls.append("disable_av_cross"))
        monkeypatch.setenv(mp.ROLLOUT_PATCH_GROUPS_ENV, "ltx")
        mp.apply_env_selected_rollout_patches()
        assert calls == ["disable_av_cross"]


class TestValidateRolloutPatchGroups:
    # The arg-validation entry point behind --rollout-patch-group:
    #   --rollout-patch-group "qwen_image,ltx"  ──► registered appliers ──► pass
    #   --rollout-patch-group "qwen_image,bogus" ─► "bogus" unregistered ─► ValueError
    def test_known_pass_unknown_raises(self):
        mp.validate_rollout_patch_groups(["qwen_image", "ltx", "wan"])
        with pytest.raises(ValueError, match="Unknown rollout patch group"):
            mp.validate_rollout_patch_groups(["qwen_image", "bogus"])
