"""Where a rollout request value goes: a field the engine's base SamplingParams defines is sent by name,
a field only the model's own SamplingParams defines goes in extra_sampling_params."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.backends.sglang_diffusion_utils import sglang_diffusion_engine
from miles.rollout.sglang_diffusion_rollout import build_rollout_sampling_params


def test_an_engine_that_drops_unnamed_request_keys_is_not_launched(monkeypatch):
    """It would run the rollout on its own default for a field this trainer sends by name."""
    from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import RolloutRequest

    sglang_diffusion_engine._require_engine_rejects_unnamed_request_keys()
    monkeypatch.setattr(RolloutRequest, "model_config", {})
    with pytest.raises(RuntimeError, match="drops the /rollout/generate fields it does not name"):
        # The check stands before the launch reads anything of the actor, so no actor is built here.
        sglang_diffusion_engine.SGLangDiffusionEngine._init_normal(None, {})
