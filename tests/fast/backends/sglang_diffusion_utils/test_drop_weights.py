"""A sleeping engine drops the trained weights that the next full weight sync rewrites.

    the sleep request  ──► names the modules to drop, or nothing as before
    the flag           ──► only where a full sync follows every sleep
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from types import SimpleNamespace

import pytest

from miles.backends.sglang_diffusion_utils import sglang_diffusion_engine
from miles.backends.sglang_diffusion_utils.sglang_diffusion_engine import SGLangDiffusionEngine
from miles.utils.arguments import validate_offload_rollout_drop_weights_args


def test_a_sleep_request_names_the_weights_to_drop(monkeypatch):
    sent = {}
    engine = SGLangDiffusionEngine(Namespace(sglang_router_ip=None, sglang_router_port=None), rank=0)
    monkeypatch.setattr(
        sglang_diffusion_engine,
        "_compute_server_args",
        lambda args, host, port, nccl_port, **_: dict(host=host, port=port),
    )
    monkeypatch.setattr(engine, "_init_normal", lambda server_args: None)

    def post(url, json):
        sent.update(url=url, json=json)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"success": True})

    monkeypatch.setattr(sglang_diffusion_engine.requests, "post", post)
    engine.init(None, port=17001, nccl_port=17002, host="10.0.0.1")

    engine.release_memory_occupation()
    assert sent == {"url": "http://10.0.0.1:17001/release_memory_occupation", "json": {}}
    engine.release_memory_occupation(["transformer"])
    assert sent["json"] == {"drop_weights": ["transformer"]}


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(offload_rollout=False), "--offload-rollout"),
        (dict(use_lora=True, lora_ipc_weight_sync=True), "adapters alone"),
        (dict(rollout_denoise_backend="trainer"), "--rollout-denoise-backend trainer"),
    ],
)
def test_weights_are_dropped_only_where_a_full_sync_follows(overrides, message):
    args = dict(offload_rollout_drop_weights=True, offload_rollout=True, train_only=False, colocate=True)
    args |= dict(use_lora=True, lora_ipc_weight_sync=False, debug_rollout_only=False, rollout_denoise_backend="engine")
    validate_offload_rollout_drop_weights_args(Namespace(**args))
    # A rollout-only run has turned its sleeps off, and drops nothing.
    validate_offload_rollout_drop_weights_args(
        Namespace(**args | dict(offload_rollout=False, debug_rollout_only=True))
    )
    with pytest.raises(ValueError, match=message):
        validate_offload_rollout_drop_weights_args(Namespace(**args | overrides))
