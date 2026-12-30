"""How an engine actor starts its sglang-diffusion server and talks to it.

    the server's admin key  ──► the one every request carries: weight updates and sleep are refused without it
    launch_server           ──► found at its new path, or at the old one of an older sglang-diffusion
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import sys
from argparse import Namespace
from types import ModuleType, SimpleNamespace

import pytest

from miles.backends.sglang_diffusion_utils import sglang_diffusion_engine
from miles.backends.sglang_diffusion_utils.sglang_diffusion_engine import SGLangDiffusionEngine


def test_requests_carry_the_key_the_server_was_started_with(monkeypatch):
    started, sent = {}, {}
    args = Namespace(sglang_router_ip=None, sglang_router_port=None)
    engine = SGLangDiffusionEngine(args, rank=0)
    monkeypatch.setattr(
        sglang_diffusion_engine,
        "_compute_server_args",
        lambda args, host, port, nccl_port, **_: dict(host=host, port=port, admin_api_key="secret"),
    )
    monkeypatch.setattr(engine, "_init_normal", started.update)

    def post(url, json, headers):
        sent.update(url=url, headers=headers, json=json)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"success": True})

    monkeypatch.setattr(sglang_diffusion_engine.requests, "post", post)

    engine.init(None, port=17001, nccl_port=17002, host="10.0.0.1")
    engine.release_memory_occupation()

    assert sent["url"] == "http://10.0.0.1:17001/release_memory_occupation"
    assert sent["headers"] == {"Authorization": f"Bearer {started['admin_api_key']}"}


@pytest.mark.parametrize("moved", [True, False])
def test_launch_server_is_found_at_either_path(monkeypatch, moved):
    runtime = "sglang.multimodal_gen.runtime"
    old, new = ModuleType("old"), ModuleType("new")
    monkeypatch.setitem(sys.modules, f"{runtime}.launch_server", old)
    if moved:
        monkeypatch.setitem(sys.modules, f"{runtime}.entrypoints.launch_server", new)
    else:
        real_import = __import__("importlib").import_module

        def import_module(name):
            if name == f"{runtime}.entrypoints.launch_server":
                raise ModuleNotFoundError(name=name)
            return real_import(name)

        monkeypatch.setattr("importlib.import_module", import_module)
    assert sglang_diffusion_engine._launch_server_module() is (new if moved else old)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
