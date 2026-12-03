import dataclasses
import json
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import msgpack
import ray
import requests
import sglang.multimodal_gen.runtime.server_args as server_args_mod
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.srt.utils.auth import AuthLevel, decide_request_auth
from tests.ci.ci_register import register_cpu_ci
from tests.fast.utils.test_lora_args import _server_args

import miles.backends.sglang_diffusion_utils.sglang_diffusion_engine as engine_mod
import miles.rollout.sglang_diffusion_rollout as rollout_mod
import miles.utils.http_utils as http_utils
from miles.backends.sglang_diffusion_utils.sglang_diffusion_engine import SGLangDiffusionEngine, _compute_server_args
from miles.utils import wandb_utils
from miles.utils.diffusion_rollout_response import RolloutImageResponseParserActor
from miles.utils.types import Sample

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])


def _make_auth_args(**overrides):
    defaults = dict(
        use_lora=False,
        sglang_sp_degree=1,
        sglang_router_ip=None,
        sglang_router_port=None,
        use_miles_router=False,
        rollout_patch_groups=[],
        sglang_admin_api_key=None,
        sglang_api_key=None,
        rollout_num_gpus=1,
        sglang_server_concurrency=8,
        use_distributed_post=True,
        num_gpus_per_node=1,
        diffusion_step_strategy_path=None,
        train_pipeline_config_path=None,
        sglang_dp_size=1,
        rollout_parser_num_workers=1,
    )
    defaults.update(overrides)
    return _server_args(**defaults)


def test_sglang_diffusion_engine_admin_auth(monkeypatch):
    def build_server_args(cls, **overrides):
        monkeypatch.setattr(server_args_mod, "ServerArgs", cls)
        kwargs = _compute_server_args(_make_auth_args(**overrides), "127.0.0.1", 8000, 8001)
        assert ("admin_api_key" in kwargs) is any(f.name == "admin_api_key" for f in dataclasses.fields(cls))
        return kwargs, cls.from_kwargs(**dict(kwargs))

    monkeypatch.setattr(PipelineConfig, "from_kwargs", classmethod(lambda cls, _kw: cls()))
    monkeypatch.setattr(ServerArgs, "__post_init__", lambda self: None)
    monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)

    real_fields = list(dataclasses.fields(ServerArgs))
    has_admin_field = any(f.name == "admin_api_key" for f in real_fields)
    stub_ns = {
        "from_kwargs": classmethod(lambda cls, **kw: cls(**kw)),
        "url": lambda self: f"http://{self.host}:{self.port}",
    }

    real_kwargs, real_bound = build_server_args(ServerArgs, sglang_admin_api_key="explicit-admin-key")
    if has_admin_field:
        assert real_bound.admin_api_key == "explicit-admin-key"
        auth_cls = ServerArgs
        legacy_cls = dataclasses.make_dataclass(
            "LegacyServerArgs",
            [
                (f.name, object, dataclasses.field(default=None))
                for f in real_fields
                if f.name not in ("admin_api_key", "api_key")
            ],
            namespace=stub_ns,
        )
    else:
        assert "admin_api_key" not in real_kwargs
        legacy_cls = ServerArgs
        auth_cls = dataclasses.make_dataclass(
            "AuthServerArgs",
            [(f.name, object, dataclasses.field(default=None)) for f in real_fields]
            + [("admin_api_key", object, dataclasses.field(default=None))],
            namespace=stub_ns,
        )

    legacy_kwargs, _ = build_server_args(legacy_cls, sglang_admin_api_key="explicit-admin-key")
    assert "admin_api_key" not in legacy_kwargs

    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "env-admin-key")
    assert (
        build_server_args(auth_cls, sglang_admin_api_key="explicit-admin-key")[1].admin_api_key == "explicit-admin-key"
    )
    assert build_server_args(auth_cls)[1].admin_api_key == "env-admin-key"

    monkeypatch.delenv("SGLANG_ADMIN_API_KEY")
    monkeypatch.setattr(server_args_mod, "ServerArgs", auth_cls)

    spawned_args, waited, killed_pids = [], [], []
    proc = MagicMock(pid=43210)
    proc.is_alive.return_value = True
    monkeypatch.setattr(engine_mod.multiprocessing, "set_start_method", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        engine_mod.multiprocessing, "Process", lambda *_a, **kw: spawned_args.append(kw.get("args")) or proc
    )
    monkeypatch.setattr(
        engine_mod,
        "_wait_server_healthy",
        lambda base_url, is_process_alive: waited.append((base_url, is_process_alive())),
    )
    monkeypatch.setattr(engine_mod, "kill_process_tree", killed_pids.append)

    engine = SGLangDiffusionEngine(_make_auth_args(sglang_api_key="user-api-key"), rank=0, base_gpu_id=None)
    engine.init(dist_init_addr="127.0.0.1:8001", port=8000, nccl_port=8001, host="127.0.0.1")
    assert bool(engine.admin_api_key) and proc.start.called
    assert spawned_args[0][0].admin_api_key == engine.admin_api_key
    assert waited == [("http://127.0.0.1:8000", True)]

    post_calls, get_calls = [], []
    post_resp = MagicMock()
    post_resp.json.return_value = {"success": True}
    monkeypatch.setattr(requests, "post", lambda url, **kw: post_calls.append((url, kw)) or post_resp)
    monkeypatch.setattr(requests, "get", lambda url, **kw: get_calls.append((url, kw)) or MagicMock())

    engine.release_memory_occupation()
    assert decide_request_auth(
        method="POST",
        path="/release_memory_occupation",
        authorization_header=post_calls[0][1].get("headers", {}).get("Authorization"),
        api_key="user-api-key",
        admin_api_key=engine.admin_api_key,
        auth_level=AuthLevel.ADMIN_FORCE,
    ).allowed
    assert engine.health_generate() is True
    assert "Authorization" not in (get_calls[0][1].get("headers") or {})
    engine.admin_api_key = None
    engine.release_memory_occupation()
    assert "headers" not in post_calls[-1][1]
    engine.shutdown()
    assert killed_pids == [proc.pid]


def test_rollout_http_and_parser_api_key_headers(monkeypatch):
    remote_calls = {}

    class _FakeRemote:
        def __init__(self, cls):
            self._cls = cls

        def options(self, **_opts):
            return self

        def remote(self, *a, **kw):
            remote_calls.setdefault(self._cls.__name__, []).append((a, kw))
            return self._cls(*a, **kw)

    parser_cls = RolloutImageResponseParserActor.__ray_metadata__.modified_class
    monkeypatch.setattr(ray, "nodes", lambda: [{"Alive": True, "NodeID": "0" * 56}])
    monkeypatch.setattr(ray, "remote", _FakeRemote)
    monkeypatch.setattr(ray, "get_runtime_context", lambda: Namespace(get_node_id=lambda: "0" * 56))
    monkeypatch.setattr(ray, "get", lambda ref: ref)
    monkeypatch.setattr(rollout_mod, "build_rollout_sampling_params", lambda _args: {})
    monkeypatch.setattr(rollout_mod, "RolloutImageResponseParserActor", _FakeRemote(parser_cls))

    packed_sample = msgpack.packb([{"request_id": "req-1", "seed": 11}], use_bin_type=True)
    seen_auth_by_route = {}

    def _mock_handler(req: httpx.Request) -> httpx.Response:
        seen_auth_by_route[req.url.path] = req.headers.get("Authorization")
        if req.url.path == "/pick_worker_for_request":
            return httpx.Response(200, json={"url": "http://127.0.0.1:9001"})
        if req.url.path == "/rollout/generate":
            return httpx.Response(200, content=packed_sample, headers={"content-type": "application/msgpack"})
        return httpx.Response(200, json={"status": "success"})

    orig_client = httpx.Client
    client_count = 0

    def _counting_client(*a, **kw):
        nonlocal client_count
        client_count += 1
        return orig_client(*a, **kw)

    monkeypatch.setattr(httpx, "Client", _counting_client)

    try:
        for configured_key, expected in (("user-api-key", "Bearer user-api-key"), (None, None)):
            client_count = 0
            remote_calls.clear()
            monkeypatch.setattr(http_utils, "_http_client", None)
            monkeypatch.setattr(http_utils, "_post_actors", [])
            monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
            rollout_mod.GenerateState.clear_instances()
            args_case = _make_auth_args(sglang_api_key=configured_key)
            http_utils.init_http_client(args_case)
            state = rollout_mod.GenerateState(args_case)
            assert http_utils._http_client.headers.get("Authorization") == expected
            assert http_utils._post_actors[0]._client.headers.get("Authorization") == expected
            expected_parser_args = (configured_key,) if configured_key else ()
            expected_poster_args = (9, configured_key) if configured_key else (9,)
            assert remote_calls["RolloutImageResponseParserActor"] == [(expected_parser_args, {})]
            assert remote_calls["_HttpPosterActor"] == [(expected_poster_args, {})]

            parser = state.response_parsers[0]
            assert client_count == 1
            assert parser._client.headers.get("Authorization") is None
            if configured_key is None:
                assert parser._worker_headers is None
            seen_auth_by_route.clear()
            parser._client._transport = httpx.MockTransport(_mock_handler)
            parsed = parser.fetch_and_apply([Sample()], "http://127.0.0.1:9000", {"prompt": "p"}, max_retries=1)
            assert client_count == 1
            assert parsed[0].request_id == "req-1"
            assert seen_auth_by_route == {
                "/pick_worker_for_request": None,
                "/rollout/generate": expected,
                "/worker_finish_request": None,
            }
            parser._client.close()
    finally:
        rollout_mod.GenerateState.clear_instances()


def test_wandb_config_and_argv_redaction(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(wandb_utils, "_init_wandb_common", lambda: None)

    seen_settings_argvs, secondary_configs = [], []
    monkeypatch.setattr(
        wandb_utils.wandb,
        "Settings",
        lambda **kw: (seen_settings_argvs.append(list(sys.argv)), kw)[1],
    )
    monkeypatch.setattr(wandb_utils.wandb, "init", lambda **kw: secondary_configs.append(kw["config"]))

    for configured_key in ("user-api-key", None):
        expected_redacted = "[REDACTED]" if configured_key else None
        args_case = _make_auth_args(
            sglang_api_key=configured_key,
            sglang_admin_api_key=configured_key,
            wandb_key=configured_key,
            wandb_group="grp",
            env_vars={
                "OMP_NUM_THREADS": "4",
                "SGLANG_API_KEY": configured_key,
                "CUSTOM_REWARD_CRED": "secret-cred",
            },
            train_env_vars={"WANDB_API_KEY": configured_key, "HF_TOKEN": configured_key, "OMP_NUM_THREADS": "1"},
            runtime_env={
                "env_vars": {
                    "SGLANG_ADMIN_API_KEY": configured_key,
                    "SGLANG_API_KEY": configured_key,
                    "NCCL_DEBUG": "INFO",
                }
            },
            sglang_server_env={"OPENAI_API_KEY": configured_key},
            wandb_run_id="run-1",
            wandb_mode="offline",
            wandb_team="team",
            wandb_project="proj",
            wandb_dir=None,
        )
        secondary_configs.clear()
        primary_cfg = wandb_utils._compute_config_for_logging(args_case)
        wandb_utils.init_wandb_secondary(args_case)

        for snapshot in (primary_cfg, secondary_configs[0]):
            for secret_field in ("sglang_admin_api_key", "sglang_api_key", "wandb_key"):
                assert snapshot[secret_field] == expected_redacted
            assert snapshot["env_vars"] == {}
            assert snapshot["train_env_vars"] == {
                "WANDB_API_KEY": expected_redacted,
                "HF_TOKEN": expected_redacted,
                "OMP_NUM_THREADS": "1",
            }
            assert snapshot["runtime_env"] == {
                "env_vars": {
                    "SGLANG_ADMIN_API_KEY": expected_redacted,
                    "SGLANG_API_KEY": expected_redacted,
                    "NCCL_DEBUG": "INFO",
                }
            }
            assert snapshot["sglang_server_env"] == {"OPENAI_API_KEY": expected_redacted}

        for secret_field in ("sglang_admin_api_key", "sglang_api_key", "wandb_key"):
            assert getattr(args_case, secret_field) == configured_key
        assert args_case.env_vars["CUSTOM_REWARD_CRED"] == "secret-cred"

    monkeypatch.setenv("SLURM_JOB_ID", "77")
    assert wandb_utils._compute_config_for_logging(args_case)["env_vars"] == {"SLURM_JOB_ID": "77"}

    raw_argv = [
        "train.py",
        "--lr",
        "1e-6",
        "--wandb-g",
        "grp",
        "--sglang-api-key",
        "cli-canonical-gen",
        "--sglang-api-k",
        "cli-gen-secret",
        "--sglang-admin-a=cli-admin-secret",
        "--wandb-k",
        "cli-wandb-secret",
        "--wandb-k=cli-wandb-inline",
        "--train-env",
        '{"WANDB_API_KEY": "cli-env-secret", "OMP_NUM_THREADS": "1"}',
        "--",
        "literal-tail",
    ]
    monkeypatch.setattr(sys, "argv", list(raw_argv))
    seen_settings_argvs.clear()
    wandb_utils.init_wandb_secondary(args_case)
    assert sys.argv == raw_argv
    assert seen_settings_argvs == [
        [
            "train.py",
            "--lr",
            "1e-6",
            "--wandb-g",
            "grp",
            "--sglang-api-key",
            "[REDACTED]",
            "--sglang-api-k",
            "[REDACTED]",
            "--sglang-admin-a=[REDACTED]",
            "--wandb-k",
            "[REDACTED]",
            "--wandb-k=[REDACTED]",
            "--train-env",
            '{"WANDB_API_KEY": "[REDACTED]", "OMP_NUM_THREADS": "1"}',
            "--",
            "literal-tail",
        ]
    ]

    offline_dir = tmp_path / "wandb-offline"
    child_code = (
        "import json, sys\n"
        "from argparse import Namespace\n"
        "from miles.utils import wandb_utils\n"
        "raw_argv = json.loads(sys.argv[1])\n"
        "offline_dir = sys.argv[2]\n"
        "sys.argv = list(raw_argv)\n"
        "args = Namespace(\n"
        "    use_wandb=True, wandb_mode='offline', wandb_key='cli-wandb-secret', wandb_host=None,\n"
        "    wandb_random_suffix=False, wandb_group='grp', wandb_team=None, wandb_project='proj',\n"
        "    wandb_dir=offline_dir, sglang_api_key='cli-gen-secret', sglang_admin_api_key='cli-admin-secret',\n"
        "    train_env_vars={'WANDB_API_KEY': 'cli-env-secret', 'OMP_NUM_THREADS': '1'},\n"
        ")\n"
        "wandb_utils.init_wandb_primary(args)\n"
        "try:\n"
        "    assert sys.argv == raw_argv\n"
        "finally:\n"
        "    if wandb_utils.wandb.run is not None:\n"
        "        wandb_utils.wandb.run.finish()\n"
    )
    child_env = {k: v for k, v in os.environ.items() if k not in ("WANDB_SERVICE", "WANDB_MODE")}
    child_env["PYTHONPATH"] = os.pathsep.join(p or os.getcwd() for p in sys.path)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [sys.executable, "-c", child_code, json.dumps(raw_argv), str(offline_dir)],
        env=child_env,
        check=True,
        timeout=60,
    )
    run_blobs = [p.read_bytes() for p in Path(offline_dir).rglob("*") if p.is_file()]
    assert run_blobs
    for raw_secret in (
        b"cli-canonical-gen",
        b"cli-gen-secret",
        b"cli-admin-secret",
        b"cli-wandb-secret",
        b"cli-wandb-inline",
        b"cli-env-secret",
    ):
        assert all(raw_secret not in blob for blob in run_blobs)
    assert any(b"--lr" in blob and b"--wandb-g" in blob and b"[REDACTED]" in blob for blob in run_blobs)
