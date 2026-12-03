from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])

import json
import logging
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
from ray import cloudpickle

from miles.dashboard import backend, hooks
from miles.dashboard.collector import CollectorConfig, DashboardCollector
from miles.dashboard.events import PhaseEvent, TrajectoryEvent
from miles.dashboard.store import DashboardStore, Stream
from miles.dashboard.viewer import load_streams


class FakeRemoteMethod:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls = []
        self.fail = fail

    def remote(self, *args, **kwargs):
        if self.fail:
            raise RuntimeError("actor unavailable")
        self.calls.append((args, kwargs))
        return object()


class FakeHandle:
    def __init__(self, *, fail: bool = False) -> None:
        self.push_phases = FakeRemoteMethod(fail=fail)
        self.push_trajectories = FakeRemoteMethod(fail=fail)


@pytest.fixture(autouse=True)
def clean_hook_state(monkeypatch):
    monkeypatch.setattr(hooks, "_phase_sink", None)
    monkeypatch.setattr(hooks, "_trajectory_sink", None)
    monkeypatch.setattr(hooks, "_GPU_SAMPLER", None)
    monkeypatch.setattr(hooks, "_resolve_identity", lambda: ("node-a", [2], 7))
    monkeypatch.setattr(hooks, "_ray_get", lambda ref: ref)
    yield


def _phase(ts: float, name: str = "actor_train") -> PhaseEvent:
    return PhaseEvent(name=name, t0=ts - 1, t1=ts, role="actor", pid=10, node="node-a", gpus=[2], rank=7)


def _trajectory(ts: float, kind: str) -> TrajectoryEvent:
    return TrajectoryEvent(
        ts=ts,
        kind=kind,
        sample_index=3,
        group_index=1,
        turn=1,
        weight_version="",
        detail="",
        rollout_id=5,
    )


def test_collector_startup_failure_disables_dashboard(monkeypatch, tmp_path, caplog):
    ray_module = types.ModuleType("ray")
    strategies_module = types.ModuleType("ray.util.scheduling_strategies")
    strategies_module.NodeAffinitySchedulingStrategy = lambda **kwargs: kwargs

    class RuntimeContext:
        @staticmethod
        def get_node_id():
            return "driver-node"

    class RemoteClass:
        def options(self, **kwargs):
            return self

        def remote(self, config):
            raise RuntimeError("ray actor creation failed")

    ray_module.remote = lambda cls: RemoteClass()
    ray_module.get_runtime_context = RuntimeContext
    monkeypatch.setitem(sys.modules, "ray", ray_module)
    monkeypatch.setitem(sys.modules, "ray.util.scheduling_strategies", strategies_module)
    monkeypatch.setattr(backend, "_handle", None)

    args = SimpleNamespace(
        use_miles_dashboard=True,
        miles_dashboard_workspace=str(tmp_path),
    )
    with caplog.at_level(logging.WARNING):
        assert backend.init_dashboard(args) is False
    assert "startup failed" in caplog.text


def test_phase_sink_batches_and_flushes_tail():
    handle = FakeHandle()
    sink = hooks.PhaseSink(handle, "actor")
    for index in range(hooks.BATCH_MAX_EVENTS):
        sink(f"phase-{index}", float(index), float(index + 1))
    assert len(handle.push_phases.calls) == 1
    assert len(handle.push_phases.calls[0][0][0]) == hooks.BATCH_MAX_EVENTS

    sink("tail", 100.0, 101.0)
    sink.flush()
    assert [event.name for event in handle.push_phases.calls[-1][0][0]] == ["tail"]


def test_sink_failures_do_not_escape(caplog):
    sink = hooks.PhaseSink(FakeHandle(fail=True), "actor")
    with caplog.at_level(logging.WARNING):
        for index in range(hooks.BATCH_MAX_EVENTS):
            sink("phase", float(index), float(index + 1))
    assert "phase sink failed" in caplog.text


def test_trajectory_sink_preserves_diffusion_fields():
    handle = FakeHandle()
    sink = hooks.TrajectorySink(handle)
    sample = SimpleNamespace(
        index=4,
        group_index=2,
        metadata={"lifecycle_stages": [{"stage": "deserialize", "turn": 1, "t0": 10.0, "t1": 12.0}]},
    )
    sink.record(sample, rollout_id=9)
    sink.flush()
    events = handle.push_trajectories.calls[0][0][0]
    assert [(event.kind, event.rollout_id) for event in events] == [
        ("deser_start", 9),
        ("deser_end", 9),
    ]


def test_store_partitions_by_utc_hour(tmp_path):
    store = DashboardStore(str(tmp_path / "dashboard"))
    first = datetime(2026, 7, 23, 5, 59, tzinfo=timezone.utc).timestamp()
    second = datetime(2026, 7, 23, 6, 1, tzinfo=timezone.utc).timestamp()
    store.append(_phase(first))
    store.append(_phase(second))
    store.flush()
    assert sorted(path.name for path in (tmp_path / "dashboard" / "phases").glob("*.jsonl")) == [
        "20260723_05.jsonl",
        "20260723_06.jsonl",
    ]


def test_collector_disk_failure_keeps_buffer_bounded(tmp_path, monkeypatch, caplog):
    collector = DashboardCollector(CollectorConfig(workspace=str(tmp_path / "dashboard"), run_name="test", start_ts=0))
    monkeypatch.setattr(collector, "MAX_BUFFERED_PER_STREAM", 3)
    monkeypatch.setattr(collector._store, "flush", lambda: (_ for _ in ()).throw(OSError("disk full")))
    for index in range(5):
        collector.push_phases([_phase(float(index))])
    with caplog.at_level(logging.ERROR):
        collector.flush()
    assert collector._store.buffered_count(Stream.PHASES) == 3
    assert "dropped 2 records" in caplog.text
    assert "records remain buffered" in caplog.text


def test_collector_output_loads_in_existing_viewer(tmp_path):
    workspace = tmp_path / "dashboard"
    collector = DashboardCollector(CollectorConfig(workspace=str(workspace), run_name="test", start_ts=0))
    collector.push_phases([_phase(11.0)])
    collector.push_trajectories([_trajectory(10.0, "gen_start"), _trajectory(12.0, "gen_end")])
    collector.flush()

    phases, gpu, lifecycle = load_streams(str(workspace))
    assert phases[0]["name"] == "actor_train"
    assert gpu == []
    assert lifecycle == [{"rollout_id": 5, "sample_index": 3, "stage": "gen", "t0": 10.0, "t1": 12.0}]


def test_collector_shutdown_flushes_tail(tmp_path):
    workspace = tmp_path / "dashboard"
    collector = DashboardCollector(CollectorConfig(workspace=str(workspace), run_name="test", start_ts=0))
    collector.push_phases([_phase(11.0)])
    collector.shutdown()
    phases, _, _ = load_streams(str(workspace))
    assert [phase["name"] for phase in phases] == ["actor_train"]


def test_dashboard_metadata_redacts_secrets_and_preserves_extensions(monkeypatch, tmp_path):
    created_collectors = []

    class RemoteCollector:
        def options(self, **_kwargs):
            return self

        def remote(self, config):
            wire_cfg = cloudpickle.loads(cloudpickle.dumps(config))
            created_collectors.append(DashboardCollector(wire_cfg))
            return SimpleNamespace(
                ping=SimpleNamespace(remote=lambda: True),
                start=SimpleNamespace(remote=lambda: None),
            )

    ray_module = types.ModuleType("ray")
    ray_module.remote = lambda _cls: RemoteCollector()
    ray_module.get_runtime_context = lambda: SimpleNamespace(get_node_id=lambda: "driver-node")
    ray_module.get = lambda ref: ref
    strategies_module = types.ModuleType("ray.util.scheduling_strategies")
    strategies_module.NodeAffinitySchedulingStrategy = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "ray", ray_module)
    monkeypatch.setitem(sys.modules, "ray.util.scheduling_strategies", strategies_module)

    input_path = tmp_path / "input.txt"
    input_path.write_text("sample\n")
    preset = MappingProxyType({"workers": 2})
    with input_path.open("r") as input_handle:
        for configured_key, expected in (("user-api-key", "[REDACTED]"), (None, None)):
            train_env = MappingProxyType(
                {"WANDB_API_KEY": configured_key, "HF_TOKEN": configured_key, "OMP_NUM_THREADS": "1"}
            )
            nested_env = MappingProxyType(
                {"SGLANG_ADMIN_API_KEY": configured_key, "SGLANG_API_KEY": configured_key, "NCCL_DEBUG": "INFO"}
            )
            server_env = {"OPENAI_API_KEY": configured_key}
            args = SimpleNamespace(
                use_miles_dashboard=True,
                miles_dashboard_workspace=str(tmp_path / f"init-{bool(configured_key)}"),
                sglang_admin_api_key=configured_key,
                sglang_api_key=configured_key,
                wandb_key=configured_key,
                train_env_vars=train_env,
                runtime_env={"env_vars": nested_env},
                sglang_server_env=server_env,
                preset=preset,
                input_handle=input_handle,
            )
            created_collectors.clear()
            monkeypatch.setattr(backend, "_handle", None)
            assert backend.init_dashboard(args) is True
            collector = created_collectors[0]
            init_meta = json.loads((Path(collector.workspace()) / "meta.json").read_text())["args"]

            direct_dir = tmp_path / f"direct-{bool(configured_key)}"
            DashboardStore(str(direct_dir)).write_meta(run_name="direct", start_ts=1.0, args=vars(args))
            direct_meta = json.loads((direct_dir / "meta.json").read_text())["args"]

            for snapshot in (collector.config.args_snapshot, init_meta, direct_meta):
                for secret_field in ("sglang_admin_api_key", "sglang_api_key", "wandb_key"):
                    assert snapshot[secret_field] == expected
                assert snapshot["train_env_vars"] == {
                    "WANDB_API_KEY": expected,
                    "HF_TOKEN": expected,
                    "OMP_NUM_THREADS": "1",
                }
                assert snapshot["runtime_env"] == {
                    "env_vars": {
                        "SGLANG_ADMIN_API_KEY": expected,
                        "SGLANG_API_KEY": expected,
                        "NCCL_DEBUG": "INFO",
                    }
                }
                assert snapshot["sglang_server_env"] == {"OPENAI_API_KEY": expected}

            assert collector.config.args_snapshot["preset"] == {"workers": 2}
            assert init_meta["preset"] == str(preset)
            assert direct_meta["preset"] == str(preset)
            assert isinstance(init_meta["input_handle"], str) and bool(init_meta["input_handle"])
            assert "input.txt" in direct_meta["input_handle"]
            assert args.sglang_api_key == configured_key
            assert args.sglang_server_env["OPENAI_API_KEY"] == configured_key
