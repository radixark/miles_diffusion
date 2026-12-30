"""An sglang-diffusion engine that spans nodes: each node's actor launches its share of the workers.

    engine of 8 GPUs on nodes of 4   -->  actors 0 and 1 pass nnodes 2, their node_rank and one dist_init_addr
    the rollout manager              -->  hands node_rank 0 to the actor whose node hosts dist_init_addr
    engine that fits in one node     -->  no node arguments at all, as before
    each actor                       -->  pins only its node's GPUs
    the engine's second node         -->  does not wait for an HTTP server, which only the first node runs
    an engine of 6 GPUs on nodes of 4 -->  rejected: its ranks would never all launch
    12 rollout GPUs in engines of 8   -->  rejected: the last engine would have no second node
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])

import os
import sys
from argparse import Namespace
from types import SimpleNamespace

import pytest

from miles.backends.sglang_diffusion_utils import arguments, sglang_diffusion_engine
from miles.backends.sglang_diffusion_utils.sglang_diffusion_engine import SGLangDiffusionEngine, _compute_server_args
from miles.ray import rollout


def _args(**overrides):
    base = dict(
        hf_checkpoint="Qwen/Qwen-Image",
        diffusion_flow_shift=None,
        rollout_num_gpus=16,
        rollout_num_gpus_per_engine=8,
        num_gpus_per_node=4,
        sglang_tp_size=1,
        sglang_sp_degree=8,
        sglang_enable_cfg_parallel=False,
        use_lora=False,
        lora_ipc_weight_sync=False,
        colocate=True,
        train_only=False,
        use_output_store=False,
        rollout_denoise_backend="engine",
        rollout_vae_load_mode="full",
    )
    base.update(overrides)
    return Namespace(**base)


@pytest.mark.parametrize("node_rank", [0, 1])
def test_each_node_of_an_engine_launches_its_share(node_rank):
    kwargs = _compute_server_args(
        _args(), "10.0.0.1", 17001, 17002, dist_init_addr="10.0.0.1:17010", node_rank=node_rank
    )
    assert (kwargs["num_gpus"], kwargs["nnodes"], kwargs["node_rank"]) == (8, 2, node_rank)
    assert kwargs["dist_init_addr"] == "10.0.0.1:17010"


def test_the_manager_gives_node_rank_0_to_the_node_that_hosts_dist_init_addr(monkeypatch):
    def fake_engine(ip):
        def free_port(start_port=17001, consecutive=1):
            return ip, start_port

        return SimpleNamespace(_get_current_node_ip_and_free_port=SimpleNamespace(remote=free_port))

    monkeypatch.setattr(rollout.ray, "get", lambda ref: ref)
    engines = [(rank, fake_engine(f"10.0.0.{rank + 1}")) for rank in range(4)]

    addr_and_ports = rollout._allocate_rollout_engine_addr_and_ports_normal(
        args=_args(sglang_dp_size=1), num_engines=4, rollout_engines=engines
    )

    assert [a["node_rank"] for a in addr_and_ports] == [0, 1, 0, 1]
    for first in (0, 2):
        assert addr_and_ports[first]["dist_init_addr"] == addr_and_ports[first + 1]["dist_init_addr"]
        assert addr_and_ports[first]["dist_init_addr"].startswith(addr_and_ports[first]["host"] + ":")


def test_an_engine_in_one_node_gets_no_node_arguments():
    kwargs = _compute_server_args(_args(rollout_num_gpus_per_engine=4), "10.0.0.1", 17001, 17002, dist_init_addr="x:1")
    assert not {"nnodes", "node_rank", "dist_init_addr"} & set(kwargs)


def test_each_actor_pins_its_own_node_gpus(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    SGLangDiffusionEngine(_args(), rank=1, base_gpu_id=4)._pin_to_assigned_gpu()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,5,6,7"


@pytest.mark.parametrize("node_rank, waits", [(0, True), (1, False)])
def test_only_the_first_node_waits_for_http(monkeypatch, node_rank, waits):
    started, waited = [], []
    fake_multiprocessing = SimpleNamespace(
        set_start_method=lambda *a, **k: None,
        Process=lambda **kwargs: SimpleNamespace(start=lambda: started.append(True), is_alive=lambda: True),
    )
    monkeypatch.setattr(sglang_diffusion_engine, "multiprocessing", fake_multiprocessing)
    monkeypatch.setattr(sglang_diffusion_engine, "_wait_server_healthy", lambda **kwargs: waited.append(True))
    server_args = SimpleNamespace(host="10.0.0.1", node_rank=node_rank, url=lambda: "http://10.0.0.1:17001")

    sglang_diffusion_engine.launch_server_process(server_args)

    assert started == [True]
    assert bool(waited) == waits


@pytest.mark.parametrize("per_engine, valid", [(2, True), (4, True), (8, True), (6, False)])
def test_an_engine_fits_in_a_node_or_spans_whole_nodes(per_engine, valid):
    args = _args(rollout_num_gpus_per_engine=per_engine, sglang_tp_size=None, sglang_sp_degree=None)
    if valid:
        arguments.validate_args(args)
    else:
        with pytest.raises(ValueError, match="span whole nodes"):
            arguments.validate_args(args)


@pytest.mark.parametrize(
    "rollout_num_gpus, train_only, valid", [(16, False, True), (12, False, False), (None, True, True)]
)
def test_engines_that_span_nodes_come_whole(rollout_num_gpus, train_only, valid):
    args = _args(rollout_num_gpus=rollout_num_gpus, train_only=train_only, sglang_tp_size=None, sglang_sp_degree=None)
    if valid:
        arguments.validate_args(args)
    else:
        with pytest.raises(ValueError, match="whole number of engines"):
            arguments.validate_args(args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
