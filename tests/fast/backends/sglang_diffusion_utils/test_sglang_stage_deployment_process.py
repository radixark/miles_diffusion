"""A stage deployment process from launch to shutdown, with a stand-in for sglang that speaks its ping.

    launch ──► returns once its own process answers at the endpoint
           ──► raises when that process exits first
           ──► raises when some other process answers at the endpoint
    shutdown, or a launch that raised ──► the process is gone and so is the deployment file
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="stage-a-cpu", labels=[])

import os
import pickle
import socket
import threading
import time

import pytest
import zmq

from miles.backends.sglang_diffusion_utils import sglang_stage_deployment
from miles.backends.sglang_diffusion_utils.sglang_stage_deployment import SglangStageDeploymentProcess


def _answer_pings(endpoint: str, stop: threading.Event | None = None) -> None:
    context = zmq.Context()
    router = context.socket(zmq.ROUTER)
    router.setsockopt(zmq.LINGER, 0)
    router.bind(endpoint)
    while stop is None or not stop.is_set():
        if router.poll(100):
            *envelope, _ = router.recv_multipart()
            router.send_multipart([*envelope, pickle.dumps({"status": "ok"})])
    router.close()
    context.term()


def _serve(server_args_kwargs: dict) -> None:
    _answer_pings(server_args_kwargs["endpoint"])


def _exit(server_args_kwargs: dict) -> None:
    pass


def _sleep(server_args_kwargs: dict) -> None:
    time.sleep(60)


@pytest.fixture
def endpoint() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{probe.getsockname()[1]}"


@pytest.fixture
def actor(monkeypatch):
    actor = SglangStageDeploymentProcess()

    def launch(target, endpoint):
        monkeypatch.setattr(sglang_stage_deployment, "_launch_stage_deployment_process", target)
        actor.launch({"roles": {}}, endpoint, {"endpoint": endpoint})

    actor.launch_stand_in = launch
    yield actor
    actor.shutdown()


def test_launch_returns_once_its_own_process_answers_and_shutdown_leaves_nothing(actor, endpoint):
    actor.launch_stand_in(_serve, endpoint)
    process, deployment_path = actor.process, actor.deployment_path
    assert process.is_alive() and os.path.exists(deployment_path)

    actor.shutdown()
    process.join(10)
    assert not process.is_alive() and not os.path.exists(deployment_path)


def test_launch_raises_when_its_process_exits_before_answering(actor, endpoint):
    with pytest.raises(RuntimeError, match="exited while starting"):
        actor.launch_stand_in(_exit, endpoint)


def test_launch_does_not_take_another_processes_answer_for_its_own(actor, endpoint):
    """Two deployments that reserved the same port: the one that lost the bind must not report ready on the
    winner's answer, or its clients would be served by the other job's encoders."""
    stop = threading.Event()
    other = threading.Thread(target=_answer_pings, args=(endpoint, stop))
    other.start()
    try:
        with pytest.raises(RuntimeError, match="did not start"):
            actor.launch_stand_in(_sleep, endpoint)
        assert actor.process is None and not os.path.exists(actor.deployment_path)
    finally:
        stop.set()
        other.join()
