"""`_cvd_export` turns the recipe's device list into a `ray start` prefix:

    unset        -> ""                                     inherit the environment
    "4,5,2", 3   -> "export CUDA_VISIBLE_DEVICES=4,5,2 && " pin the raylet
    "0,1",   5   -> AssertionError                          ray would hand out unknown ids
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])

import json
import re
import shlex
import socket
import subprocess
import traceback

import pytest

from miles.utils.external_utils import command_utils as commands
from miles.utils.external_utils.command_utils import ExecuteTrainConfig, _cvd_export


def test_unset_inherits_the_environment():
    assert _cvd_export(ExecuteTrainConfig(), num_gpus_per_node=4) == ""


def test_set_exports_for_ray_start():
    config = ExecuteTrainConfig(cuda_visible_devices="4,5,2")
    assert _cvd_export(config, num_gpus_per_node=3) == "export CUDA_VISIBLE_DEVICES=4,5,2 && "


def test_count_mismatch_is_rejected():
    config = ExecuteTrainConfig(cuda_visible_devices="0,1")
    with pytest.raises(AssertionError, match="lists 2 GPU"):
        _cvd_export(config, num_gpus_per_node=5)


@pytest.mark.parametrize("value", [None, "0", "1"])
def test_nvls_setting_is_passed_through_and_never_forced(monkeypatch, value):
    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("MILES_SCRIPT_ENABLE_RAY_SUBMIT", "1")
    if value is None:
        monkeypatch.delenv("NCCL_NVLS_ENABLE", raising=False)
    else:
        monkeypatch.setenv("NCCL_NVLS_ENABLE", value)
    executed = []
    monkeypatch.setattr(commands, "exec_command", lambda command, **kwargs: executed.append(command))

    commands.execute_train(train_args="", num_gpus_per_node=1)

    submit = next(command for command in executed if "ray job submit" in command)
    runtime_env = next(t for t in shlex.split(submit) if t.startswith("--runtime-env-json="))
    assert json.loads(runtime_env.split("=", 1)[1])["env_vars"].get("NCCL_NVLS_ENABLE") == value


@pytest.mark.parametrize("redact_env_vars", [(), ("TEST_RM_KEY",)])
@pytest.mark.parametrize("submit_fails", [False, True])
def test_submit_logs_only_selected_env_values_redacted(monkeypatch, capsys, redact_env_vars, submit_fails):
    monkeypatch.delenv("TEST_RM_KEY", raising=False)
    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("MILES_SCRIPT_ENABLE_RAY_SUBMIT", "1")
    monkeypatch.setenv("NCCL_DEBUG", "INFO")
    submitted_envs = []

    def read_env(command):
        tokens = shlex.split(command)
        return json.loads(next(t.split("=", 1)[1] for t in tokens if t.startswith("--runtime-env-json=")))["env_vars"]

    def execute(argv, **kwargs):
        command = argv[2]
        if "ray job submit" not in command:
            return subprocess.CompletedProcess(argv, 0)
        env = read_env(command)
        assert env["TEST_RM_KEY"] == "test-secret-not-for-logs"
        submitted_envs.append(env)
        if submit_fails:
            raise subprocess.CalledProcessError(7, argv, output="job output", stderr="job error")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", execute)
    kwargs = dict(
        train_args="--custom-api-rm-config unused.yaml --rm-type custom_api",
        num_gpus_per_node=1,
        config=ExecuteTrainConfig(extra_env_vars='{"TEST_RM_KEY": "test-secret-not-for-logs"}'),
        extra_env_vars={"TEST_RM_KEY": "overridden-secret", "OTHER_API_KEY": "unselected-test-value"},
        redact_env_vars=redact_env_vars,
    )
    if submit_fails:
        with pytest.raises(subprocess.CalledProcessError) as error:
            commands.execute_train(**kwargs)
        assert error.value.returncode == 7
        assert (error.value.stdout, error.value.stderr) == ("job output", "job error")
    else:
        commands.execute_train(**kwargs)
    assert len(submitted_envs) == 1
    output = capsys.readouterr().out
    log_lines = [line for line in output.splitlines() if line.startswith("EXEC:") and "ray job submit" in line]
    assert len(log_lines) == 1
    log_cmd = log_lines[0].removeprefix("EXEC: ")
    logged_env = read_env(log_cmd)
    expected_env = dict(submitted_envs[0])
    if redact_env_vars:
        expected_env["TEST_RM_KEY"] = "***"
        assert "test-secret-not-for-logs" not in output
        if submit_fails:
            assert "test-secret-not-for-logs" not in repr(error.value)
            assert "test-secret-not-for-logs" not in "".join(traceback.format_exception(error.value))
    if submit_fails:
        assert error.value.cmd == ["bash", "-c", log_cmd]
    assert logged_env == expected_env
    assert logged_env["NCCL_DEBUG"] == "INFO"
    assert logged_env["OTHER_API_KEY"] == "unselected-test-value"
    assert "overridden-secret" not in output


@pytest.mark.parametrize(
    "train_args, port",
    [
        ("--num-rollout 1", None),
        ("--use-output-store --output-store-mooncake-master 10.0.0.1:50051", 50051),
        ("--output-store-mooncake-master [fd00::1]:50052 --use-output-store", 50052),
    ],
)
def test_output_store_master_port_comes_from_the_train_args(train_args, port):
    assert commands._output_store_master_port(train_args) == port


def test_output_store_without_a_master_is_rejected_before_the_job():
    with pytest.raises(ValueError, match="needs --output-store-mooncake-master"):
        commands._output_store_master_port("--use-output-store")


def test_start_mooncake_master_kills_the_old_master_but_not_its_own_shell(monkeypatch):
    commands_run = []
    monkeypatch.setattr(commands, "exec_command", lambda cmd, **kwargs: commands_run.append(cmd))
    with socket.socket() as listening:
        listening.bind(("127.0.0.1", 0))
        listening.listen()
        port = listening.getsockname()[1]
        commands.start_mooncake_master(port)
    kill, start = commands_run
    pattern = re.match(r"pkill -f '([^']*)'", kill).group(1)
    assert re.search(pattern, f"/envs/bin/python /envs/bin/mooncake_master --rpc_port {port} --metrics_port 0")
    assert re.search(pattern, f"/envs/mooncake/mooncake_master --rpc_port {port} --metrics_port 0")
    assert not re.search(pattern, f"/envs/mooncake/mooncake_master --rpc_port {port}0 --metrics_port 0")
    assert not re.search(pattern, kill)
    assert f"setsid mooncake_master --rpc_port {port} " in start
