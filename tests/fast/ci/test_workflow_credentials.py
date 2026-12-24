"""Check both hops of release CI and every local caller of the test runner."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"
TEST_SECRETS = {"HF_TOKEN", "WANDB_API_KEY"}


def test_only_gpu_callers_forward_test_secrets() -> None:
    for path in WORKFLOWS.glob("*.y*ml"):
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        for name, job in workflow["jobs"].items():
            if job.get("uses") not in {"./.github/workflows/pr-test.yml", "./.github/workflows/_run-ci.yml"}:
                continue
            cpu = job["with"].get("cpu_runner") == "true"
            if cpu:
                expected = {}
            elif path.name == "run-ci-file.yml":
                expected = {
                    key: "${{ needs.resolve-file-run.outputs.same_repo == 'true' && secrets." + key + " || '' }}"
                    for key in TEST_SECRETS
                }
            else:
                expected = {key: "${{ secrets." + key + " }}" for key in TEST_SECRETS}
            assert job.get("secrets", {}) == expected, (path.name, name)


def test_only_gpu_execution_receives_optional_test_secrets() -> None:
    for filename in ("pr-test.yml", "_run-ci.yml"):
        workflow = yaml.load((WORKFLOWS / filename).read_text(), Loader=yaml.BaseLoader)
        declared = workflow["on"]["workflow_call"]["secrets"]
        for key in TEST_SECRETS:
            assert declared[key]["required"] == "false"

    jobs = yaml.safe_load((WORKFLOWS / "_run-ci.yml").read_text())["jobs"]
    for name, job in jobs.items():
        assert TEST_SECRETS.isdisjoint(job["env"])
        for key in TEST_SECRETS:
            recipients = [step["name"] for step in job["steps"] if key in step.get("env", {})]
            assert recipients == (["Run tests"] if name == "run" else [])
