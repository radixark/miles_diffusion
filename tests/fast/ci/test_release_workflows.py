"""Exercise the Docker release resolver without a runner or a registry."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])

import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"


@pytest.mark.parametrize(
    "event,version,ref,expected",
    [
        ("push", "", "v1.2.3.post1", "1.2.3.post1"),
        ("workflow_dispatch", "1.2.3", "", "1.2.3"),
        ("workflow_dispatch", "1.2.3rc2", "v1.2.3rc2", "1.2.3rc2"),
        ("workflow_dispatch", "1.2.3", "main", None),
        ("workflow_dispatch", "1.2.3", "v1.2.4", None),
        ("workflow_dispatch", "1.2.3\n1.2.4", "", None),
        ("push", "", "v1.2.3-extra", None),
    ],
)
def test_docker_release_tag(tmp_path: Path, event: str, version: str, ref: str, expected: str | None) -> None:
    job = yaml.safe_load((WORKFLOWS / "release-docker.yml").read_text())["jobs"]["build-and-publish"]
    resolver = next(step for step in job["steps"] if step.get("id") == "resolve")
    output = tmp_path / "outputs"
    result = subprocess.run(
        ["bash", "-ec", resolver["run"]],
        env={
            "GITHUB_EVENT_NAME": event,
            "GITHUB_REF_NAME": ref if event == "push" else "main",
            "INPUT_VERSION": version,
            "INPUT_REF": ref if event == "workflow_dispatch" else "",
            "GITHUB_OUTPUT": str(output),
        },
    )
    if expected is None:
        assert result.returncode != 0
        assert not output.exists()
    else:
        assert result.returncode == 0
        assert output.read_text().splitlines() == [f"version={expected}", f"ref=refs/tags/v{expected}"]


def test_release_writers_use_the_release_environment() -> None:
    for filename, job in (
        ("release-branch-cut.yml", "cut-release-branch"),
        ("bot-cherry-pick.yml", "cherry-pick"),
        ("release-tag.yml", "create-tag"),
        ("release-docker.yml", "build-and-publish"),
    ):
        workflow = yaml.safe_load((WORKFLOWS / filename).read_text())
        assert workflow["jobs"][job]["environment"] == "release"


def test_rolling_images_require_release_approval_on_dispatch() -> None:
    for filename in ("docker-build.yml", "docker-build-cu13.yml"):
        jobs = yaml.safe_load((WORKFLOWS / filename).read_text())["jobs"]
        assert jobs["build-and-push"]["environment"] == (
            "${{ github.event_name == 'workflow_dispatch' && 'release' || 'publish' }}"
        )
