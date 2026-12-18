"""Run the slash-lint gate offline with GitHub's branch activity and comment timestamps."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])

import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[3] / ".github/workflows/bot-slash-lint.yaml"
SHA = "a" * 40
REF = "refs/heads/fix/style"

BEFORE = f"{REF}\t{SHA}\t2026-01-01T00:00:01Z"


@pytest.mark.parametrize(
    "state,repo,activity,allowed",
    [
        ("open", "test/repo", BEFORE, True),
        ("closed", "test/repo", BEFORE, False),
        ("open", "fork/repo", BEFORE, False),
        ("open", "test/repo", f"{REF}\t{SHA}\t2026-01-01T00:00:02Z", False),
        ("open", "test/repo", f"{REF}\t{SHA}\t2026-01-01T00:00:03Z", False),
        ("open", "test/repo", f"{REF}\t{'b' * 40}\t2026-01-01T00:00:01Z", False),
        ("open", "test/repo", f"refs/heads/other\t{SHA}\t2026-01-01T00:00:01Z", False),
        ("open", "test/repo", f"{REF}\t{SHA}\tinvalid", False),
        ("open", "test/repo", "", False),
    ],
)
def test_slash_lint_gate(tmp_path: Path, state: str, repo: str, activity: str, allowed: bool) -> None:
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["slash_lint_codebase"]["steps"]
    gate = next(step for step in steps if step.get("id") == "gate")
    output = tmp_path / "outputs"
    stub = """
    gh() {
        case "$*" in
            "api repos/test/repo/pulls/42 "*) echo "$PULL" ;;
            *"repos/test/repo/activity "*"ref=refs/heads/fix/style "*) echo "$ACTIVITY" ;;
            *) return 1 ;;
        esac
    }
    """
    result = subprocess.run(
        ["bash", "-ec", stub + gate["run"]],
        env={
            "REPO": "test/repo",
            "PR_NUMBER": "42",
            "PULL": f"{state}\t{repo}\t{SHA}\tfix/style",
            "ACTIVITY": activity,
            "COMMENT_AT": "2026-01-01T00:00:02Z",
            "GITHUB_OUTPUT": str(output),
        },
    )
    if allowed:
        assert result.returncode == 0
        assert gate["env"]["COMMENT_AT"] == "${{ github.event.comment.created_at }}"
        assert output.read_text().splitlines() == [f"head_sha={SHA}", "head_ref=fix/style"]
    else:
        assert result.returncode != 0
        assert not output.exists()


def test_slash_lint_checks_permission_before_checkout() -> None:
    workflow = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)
    assert workflow["on"]["issue_comment"]["types"] == ["created"]
    steps = workflow["jobs"]["slash_lint_codebase"]["steps"]
    assert "getCollaboratorPermissionLevel" in steps[0]["with"]["script"]
    checkout = next(step for step in steps if step.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"]["ref"] == "${{ steps.gate.outputs.head_sha }}"
    assert checkout["with"]["persist-credentials"] == "false"
