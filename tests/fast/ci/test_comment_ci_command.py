"""Unit tests for PR comment CI commands, single-file rerun resolver, and close cancellation."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import datetime
import importlib.util
import io
import json
import re
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
import yaml

from tests.ci import file_run

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github/workflows"
POLICY_PATH = WORKFLOWS / "policies/comment-command-access.json"
SCRIPT_PATH = WORKFLOWS / "scripts/comment_ci_command.py"
CANCEL_SCRIPT_PATH = WORKFLOWS / "scripts/cancel_merged_file_ci.py"

SHA = "a" * 40
OTHER_SHA = "b" * 40
FORK_REPO_ID = 987654321
PINNED_ACTION_PATTERN = re.compile(r"^[^@]+@[0-9a-f]{40}$")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cmd = _load_module("comment_ci_command", SCRIPT_PATH)
cancel_mod = _load_module("cancel_merged_file_ci", CANCEL_SCRIPT_PATH)


def _event(
    body: str,
    *,
    pull_number: int = 501,
    actor_id: int = 42,
    actor_login: str = "maint",
    user_type: str = "User",
    author_association: str = "MEMBER",
    action: str = "created",
    comment_id: int = 777,
    repo_id: int = cmd.REPOSITORY_ID,
    repo_name: str = cmd.REPOSITORY,
    sender_id: int | None = None,
):
    return {
        "action": action,
        "repository": {"id": repo_id, "full_name": repo_name},
        "issue": {"number": pull_number, "pull_request": {"url": "https://api.github.com/pulls/501"}},
        "comment": {
            "id": comment_id,
            "body": body,
            "author_association": author_association,
            "user": {"id": actor_id, "login": actor_login, "type": user_type},
        },
        "sender": {"id": actor_id if sender_id is None else sender_id},
    }


def _pull(
    *,
    pull_number: int = 501,
    state: str = "open",
    head_sha: str = SHA,
    head_repo_id: int = cmd.REPOSITORY_ID,
    head_owner: str = "radixark",
    head_ref: str = "feat/demo",
    body: str = "",
    labels: list[str] | None = None,
):
    return {
        "number": pull_number,
        "state": state,
        "body": body,
        "labels": [{"name": label} for label in (labels or [])],
        "base": {"repo": {"id": cmd.REPOSITORY_ID, "full_name": cmd.REPOSITORY}},
        "head": {
            "sha": head_sha,
            "ref": head_ref,
            "repo": {"id": head_repo_id, "owner": {"login": head_owner}},
        },
    }


def _review(
    review_id: int,
    state: str,
    *,
    user_id: int = 42,
    login: str = "maint",
    commit_id: str = SHA,
    user_type: str = "User",
):
    return {
        "id": review_id,
        "state": state,
        "commit_id": commit_id,
        "user": {"id": user_id, "login": login, "type": user_type},
    }


def _run(
    run_id: int,
    run_number: int,
    workflow_path: str,
    *,
    status: str = "completed",
    conclusion: str = "failure",
    head_sha: str = SHA,
    head_repo_id: int = cmd.REPOSITORY_ID,
    head_ref: str = "feat/demo",
    pull_numbers: list[int] | None = None,
):
    return {
        "id": run_id,
        "run_number": run_number,
        "path": workflow_path,
        "event": "pull_request",
        "status": status,
        "conclusion": conclusion,
        "head_sha": head_sha,
        "head_branch": head_ref,
        "head_repository": {"id": head_repo_id},
        "pull_requests": [{"number": n} for n in (pull_numbers if pull_numbers is not None else [501])],
    }


class FakeAPI:
    def __init__(
        self,
        *,
        pull=None,
        pulls_sequence=None,
        permissions=None,
        reviews=None,
        runs_by_workflow=None,
        head_pulls=None,
        started_at: str = "2026-12-23T10:00:00Z",
    ):
        self.pull = pull or _pull()
        self.pulls_sequence = list(pulls_sequence) if pulls_sequence is not None else None
        self.permissions = dict(permissions) if permissions is not None else {"maint": ("write", 42)}
        self.reviews = list(reviews) if reviews is not None else []
        self.runs_by_workflow = runs_by_workflow or {}
        self.head_pulls = head_pulls
        self.started_at = started_at
        self.reran_run_ids: list[int] = []
        self.dispatches: list[tuple[str, str, dict]] = []
        self.reactions: list[tuple[int, str]] = []
        self.created_comments: list[tuple[int, str]] = []
        self.updated_comments: list[tuple[int, str]] = []
        self.permission_calls: int = 0

    def get_pull(self, pull_number):
        if self.pulls_sequence is not None:
            return self.pulls_sequence.pop(0)
        return self.pull

    def get_permission(self, actor_login):
        self.permission_calls += 1
        entry = self.permissions.get(actor_login)
        if entry == 404:
            raise cmd.CommentCommandError(f"GitHub API returned HTTP 404 for GET /collaborators/{actor_login}")
        if entry is None:
            return {"permission": "read", "user": {"id": 9999}}
        perm, uid = entry
        return {"permission": perm, "user": {"id": uid}}

    def list_pull_reviews(self, pull_number):
        return list(self.reviews)

    def list_workflow_runs(self, workflow_file, head_sha):
        return list(self.runs_by_workflow.get(workflow_file, []))

    def list_pulls_for_head(self, owner_login, head_ref):
        if self.head_pulls is not None:
            return list(self.head_pulls)
        return [self.pull]

    def rerun_failed_jobs(self, run_id):
        self.reran_run_ids.append(run_id)

    def create_workflow_dispatch(self, workflow_file, ref, inputs):
        self.dispatches.append((workflow_file, ref, dict(inputs)))
        return f"https://github.com/{cmd.REPOSITORY}/actions/runs/9001"

    def add_comment_reaction(self, comment_id, content):
        self.reactions.append((comment_id, content))

    def create_issue_comment(self, pull_number, body):
        self.created_comments.append((pull_number, body))
        return 8888

    def update_issue_comment(self, comment_id, body):
        self.updated_comments.append((comment_id, body))

    def get_workflow_run(self, run_id):
        return {"id": run_id, "run_started_at": self.started_at}


def test_parse_command_accepts_valid_commands_and_ignores_prose():
    assert cmd.parse_command("  /rerun-failed-ci \n") == cmd.RerunFailedCI()
    assert cmd.parse_command("/rerun-test tests/fast/ci/test_ci_register.py") == cmd.RunTestFile(
        "tests/fast/ci/test_ci_register.py"
    )
    assert cmd.parse_command("looks good to me!") is None


@pytest.mark.parametrize(
    "body",
    [
        "/rerun-failed-ci extra",
        "/rerun-test",
        "/rerun-test tests/fast/ci/test_ci_register.py extra",
        "/rerun-test ../secret/test_x.py",
        "/rerun-test tests/fast/ci/not_a_test.py",
        "/rerun-test tests/unknown/test_x.py",
        "please /rerun-failed-ci",
    ],
)
def test_parse_command_rejects_malformed_markers(body: str):
    with pytest.raises(cmd.CommentCommandError):
        cmd.parse_command(body)


def test_load_repo_policy_requires_live_write_or_admin_permission():
    policy = cmd.load_policy(POLICY_PATH)

    # Prior contributor with read permission is denied (no author_association bypass).
    api_contrib = FakeAPI(permissions={"ext": ("read", 77)})
    with pytest.raises(cmd.CommentCommandError, match="not authorized"):
        cmd.authorize_policy(
            _event("/rerun-failed-ci", actor_id=77, actor_login="ext", author_association="CONTRIBUTOR"),
            policy,
            api_contrib,
        )
    assert api_contrib.permission_calls == 1

    # Write permission passes via live permission lookup.
    api_write = FakeAPI(permissions={"maint": ("write", 42)})
    pull_num, actor_id, request, spec = cmd.authorize_policy(
        _event("/rerun-failed-ci", actor_id=42, actor_login="maint", author_association="NONE"),
        policy,
        api_write,
    )
    assert (pull_num, actor_id, request, spec.capability) == (501, 42, cmd.RerunFailedCI(), "actions")
    assert api_write.permission_calls == 1


def test_parse_event_rejects_bots_wrong_repo_and_sender_mismatch():
    with pytest.raises(cmd.CommentCommandError, match="human"):
        cmd.parse_event(_event("/rerun-failed-ci", user_type="Bot"))
    with pytest.raises(cmd.CommentCommandError, match="repository"):
        cmd.parse_event(_event("/rerun-failed-ci", repo_id=1))
    with pytest.raises(cmd.CommentCommandError, match="sender"):
        cmd.parse_event(_event("/rerun-failed-ci", sender_id=999))


def test_rerun_failed_ci_reruns_only_latest_failed_allowlisted_runs():
    policy = cmd.load_policy(POLICY_PATH)
    api = FakeAPI(
        runs_by_workflow={
            "pre-commit.yml": [
                _run(10, 1, ".github/workflows/pre-commit.yml", conclusion="failure"),
                _run(11, 2, ".github/workflows/pre-commit.yml", conclusion="success"),
            ],
            "pr-test.yml": [
                _run(20, 1, ".github/workflows/pr-test.yml", conclusion="cancelled"),
                _run(21, 2, ".github/workflows/pr-test.yml", conclusion="failure"),
            ],
        }
    )
    result = cmd.process_event(_event("/rerun-failed-ci"), policy, api)
    assert result["decision"] == "ALLOW_RERUN_REQUESTED"
    assert result["workflow_run_ids"] == [21]
    assert api.reran_run_ids == [21]


def test_rerun_failed_ci_fork_accepts_empty_pull_requests_and_rejects_ambiguous_head():
    policy = cmd.load_policy(POLICY_PATH)
    fork_pull = _pull(head_repo_id=FORK_REPO_ID, head_owner="ext")
    api = FakeAPI(
        pull=fork_pull,
        runs_by_workflow={
            "pr-test.yml": [
                _run(
                    30,
                    1,
                    ".github/workflows/pr-test.yml",
                    head_repo_id=FORK_REPO_ID,
                    pull_numbers=[],
                )
            ]
        },
    )
    result = cmd.process_event(_event("/rerun-failed-ci"), policy, api)
    assert result["workflow_run_ids"] == [30]
    assert api.reran_run_ids == [30]

    api_ambig = FakeAPI(pull=fork_pull, head_pulls=[fork_pull, _pull(pull_number=502, head_repo_id=FORK_REPO_ID)])
    with pytest.raises(cmd.CommentCommandError, match="exactly one pull request"):
        cmd.process_event(_event("/rerun-failed-ci"), policy, api_ambig)


def test_rerun_failed_ci_aborts_if_head_changes_before_rerun():
    policy = cmd.load_policy(POLICY_PATH)
    api = FakeAPI(
        pulls_sequence=[_pull(head_sha=SHA), _pull(head_sha=OTHER_SHA)],
        runs_by_workflow={"pr-test.yml": [_run(40, 1, ".github/workflows/pr-test.yml")]},
    )
    with pytest.raises(cmd.CommentCommandError, match="head changed"):
        cmd.process_event(_event("/rerun-failed-ci"), policy, api)
    assert api.reran_run_ids == []


def test_rerun_test_fork_requires_exact_head_write_approval():
    policy = cmd.load_policy(POLICY_PATH)
    fork_pull = _pull(head_repo_id=FORK_REPO_ID, head_owner="ext", head_sha=SHA)
    event = _event("/rerun-test tests/fast/ci/test_ci_register.py")

    # Unapproved fork PR is rejected.
    with pytest.raises(cmd.CommentCommandError, match="exact current head commit"):
        cmd.process_event(event, policy, FakeAPI(pull=fork_pull, reviews=[]))

    # Stale approval on an earlier SHA (e.g., after a racing force-push) is rejected.
    with pytest.raises(cmd.CommentCommandError, match="exact current head commit"):
        cmd.process_event(
            event, policy, FakeAPI(pull=fork_pull, reviews=[_review(1, "APPROVED", commit_id=OTHER_SHA)])
        )

    # Dismissed or bot-only approvals are rejected.
    with pytest.raises(cmd.CommentCommandError, match="exact current head commit"):
        cmd.process_event(
            event,
            policy,
            FakeAPI(
                pull=fork_pull,
                reviews=[
                    _review(1, "APPROVED", user_id=1, login="bot[bot]", user_type="Bot"),
                    _review(2, "APPROVED"),
                    _review(3, "DISMISSED"),
                ],
                permissions={"maint": ("write", 42), "bot[bot]": 404},
            ),
        )

    # Active write/admin approval on the exact head SHA succeeds.
    api_ok = FakeAPI(
        pull=fork_pull,
        reviews=[_review(1, "CHANGES_REQUESTED"), _review(2, "APPROVED", commit_id=SHA)],
        permissions={"maint": ("write", 42)},
    )
    result = cmd.process_event(event, policy, api_ok)
    assert result["decision"] == "ALLOW_FILE_RUN_DISPATCHED"


def test_rerun_test_dispatches_with_trusted_pr_body_pins_and_ignores_html_comments():
    policy = cmd.load_policy(POLICY_PATH)
    body = (
        "<!--\nci-sglang-repo: evil/sglang\nci-image-tag: hidden-tag\n-->\n"
        "ci-image-tag: pr-501\n"
        "ci-sglang-pr: #1234\n"
        "ci-sglang-repo: radixark/sglang\n"
    )
    api = FakeAPI(pull=_pull(body=body))
    event = _event("/rerun-test tests/fast/ci/test_ci_register.py")
    result = cmd.process_event(event, policy, api)
    assert result["decision"] == "ALLOW_FILE_RUN_DISPATCHED"
    assert api.dispatches == [
        (
            "run-ci-file.yml",
            "main",
            {
                "pull_number": "501",
                "head_sha": SHA,
                "test_file": "tests/fast/ci/test_ci_register.py",
                "ci_image_tag": "pr-501",
                "ci_sglang_pr": "#1234",
                "ci_sglang_repo": "radixark/sglang",
            },
        )
    ]

    ack = cmd.acknowledge_event(event, api)
    assert ack["decision"] == "ALLOW_SUCCESS_REACTION_CONFIRMED"
    assert api.reactions == [(777, "+1")]


@pytest.mark.parametrize(
    ("body", "expected_error"),
    [
        ("ci-image-tag: bad/image:tag\n", "ci-image-tag"),
        ("ci-sglang-repo: attacker/sglang\n", "ci-sglang-repo"),
        ("ci-sglang-pr: --upload-pack=evil\n", "ci-sglang-pr"),
    ],
)
def test_rerun_test_rejects_untrusted_or_invalid_pr_body_pins(body: str, expected_error: str):
    policy = cmd.load_policy(POLICY_PATH)
    api = FakeAPI(pull=_pull(body=body))
    with pytest.raises(cmd.CommentCommandError, match=expected_error):
        cmd.process_event(_event("/rerun-test tests/fast/ci/test_ci_register.py"), policy, api)


def test_announce_and_report_file_run_lifecycle(monkeypatch):
    fixed_now = datetime.datetime(2026, 12, 23, 10, 2, 5, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(cmd, "_utc_now", lambda: fixed_now)

    api = FakeAPI(pull=_pull(), started_at="2026-12-23T10:00:00Z")
    status = cmd.FileRunStatus(
        pull_number=501,
        test_file="tests/fast/ci/test_ci_register.py",
        run_id=9001,
        suite="stage-a-cpu",
        resolve_result="success",
        execute_result="success",
    )
    announced = cmd.announce_file_run(
        api,
        status,
        head_sha=SHA,
        overrides={"ci_image_tag": "pr-501", "ci_sglang_repo": "sgl-project/sglang", "ci_sglang_pr": "#42"},
    )
    assert announced["comment_id"] == 8888
    assert announced["same_repo"] is True
    assert "⏳ `tests/fast/ci/test_ci_register.py` is **running**" in api.created_comments[0][1]
    assert "Overrides: `ci_image_tag=pr-501`, `ci_sglang_repo=sgl-project/sglang`, `ci_sglang_pr=#42`" in (
        api.created_comments[0][1]
    )

    # Fork PR without overrides announces with same_repo=False; fork PR with overrides is rejected.
    api_fork = FakeAPI(pull=_pull(head_repo_id=FORK_REPO_ID, head_owner="ext"), started_at="2026-12-23T10:00:00Z")
    announced_fork = cmd.announce_file_run(api_fork, status, head_sha=SHA)
    assert announced_fork["same_repo"] is False
    with pytest.raises(cmd.CommentCommandError, match="Fork PRs cannot use CI dependency or image overrides"):
        cmd.announce_file_run(api_fork, status, head_sha=SHA, overrides={"ci_sglang_pr": "#42"})

    reported = cmd.report_file_run(api, status, 8888)
    assert reported["decision"] == "FILE_RUN_PASSED"
    assert reported["duration"] == "2m05s"
    assert "✅ `tests/fast/ci/test_ci_register.py` **passed** on `stage-a-cpu` in 2m05s" in api.updated_comments[0][1]

    # Invalid dispatch override fails before posting.
    with pytest.raises(cmd.CommentCommandError, match="ci_sglang_repo"):
        cmd.announce_file_run(api, status, head_sha=SHA, overrides={"ci_sglang_repo": "evil/sglang"})

    # Stale SHA posts did-not-start comment and fails.
    api_stale = FakeAPI(pull=_pull(head_sha=OTHER_SHA))
    with pytest.raises(cmd.CommentCommandError, match="no longer the PR head"):
        cmd.announce_file_run(api_stale, status, head_sha=SHA)
    assert "**did not start**" in api_stale.created_comments[0][1]

    # Closed PR posts did-not-start comment and fails.
    api_closed = FakeAPI(pull=_pull(state="closed"))
    with pytest.raises(cmd.CommentCommandError, match="PR is closed"):
        cmd.announce_file_run(api_closed, status, head_sha=SHA)
    assert "**did not start**" in api_closed.created_comments[0][1]


def test_file_run_resolves_cpu_and_cuda_files_in_repo():
    cpu_plan = file_run.resolve_file_run("tests/fast/ci/test_ci_register.py", "latest", ROOT)
    assert cpu_plan["hw"] == "cpu"
    assert cpu_plan["suite"] == "stage-a-cpu"
    assert cpu_plan["runs_on"] == ""
    assert "--test-file tests/fast/ci/test_ci_register.py" in cpu_plan["execute_command"]

    cuda_plan = file_run.resolve_file_run(
        "tests/e2e/short/test_sd3_ocr_grpo_2xGPU.py",
        "pr-501",
        ROOT,
    )
    assert cuda_plan["hw"] == "cuda"
    assert cuda_plan["suite"] == "stage-c-3-gpu-h200"
    assert json.loads(cuda_plan["runs_on"]) == ["h200", "3gpu"]
    assert cuda_plan["container_image"] == "radixark/miles_diffusion:pr-501"
    assert "--test-file tests/e2e/short/test_sd3_ocr_grpo_2xGPU.py" in cuda_plan["execute_command"]


def test_file_run_rejects_unregistered_disabled_symlinked_and_unbounded_timeout(tmp_path: Path):
    (tmp_path / "tests/ci").mkdir(parents=True)
    (tmp_path / "tests/fast").mkdir(parents=True)
    (tmp_path / "tests/ci/labels.py").write_text('KNOWN_LABELS: dict[str, str] = {"basic": "b"}\n')
    (tmp_path / "tests/ci/run_suite.py").write_text(
        'import argparse\np = argparse.ArgumentParser()\np.add_argument("--test-file")\n'
    )
    (tmp_path / "tests/fast/test_unreg.py").write_text("def test_x(): pass\n")
    (tmp_path / "tests/fast/test_disabled.py").write_text(
        "from tests.ci.ci_register import register_cpu_ci\n"
        'register_cpu_ci(est_time=1, suite="stage-a-cpu", disabled="flaky")\n'
    )
    (tmp_path / "tests/fast/test_huge.py").write_text(
        "from tests.ci.ci_register import register_cpu_ci\n" 'register_cpu_ci(est_time=100000, suite="stage-a-cpu")\n'
    )

    with pytest.raises(file_run.FileRunError, match="no CI registration"):
        file_run.resolve_file_run("tests/fast/test_unreg.py", "latest", tmp_path)
    with pytest.raises(file_run.FileRunError, match="disabled: flaky"):
        file_run.resolve_file_run("tests/fast/test_disabled.py", "latest", tmp_path)
    with pytest.raises(file_run.FileRunError, match="single-file rerun limit"):
        file_run.resolve_file_run("tests/fast/test_huge.py", "latest", tmp_path)

    target = tmp_path / "outside.py"
    target.write_text("def test_x(): pass\n")
    (tmp_path / "tests/fast/test_link.py").symlink_to(target)
    with pytest.raises(file_run.FileRunError, match="must not be a symlink"):
        file_run.resolve_file_run("tests/fast/test_link.py", "latest", tmp_path)


def test_run_suite_test_file_list_only_selects_exact_file():
    result = subprocess.run(
        [
            sys.executable,
            "tests/ci/run_suite.py",
            "--hw",
            "cpu",
            "--suite",
            "stage-a-cpu",
            "--test-file",
            "tests/fast/ci/test_ci_register.py",
            "--nightly",
            "--match-all-labels",
            "--list-only",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Enabled 1 test(s)" in result.stdout
    assert "tests/fast/ci/test_ci_register.py" in result.stdout

    missing = subprocess.run(
        [
            sys.executable,
            "tests/ci/run_suite.py",
            "--hw",
            "cpu",
            "--suite",
            "stage-a-cpu",
            "--test-file",
            "tests/fast/ci/test_does_not_exist.py",
            "--list-only",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert missing.returncode != 0
    assert "not enabled in this suite" in missing.stderr


def test_cancel_closed_file_ci_cancels_on_both_merged_and_unmerged_close(tmp_path: Path):
    def fake_request(path: str, *, method: str = "GET"):
        if method == "POST":
            if path.endswith("/103/cancel"):
                raise urllib.error.HTTPError(path, 409, "Conflict", {}, io.BytesIO(b""))
            return None
        if path.endswith("/runs/103"):
            return {"status": "completed"}
        if "status=queued" in path:
            return {
                "total_count": 2,
                "workflow_runs": [
                    {
                        "id": 101,
                        "path": ".github/workflows/run-ci-file.yml",
                        "event": "workflow_dispatch",
                        "status": "queued",
                        "display_title": "/rerun-test tests/fast/ci/test_ci_register.py (PR #501)",
                    },
                    {
                        "id": 102,
                        "path": ".github/workflows/run-ci-file.yml",
                        "event": "workflow_dispatch",
                        "status": "queued",
                        "display_title": "/rerun-test tests/fast/ci/test_ci_register.py (PR #999)",
                    },
                ],
            }
        if "status=in_progress" in path:
            return {
                "total_count": 2,
                "workflow_runs": [
                    {
                        "id": 103,
                        "path": ".github/workflows/run-ci-file.yml",
                        "event": "workflow_dispatch",
                        "status": "in_progress",
                        "display_title": "/rerun-test tests/e2e/short/test_sd3_ocr_grpo_2xGPU.py (PR #501)",
                    },
                    {
                        "id": 104,
                        "path": ".github/workflows/run-ci-file.yml",
                        "event": "workflow_dispatch",
                        "status": "in_progress",
                        "display_title": "/rerun-test tests/fast/ci/test_slash_lint.py (PR #501)",
                    },
                ],
            }
        return {"total_count": 0, "workflow_runs": []}

    output_file = tmp_path / "github_output"
    event = {
        "action": "closed",
        "number": 501,
        "repository": {"full_name": cmd.REPOSITORY},
        "pull_request": {"merged": True},
    }
    cancelled = cancel_mod.cancel_closed_file_runs(event, request=fake_request, output_path=output_file)
    assert cancelled == [101, 104]
    assert output_file.read_text().strip() == "queued=[101]"

    # Unmerged close also cancels active runs.
    event_unmerged = {**event, "pull_request": {"merged": False}}
    assert cancel_mod.cancel_closed_file_runs(event_unmerged, request=fake_request) == [101, 104]


def test_workflow_contracts_pin_all_actions_and_gate_docker_login():
    for filename in ("comment-ci-command.yml", "run-ci-file.yml", "cancel-merged-file-ci.yml"):
        workflow = yaml.load((WORKFLOWS / filename).read_text(), Loader=yaml.BaseLoader)
        for job in workflow["jobs"].values():
            for step in job.get("steps", []):
                uses = step.get("uses", "")
                if uses:
                    assert PINNED_ACTION_PATTERN.fullmatch(uses), (filename, step["name"], uses)
                if uses.startswith("actions/checkout@"):
                    assert step["with"]["persist-credentials"] == "false"

    run_file = yaml.load((WORKFLOWS / "run-ci-file.yml").read_text(), Loader=yaml.BaseLoader)
    assert "queue" not in run_file["concurrency"]
    resolve_steps = run_file["jobs"]["resolve-file-run"]["steps"]
    docker_login = next(step for step in resolve_steps if step.get("uses", "").startswith("docker/login-action@"))
    assert "same_repo == 'true'" in docker_login["if"]
    assert "secrets." not in docker_login["if"]

    # GitHub Actions forbids referencing secrets.* inside any job or step `if:` expression.
    for path in WORKFLOWS.glob("*.y*ml"):
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        for job_name, job in (workflow.get("jobs") or {}).items():
            job_if = str(job.get("if", ""))
            assert "secrets." not in job_if, (path.name, job_name, job_if)
            for step in job.get("steps", []):
                step_if = str(step.get("if", ""))
                assert "secrets." not in step_if, (path.name, job_name, step.get("name"), step_if)


def test_rerun_test_rejects_fork_pr_body_dependency_overrides():
    policy = cmd.load_policy(POLICY_PATH)
    fork_pull = _pull(
        head_repo_id=FORK_REPO_ID,
        head_owner="ext",
        head_sha=SHA,
        body="ci-sglang-pr: #99999\n",
    )
    api = FakeAPI(
        pull=fork_pull,
        reviews=[_review(1, "APPROVED", commit_id=SHA)],
        permissions={"maint": ("write", 42)},
    )
    with pytest.raises(cmd.CommentCommandError, match="fork PRs cannot override"):
        cmd.process_event(_event("/rerun-test tests/fast/ci/test_ci_register.py"), policy, api)
    assert api.dispatches == []


def test_rerun_failed_ci_ignores_same_sha_runs_on_other_branches_or_forks():
    policy = cmd.load_policy(POLICY_PATH)
    api = FakeAPI(
        runs_by_workflow={
            "pr-test.yml": [
                _run(31, 1, ".github/workflows/pr-test.yml", head_ref="other-branch", pull_numbers=[999]),
                _run(32, 2, ".github/workflows/pr-test.yml", head_repo_id=FORK_REPO_ID, pull_numbers=[]),
                _run(33, 3, ".github/workflows/pr-test.yml", conclusion="failure"),
            ]
        }
    )
    result = cmd.process_event(_event("/rerun-failed-ci"), policy, api)
    assert result["workflow_run_ids"] == [33]
    assert api.reran_run_ids == [33]


def test_fork_branch_reuse_with_older_closed_pr_at_different_sha_is_allowed():
    policy = cmd.load_policy(POLICY_PATH)
    closed_older = _pull(pull_number=400, state="closed", head_repo_id=FORK_REPO_ID, head_owner="ext", head_sha=OTHER_SHA)
    open_current = _pull(pull_number=501, state="open", head_repo_id=FORK_REPO_ID, head_owner="ext", head_sha=SHA)
    api = FakeAPI(
        pull=open_current,
        head_pulls=[closed_older, open_current],
        reviews=[_review(1, "APPROVED", commit_id=SHA)],
        runs_by_workflow={
            "pr-test.yml": [
                _run(55, 1, ".github/workflows/pr-test.yml", head_repo_id=FORK_REPO_ID, pull_numbers=[])
            ]
        },
    )
    assert cmd.process_event(_event("/rerun-failed-ci"), policy, api)["workflow_run_ids"] == [55]
    assert cmd.process_event(_event("/rerun-test tests/fast/ci/test_ci_register.py"), policy, api)["decision"] == (
        "ALLOW_FILE_RUN_DISPATCHED"
    )


def test_file_run_rejects_legacy_run_suite_without_test_file_flag(tmp_path: Path):
    (tmp_path / "tests/ci").mkdir(parents=True)
    (tmp_path / "tests/fast").mkdir(parents=True)
    (tmp_path / "tests/ci/labels.py").write_text('KNOWN_LABELS: dict[str, str] = {"basic": "b"}\n')
    (tmp_path / "tests/ci/run_suite.py").write_text(
        'import argparse\np = argparse.ArgumentParser()\np.add_argument("--suite")\n'
    )
    (tmp_path / "tests/fast/test_ok.py").write_text(
        "from tests.ci.ci_register import register_cpu_ci\n" 'register_cpu_ci(est_time=1, suite="stage-a-cpu")\n'
    )
    with pytest.raises(file_run.FileRunError, match="does not support --test-file"):
        file_run.resolve_file_run("tests/fast/test_ok.py", "latest", tmp_path)


def test_cancel_closed_file_ci_rescans_when_active_list_shifts_across_pages():
    target_run = {
        "id": 9999,
        "path": ".github/workflows/run-ci-file.yml",
        "event": "workflow_dispatch",
        "status": "queued",
        "display_title": "/rerun-test tests/fast/ci/test_ci_register.py (PR #501)",
    }
    other_runs = [
        {
            "id": i,
            "path": ".github/workflows/run-ci-file.yml",
            "event": "workflow_dispatch",
            "status": "queued",
            "display_title": f"/rerun-test tests/fast/ci/test_ci_register.py (PR #{600 + i})",
        }
        for i in range(1, 101)
    ]
    queued_calls = {"n": 0}
    cancelled_ids: list[int] = []

    def fake_request(path: str, *, method: str = "GET"):
        if method == "POST":
            run_id = int(path.split("/")[-2])
            cancelled_ids.append(run_id)
            return None
        if "status=queued" not in path:
            return {"total_count": 0, "workflow_runs": []}
        queued_calls["n"] += 1
        # Call 1 (page 1): 100 other runs, total=101 (target is at index 100).
        if queued_calls["n"] == 1:
            return {"total_count": 101, "workflow_runs": other_runs}
        # Call 2 (page 2): run #1 finished in the meantime, shifting target into page 1; total drops to 100.
        if queued_calls["n"] == 2:
            return {"total_count": 100, "workflow_runs": []}
        # Call 3 (rescan page 1): target is now visible on page 1!
        if queued_calls["n"] == 3:
            return {"total_count": 100, "workflow_runs": other_runs[1:] + [target_run]}
        # Subsequent verification calls: target already cancelled.
        return {"total_count": 99, "workflow_runs": other_runs[1:]}

    event = {
        "action": "closed",
        "number": 501,
        "repository": {"full_name": cmd.REPOSITORY},
        "pull_request": {"merged": True},
    }
    assert cancel_mod.cancel_closed_file_runs(event, request=fake_request) == [9999]
    assert cancelled_ids == [9999]
