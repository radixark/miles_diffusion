"""Unit tests for `.github/workflows/approve-trusted-ci.yml`."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import json
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
APPROVE_WORKFLOW = ROOT / ".github/workflows/approve-trusted-ci.yml"

SHA = "a" * 40
OLD_SHA = "b" * 40
FORK_REPO_ID = 999999

_NODE_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");

const fixture = JSON.parse(fs.readFileSync(0, "utf8"));
const approved = [];
const warnings = [];
const infos = [];
const failed = [];
const sleeps = [];
let pollIndex = 0;
let reviewCall = 0;

const github = {
  rest: {
    pulls: {
      get: async ({ owner, repo, pull_number }) => {
        if (owner !== "radixark" || repo !== "miles_diffusion" || pull_number !== fixture.pullNumber) {
          throw new Error(`unexpected pulls.get params: ${owner}/${repo}#${pull_number}`);
        }
        return { data: fixture.pull };
      },
      listReviews: async ({ pull_number }) => {
        if (pull_number !== fixture.pullNumber) {
          throw new Error(`unexpected pulls.listReviews pull_number: ${pull_number}`);
        }
        const series = fixture.reviewSeries || [fixture.reviews || []];
        const data = series[Math.min(reviewCall, series.length - 1)];
        reviewCall += 1;
        return { data };
      },
      listFiles: async ({ pull_number }) => {
        if (pull_number !== fixture.pullNumber) {
          throw new Error(`unexpected pulls.listFiles pull_number: ${pull_number}`);
        }
        return { data: fixture.files || [] };
      },
    },
    repos: {
      getCollaboratorPermissionLevel: async ({ username }) => {
        const perm = (fixture.permissions || {})[username];
        if (perm === 404) {
          const err = new Error("Not Found");
          err.status = 404;
          throw err;
        }
        return { data: { permission: perm || "read" } };
      },
    },
    actions: {
      listWorkflowRunsForRepo: async ({ owner, repo, head_sha, status }) => {
        if (
          owner !== "radixark" ||
          repo !== "miles_diffusion" ||
          head_sha !== fixture.expectedHeadSha ||
          status !== "action_required"
        ) {
          throw new Error(`unexpected listWorkflowRunsForRepo params: ${head_sha} ${status}`);
        }
        const pages = fixture.runPages || [[]];
        const workflow_runs = pages[Math.min(pollIndex, pages.length - 1)];
        pollIndex += 1;
        // Mirror GitHub's real response envelope; paginate unwraps workflow_runs.
        return { data: { total_count: workflow_runs.length, workflow_runs } };
      },
    },
  },
  paginate: async (fn, params) => {
    const res = await fn(params);
    return Array.isArray(res.data) ? res.data : res.data.workflow_runs;
  },
  request: async (route, params) => {
    if (route !== "POST /repos/{owner}/{repo}/actions/runs/{run_id}/approve") {
      throw new Error(`unexpected route: ${route}`);
    }
    if ((fixture.failRunIds || []).includes(params.run_id)) {
      const err = new Error("Resource not accessible by integration");
      err.status = 403;
      throw err;
    }
    approved.push(params.run_id);
  },
};

const core = {
  info: (msg) => infos.push(msg),
  warning: (msg) => warnings.push(msg),
  setFailed: (msg) => failed.push(msg),
};

const context = {
  repo: { owner: "radixark", repo: "miles_diffusion" },
  eventName: "pull_request_target",
  payload: { pull_request: { number: fixture.pullNumber } },
};

const sandbox = {
  github,
  core,
  context,
  setTimeout: (fn, ms) => {
    sleeps.push(ms);
    fn();
  },
  Map,
  Set,
  Promise,
};

(async () => {
  await vm.runInNewContext(`(async () => {\n${fixture.script}\n})()`, sandbox);
  process.stdout.write(JSON.stringify({ approved, warnings, infos, failed, sleeps }));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


def _run_script(fixture: dict) -> dict:
    workflow = yaml.safe_load(APPROVE_WORKFLOW.read_text())
    script = workflow["jobs"]["approve-held-runs"]["steps"][0]["with"]["script"]
    payload = {"pullNumber": 482, "expectedHeadSha": SHA, **fixture, "script": script}
    result = subprocess.run(
        ["node", "-e", _NODE_HARNESS],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def _fork_pr(
    *,
    state: str = "open",
    sha: str = SHA,
    repo_full_name: str = "ext/miles_diffusion",
    changed_files: int = 1,
):
    return {
        "number": 482,
        "state": state,
        "changed_files": changed_files,
        "head": {
            "sha": sha,
            "ref": "feat/test",
            "repo": {"id": FORK_REPO_ID, "full_name": repo_full_name, "owner": {"login": "ext"}},
        },
    }


def _held_run(
    run_id: int,
    *,
    status: str = "action_required",
    event: str = "pull_request",
    branch: str = "feat/test",
    repo_id: int = FORK_REPO_ID,
):
    return {
        "id": run_id,
        "name": "PR Test",
        "status": status,
        "event": event,
        "head_branch": branch,
        "head_repository": {"id": repo_id},
    }


def _review(review_id: int, state: str, *, user_id: int = 10, login: str = "maint", commit_id: str = SHA, kind="User"):
    return {
        "id": review_id,
        "state": state,
        "commit_id": commit_id,
        "user": {"id": user_id, "login": login, "type": kind},
    }


def test_workflow_permissions_concurrency_and_no_checkout():
    workflow = yaml.load(APPROVE_WORKFLOW.read_text(), Loader=yaml.BaseLoader)
    assert workflow["permissions"] == {"actions": "write", "contents": "read", "pull-requests": "read"}
    assert workflow["concurrency"]["cancel-in-progress"] == "true"
    job = workflow["jobs"]["approve-held-runs"]
    assert "head.repo.full_name != github.repository" in job["if"]
    assert all("checkout" not in step.get("uses", "") for step in job["steps"])


def test_approves_matching_action_required_runs_once_and_ignores_bot_reviews():
    out = _run_script(
        {
            "pull": _fork_pr(),
            "reviews": [
                _review(1, "APPROVED", user_id=1, login="review-bot[bot]", kind="Bot"),
                _review(2, "CHANGES_REQUESTED"),
                _review(3, "APPROVED"),
                _review(4, "COMMENTED"),
            ],
            "permissions": {"review-bot[bot]": 404, "maint": "write"},
            "runPages": [
                [
                    _held_run(101),
                    _held_run(102, status="completed"),
                    _held_run(103, event="push"),
                    _held_run(104, branch="other"),
                    _held_run(105, repo_id=12345),
                ],
                [_held_run(101), _held_run(106)],
            ],
        }
    )
    assert out["approved"] == [101, 106]
    assert out["failed"] == []


@pytest.mark.parametrize(
    ("reviews", "permissions"),
    [
        ([], {}),
        ([_review(1, "APPROVED", user_id=20, login="outsider")], {"outsider": "read"}),
        ([_review(1, "APPROVED"), _review(2, "CHANGES_REQUESTED")], {"maint": "write"}),
        ([_review(1, "APPROVED"), _review(2, "DISMISSED")], {"maint": "admin"}),
    ],
    ids=["no-reviews", "non-write-approval", "changes-requested", "dismissed"],
)
def test_unapproved_fork_pr_approves_nothing_without_sleeping(reviews, permissions):
    out = _run_script(
        {"pull": _fork_pr(), "reviews": reviews, "permissions": permissions, "runPages": [[_held_run(1)]]}
    )
    assert out["approved"] == []
    assert out["sleeps"] == []
    assert out["failed"] == []


def test_workflow_file_edit_requires_approval_on_current_head_sha():
    """Unreviewed pushes modifying .github/workflows/ must not be auto-approved."""
    out_stale = _run_script(
        {
            "pull": _fork_pr(sha=SHA),
            "reviews": [_review(1, "APPROVED", commit_id=OLD_SHA)],
            "permissions": {"maint": "write"},
            "files": [{"filename": ".github/workflows/pr-test.yml"}],
            "runPages": [[_held_run(101)]],
        }
    )
    assert out_stale["approved"] == []
    assert out_stale["sleeps"] == []

    # Same workflow edit IS auto-approved once the reviewer approves the exact head SHA.
    out_pinned = _run_script(
        {
            "pull": _fork_pr(sha=SHA),
            "reviews": [_review(2, "APPROVED", commit_id=SHA)],
            "permissions": {"maint": "write"},
            "files": [{"filename": ".github/workflows/pr-test.yml"}],
            "runPages": [[_held_run(101)]],
        }
    )
    assert out_pinned["approved"] == [101]


@pytest.mark.parametrize(
    ("changed_files", "files"),
    [
        (3000, [{"filename": "miles/foo.py"}]),
        (2, [{"filename": "miles/foo.py"}]),
    ],
    ids=["exceeds-listFiles-cap", "fewer-files-than-changed-files"],
)
def test_truncated_file_list_fails_closed_unless_current_head_approved(changed_files, files):
    """Fail closed when pulls.listFiles may have truncated .github/workflows/ edits."""
    out_stale = _run_script(
        {
            "pull": _fork_pr(sha=SHA, changed_files=changed_files),
            "reviews": [_review(1, "APPROVED", commit_id=OLD_SHA)],
            "permissions": {"maint": "write"},
            "files": files,
            "runPages": [[_held_run(101)]],
        }
    )
    assert out_stale["approved"] == []
    assert out_stale["sleeps"] == []

    out_pinned = _run_script(
        {
            "pull": _fork_pr(sha=SHA, changed_files=changed_files),
            "reviews": [_review(2, "APPROVED", commit_id=SHA)],
            "permissions": {"maint": "write"},
            "files": files,
            "runPages": [[_held_run(101)]],
        }
    )
    assert out_pinned["approved"] == [101]


def test_revoking_approval_during_poll_stops_subsequent_approvals():
    """TOCTOU guard: dismissing approval after the first check must prevent approving later runs."""
    out = _run_script(
        {
            "pull": _fork_pr(),
            "reviewSeries": [
                [_review(1, "APPROVED")],
                [_review(1, "APPROVED"), _review(2, "DISMISSED")],
            ],
            "permissions": {"maint": "write"},
            "runPages": [[], [_held_run(201)]],
        }
    )
    assert out["approved"] == []
    assert out["failed"] == []


def test_persistent_approval_failure_fails_loudly():
    """A persistent 403 on every poll tick must fail the step instead of exiting green."""
    out = _run_script(
        {
            "pull": _fork_pr(),
            "reviews": [_review(1, "APPROVED")],
            "permissions": {"maint": "admin"},
            "runPages": [[_held_run(301), _held_run(302)]],
            "failRunIds": [301],
        }
    )
    assert out["approved"] == [302]
    assert len(out["failed"]) == 1 and "301 (403)" in out["failed"][0]
