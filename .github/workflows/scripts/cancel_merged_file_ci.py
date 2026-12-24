import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

WORKFLOW = "run-ci-file.yml"
ACTIVE_STATUSES = ("requested", "waiting", "pending", "queued", "in_progress")
MAX_STATUS_RESCANS = 3
MAX_CANCEL_PASSES = 4


def github_request(path, *, method="GET"):
    request = urllib.request.Request(
        f"https://api.github.com/{path}",
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        if method == "POST":
            if response.status != 202:
                raise RuntimeError(f"Cancellation returned HTTP {response.status}, expected 202")
            return None
        return json.load(response)


def _collect_matching_runs_for_status(repo, status, title, request):
    runs = {}
    multi_page = False
    for _ in range(MAX_STATUS_RESCANS):
        shifted = False
        first_total = None
        seen_ids = set()
        for page in range(1, 11):
            query = urllib.parse.urlencode(
                {"event": "workflow_dispatch", "status": status, "per_page": 100, "page": page}
            )
            result = request(f"repos/{repo}/actions/workflows/{WORKFLOW}/runs?{query}")
            page_total = result["total_count"]
            if page_total > 1000:
                raise RuntimeError(f"File-run listing exceeds GitHub's 1000-run limit for {status}")
            if first_total is None:
                first_total = page_total
            elif page_total != first_total:
                shifted = True
            page_runs = result["workflow_runs"]
            if page > 1 or len(page_runs) == 100:
                multi_page = True
            for run in page_runs:
                run_id = run["id"]
                if run_id in seen_ids:
                    shifted = True
                seen_ids.add(run_id)
                if (
                    run["path"] == f".github/workflows/{WORKFLOW}"
                    and run["event"] == "workflow_dispatch"
                    and run["status"] != "completed"
                    and title.fullmatch(run["display_title"])
                ):
                    runs[run_id] = run
            if shifted:
                break
            if len(page_runs) < 100:
                break
        if not shifted:
            break
    return runs, multi_page


def cancel_closed_file_runs(event, request=github_request, *, output_path=None):
    if event["action"] != "closed":
        return []

    repo = event["repository"]["full_name"]
    pull_number = event["number"]
    # Dispatch runs belong to main, so head_sha/pull_requests cannot identify
    # their PR. run-ci-file.yml puts the dispatch input in this exact run name.
    title = re.compile(rf"/rerun-test \S+ \(PR #{pull_number}\)")

    attempted = set()
    cancelled = []
    queued = []
    failed = []
    verified_empty = False
    for _ in range(MAX_CANCEL_PASSES):
        runs = {}
        multi_page = False
        for status in ACTIVE_STATUSES:
            status_runs, status_multi_page = _collect_matching_runs_for_status(repo, status, title, request)
            runs.update(status_runs)
            multi_page = multi_page or status_multi_page

        pending = {run_id: run for run_id, run in runs.items() if run_id not in attempted}
        # Finish pagination before cancelling: removals from active-status lists
        # would otherwise shift later pages and leave queued runs behind.
        for run_id, run in pending.items():
            attempted.add(run_id)
            path = f"repos/{repo}/actions/runs/{run_id}"
            try:
                try:
                    request(f"{path}/cancel", method="POST")
                except urllib.error.HTTPError as error:
                    if error.code != 409 or request(path)["status"] != "completed":
                        raise
                    print(f"File run {run_id} already completed")
                else:
                    print(f"Requested cancellation of file run {run_id} for PR #{pull_number}")
                    cancelled.append(run_id)
                    if run["status"] != "in_progress":
                        queued.append(run_id)
            except Exception as error:
                print(f"Failed to cancel file run {run_id}: {error}")
                failed.append(run_id)

        if not multi_page:
            break
        if pending:
            verified_empty = False
        elif verified_empty:
            break
        else:
            verified_empty = True

    # Runs cancelled in the queue never reach the announcement step. Pass only GitHub run IDs.
    if queued and output_path:
        with Path(output_path).open("a", encoding="utf-8") as output:
            print(f"queued={json.dumps(queued)}", file=output)
    if failed:
        raise RuntimeError(f"Failed to cancel file runs for PR #{pull_number}: {failed}")
    return cancelled


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    cancel_closed_file_runs(event, output_path=os.environ["GITHUB_OUTPUT"])
