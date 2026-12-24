"""Resolve one explicitly requested test file to its CI execution plan.

Consumed by the `resolve-file-run` job of `.github/workflows/run-ci-file.yml`,
which runs on a bare hosted runner before any dependency install; this module
may import only the stdlib and the dependency-free registry modules.
"""

import ast
import json
import os
import re
import shlex
import sys
from pathlib import Path

from tests.ci.ci_register import HWBackend, collect_tests, file_timeout

CPU_SUITES = frozenset({"stage-a-cpu", "stage-b-cpu"})
DISCOVERY_ROOTS = ("tests/fast", "tests/fast-gpu", "tests/e2e", "tests/ci")

CUDA_SUITE_RUNS_ON = {
    "stage-b-3-gpu-h200": ["h200", "3gpu"],
    "stage-b-5-gpu-h200": ["h200", "5gpu"],
    "stage-c-3-gpu-h200": ["h200", "3gpu"],
    "stage-c-5-gpu-h200": ["h200", "5gpu"],
}

# Same shape the pr-test.yml resolve-ci-image step enforces for a Docker tag.
_IMAGE_TAG_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
MAX_FILE_TIMEOUT_SECONDS = 7200


class FileRunError(Exception):
    pass


def _discover_regular_ci_files() -> list[str]:
    """Discover test files without following symlinks in scanned roots."""
    files = []
    for root in DISCOVERY_ROOTS:
        component = Path()
        for part in Path(root).parts:
            component /= part
            if component.is_symlink():
                raise FileRunError(f"CI discovery path must not be a symlink: {component.as_posix()}")
        if not Path(root).exists():
            continue
        for directory, directory_names, file_names in os.walk(root, followlinks=False):
            for name in directory_names:
                path = Path(directory, name)
                if path.is_symlink():
                    raise FileRunError(f"CI test directory must not be a symlink: {path.as_posix()}")
            for name in file_names:
                if not name.startswith("test_") or not name.endswith(".py"):
                    continue
                path = Path(directory, name)
                if path.is_symlink():
                    raise FileRunError(f"CI test file must not be a symlink: {path.as_posix()}")
                files.append(path.as_posix())
    return sorted(files)


def plan_file_run(
    all_tests,
    test_file: str,
    image_tag: str,
    *,
    image_repo: str = "radixark/miles_diffusion",
) -> dict[str, str]:
    """Map one registered test file to the hw/suite/runner/image that runs it.

    An explicit file request is the selection, so domain labels and the
    nightly cadence gate do not apply; only `disabled` still blocks the run.
    """
    if _IMAGE_TAG_PATTERN.fullmatch(image_tag) is None:
        raise FileRunError(f"invalid CI image tag: {image_tag!r}")
    image = f"{image_repo}:{image_tag}"

    registrations = [t for t in all_tests if t.filename == test_file]
    if not registrations:
        raise FileRunError(f"{test_file} has no CI registration; /rerun-test runs only registered test files")
    if len(registrations) > 1:
        suites = ", ".join(sorted(f"{t.backend.name}:{t.suite}" for t in registrations))
        raise FileRunError(f"{test_file} has multiple CI registrations ({suites}); expected exactly one")
    registration = registrations[0]
    if registration.disabled is not None:
        raise FileRunError(f"{test_file} is disabled: {registration.disabled}")

    timeout = file_timeout(registration.est_time, 1800)
    if timeout > MAX_FILE_TIMEOUT_SECONDS:
        raise FileRunError(
            f"{test_file} resolved timeout {timeout}s exceeds the {MAX_FILE_TIMEOUT_SECONDS}s single-file rerun limit"
        )
    if registration.backend is HWBackend.CUDA:
        runs_on = CUDA_SUITE_RUNS_ON.get(registration.suite)
        if runs_on is None:
            raise FileRunError(f"CUDA suite {registration.suite} has no runner mapping in CUDA_SUITE_RUNS_ON")
        hw = "cuda"
        runs_on_json = json.dumps(runs_on)
    else:
        if registration.suite not in CPU_SUITES:
            raise FileRunError(f"CPU suite {registration.suite} is not allowed for an explicit file run")
        hw = "cpu"
        runs_on_json = ""

    execute_command = shlex.join(
        [
            "python3",
            "tests/ci/run_suite.py",
            "--hw",
            hw,
            "--suite",
            registration.suite,
            "--test-file",
            test_file,
            "--nightly",
            "--match-all-labels",
            "--timeout-per-file",
            str(timeout),
        ]
    )
    return {
        "hw": hw,
        "suite": registration.suite,
        "runs_on": runs_on_json,
        "container_image": image,
        "timeout_seconds": str(timeout),
        "execute_command": execute_command,
    }


def _read_snapshot_labels() -> dict[str, str]:
    path = Path("tests/ci/labels.py")
    if path.is_symlink():
        raise FileRunError(f"CI label registry must not be a symlink: {path}")
    try:
        tree = ast.parse(path.read_text(), filename=str(path))
        definitions = [
            node.value
            for node in tree.body
            if isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "KNOWN_LABELS"
        ]
        if len(definitions) != 1:
            raise FileRunError(f"{path} must define KNOWN_LABELS once as a literal dictionary")
        labels = ast.literal_eval(definitions[0])
    except (OSError, SyntaxError, ValueError, TypeError, RecursionError, OverflowError) as error:
        raise FileRunError(f"cannot read CI label registry {path}: {error}") from error
    if not isinstance(labels, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in labels.items()
    ):
        raise FileRunError(f"{path}: KNOWN_LABELS must be a literal string-to-string dictionary")
    return labels


def _require_run_suite_test_file_support() -> None:
    path = Path("tests/ci/run_suite.py")
    if path.is_symlink():
        raise FileRunError(f"CI test runner must not be a symlink: {path}")
    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except (OSError, SyntaxError, RecursionError, OverflowError) as error:
        raise FileRunError(f"cannot read CI test runner {path}: {error}") from error
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and any(isinstance(arg, ast.Constant) and arg.value == "--test-file" for arg in node.args)
        ):
            return
    raise FileRunError(
        f"{path} in this PR does not support --test-file; "
        "merge the default branch into the PR, then rerun."
    )


def collect_snapshot_tests(source_root: str | Path):
    """Parse a source snapshot as data, without importing its Python modules."""
    try:
        root = Path(source_root).resolve(strict=True)
    except OSError as error:
        raise FileRunError(f"cannot resolve CI source root {source_root}: {error}") from error
    if not root.is_dir():
        raise FileRunError(f"CI source root is not a directory: {root}")

    previous_directory = Path.cwd()
    try:
        os.chdir(root)
        _require_run_suite_test_file_support()
        files = _discover_regular_ci_files()
        try:
            return collect_tests(files, sanity_check=False, known_labels=_read_snapshot_labels())
        except (ValueError, SyntaxError, RecursionError, OverflowError) as error:
            raise FileRunError(
                f"{error}. The PR's CI registrations do not parse under the default branch's rules; "
                "if the PR predates them, merge the default branch into it, then rerun."
            ) from error
    finally:
        os.chdir(previous_directory)


def resolve_file_run(
    test_file: str,
    image_tag: str,
    source_root: str | Path = ".",
    *,
    image_repo: str = "radixark/miles_diffusion",
) -> dict[str, str]:
    return plan_file_run(
        collect_snapshot_tests(source_root),
        test_file,
        image_tag,
        image_repo=image_repo,
    )


def main() -> int:
    image_tag = os.environ.get("CI_IMAGE_TAG") or "latest"
    try:
        plan = resolve_file_run(
            os.environ["TEST_FILE"],
            image_tag,
            os.environ.get("CI_SOURCE_ROOT") or ".",
            image_repo=os.environ.get("GITHUB_REPOSITORY") or "radixark/miles_diffusion",
        )
    except FileRunError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        for key, value in plan.items():
            output.write(f"{key}={value}\n")
    print(json.dumps(plan, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
