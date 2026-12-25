"""Zero-exception AST architectural freeze gate for miles/ core and miles_plugins/ boundary.

Pure stdlib so this test runs directly inside the lightweight GitHub Actions
``framework-freeze.yml`` job without installing torch, ray, diffusers, or sglang.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

REPO_ROOT = Path(__file__).resolve().parents[3]
MILES_ROOT = REPO_ROOT / "miles"
PLUGINS_ROOT = REPO_ROOT / "miles_plugins"

KERNEL_DIRS = (
    MILES_ROOT / "plugins",
    MILES_ROOT / "streams",
)
STDLIB_KERNEL_DIRS = (MILES_ROOT / "plugins",)
KERNEL_FILES: tuple[Path, ...] = ()
FROZEN_TRUNK_FILES = (
    MILES_ROOT / "backends" / "fsdp_utils" / "actor.py",
    MILES_ROOT / "ray" / "rollout.py",
    MILES_ROOT / "utils" / "trainer_config.py",
    MILES_ROOT / "backends" / "training_utils" / "weight_update" / "hf_weight_iterator" / "atomic_groups.py",
    MILES_ROOT / "backends" / "sglang_diffusion_utils" / "monkey_patches" / "__init__.py",
    MILES_ROOT / "rollout" / "encoder_hub" / "__init__.py",
    MILES_ROOT / "rollout" / "rm_hub" / "__init__.py",
    REPO_ROOT / "train_diffusion_async.py",
)
SELF_PROTECTED_GATE_FILES = (
    REPO_ROOT / ".github" / "CODEOWNERS",
    REPO_ROOT / ".github" / "workflows" / "framework-freeze.yml",
    REPO_ROOT / "tests" / "fast" / "architecture" / "test_framework_freeze.py",
)

EXPECTED_PLUGIN_SUBPACKAGES = {"algorithms", "models", "rewards", "sde_backends"}

BANNED_CORE_LITERALS = frozenset(
    {
        # Algorithm names
        "policy_loss",
        "nft",
        "sft_loss",
        "dmd2",
        "art",
        "custom_loss",
        # Model family names
        "cosmos3",
        "h3",
        "krea2",
        "ltx",
        "ltx_av",
        "qwen_image",
        "qwen_image21",
        "sd3",
        "wan2_2",
        # Reward names
        "pickscore",
        "hps",
        "hpsv3",
        "geneval",
        "ocr",
        "clap",
        "dover",
        "audiobox",
        "custom_api",
        "openai_api",
        # Modality literals
        "visual",
        "audio",
    }
)


def _docstring_nodes(tree: ast.AST) -> set[ast.AST]:
    docs: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                if isinstance(node.body[0].value.value, str):
                    docs.add(node.body[0].value)
    return docs


def _iter_python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def test_miles_has_zero_static_imports_of_miles_plugins():
    violations: list[str] = []
    for path in _iter_python_files(MILES_ROOT):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "miles_plugins" or alias.name.startswith("miles_plugins."):
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "miles_plugins" or mod.startswith("miles_plugins."):
                    violations.append(f"{rel}:{node.lineno}: from {mod} import ...")
    assert not violations, "miles/ must never statically import miles_plugins/:\n" + "\n".join(violations)


def test_miles_plugins_top_level_subpackages_match_registry_subdirs():
    actual = {
        p.name
        for p in PLUGINS_ROOT.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "__init__.py").exists()
    }
    assert actual == EXPECTED_PLUGIN_SUBPACKAGES


def test_plugin_specs_and_registry_are_pure_stdlib():
    banned_roots = {"torch", "diffusers", "sglang", "triton", "ray", "numpy", "PIL", "cv2", "yaml", "msgspec"}
    violations: list[str] = []
    paths = [p for d in STDLIB_KERNEL_DIRS for p in _iter_python_files(d)]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in banned_roots:
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".", 1)[0]
                if root in banned_roots:
                    violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")
    assert not violations, "Kernel spec/registry modules must remain stdlib-only:\n" + "\n".join(violations)


def test_kernel_modules_have_zero_hardcoded_plugin_or_modality_literals():
    paths = list(KERNEL_FILES)
    for d in KERNEL_DIRS:
        paths.extend(_iter_python_files(d))
    violations: list[str] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docs = _docstring_nodes(tree)
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docs:
                val = node.value.strip().lower()
                if val in BANNED_CORE_LITERALS:
                    violations.append(f"{rel}:{node.lineno}: banned literal {node.value!r}")
    assert not violations, "Hardcoded plugin/modality literals forbidden in miles/ kernel:\n" + "\n".join(violations)


def test_frozen_framework_trunks_have_zero_hardcoded_plugin_or_modality_literals():
    violations: list[str] = []
    for path in FROZEN_TRUNK_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docs = _docstring_nodes(tree)
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docs:
                val = node.value.strip().lower()
                if val in BANNED_CORE_LITERALS:
                    violations.append(f"{rel}:{node.lineno}: banned literal {node.value!r}")
    assert not violations, (
        "Frozen framework trunks must dispatch through plugin registries without hardcoded plugin/modality literals:\n"
        + "\n".join(violations)
    )


def test_spawned_subprocess_registry_and_patch_discovery_imports_zero_heavy_dependencies():
    code = (
        "import sys; "
        "from miles.plugins.registry import ("
        "    ALGORITHM_REGISTRY, MODEL_REGISTRY, REWARD_REGISTRY, "
        "    SDE_BACKEND_REGISTRY, all_rollout_patch_appliers"
        "); "
        "assert set(ALGORITHM_REGISTRY.names()) >= {'policy_loss', 'nft', 'sft_loss', 'dmd2', 'art', 'custom_loss'}; "
        "assert len(MODEL_REGISTRY.names()) >= 9; "
        "assert len(REWARD_REGISTRY.names()) >= 11; "
        "assert len(SDE_BACKEND_REGISTRY.names()) >= 2; "
        "appliers = all_rollout_patch_appliers(); "
        "assert len(appliers) >= 4, appliers; "
        "heavy = [m for m in ('torch', 'diffusers', 'sglang', 'triton', 'ray') if m in sys.modules]; "
        "assert not heavy, f'Heavy dependencies imported during manifest discovery: {heavy}'"
    )
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing_pp}" if existing_pp else str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_ci_workflow_and_codeowners_cover_all_frozen_trunk_files():
    workflow_text = (REPO_ROOT / ".github" / "workflows" / "framework-freeze.yml").read_text(encoding="utf-8")
    codeowners_lines = [
        line.strip()
        for line in (REPO_ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    rule_index_and_owners: dict[str, tuple[int, set[str]]] = {}
    for idx, line in enumerate(codeowners_lines):
        parts = line.split()
        rule_index_and_owners[parts[0]] = (idx, set(parts[1:]))

    assert "/miles/" in rule_index_and_owners, "Expected /miles/ catch-all rule in CODEOWNERS"
    assert "/.github/" in rule_index_and_owners, "Expected /.github/ catch-all rule in CODEOWNERS"
    miles_catchall_idx = rule_index_and_owners["/miles/"][0]
    github_catchall_idx = rule_index_and_owners["/.github/"][0]
    expected_framework_owners = {"@Ying1123", "@guapisolo", "@Rockdu"}

    required_paths = [
        *(f"{d.relative_to(REPO_ROOT).as_posix()}/" for d in KERNEL_DIRS),
        *(p.relative_to(REPO_ROOT).as_posix() for p in KERNEL_FILES),
        *(p.relative_to(REPO_ROOT).as_posix() for p in FROZEN_TRUNK_FILES),
        *(p.relative_to(REPO_ROOT).as_posix() for p in SELF_PROTECTED_GATE_FILES),
    ]
    for rel in required_paths:
        assert rel in workflow_text, f"{rel} missing from .github/workflows/framework-freeze.yml"
        pattern = f"/{rel}"
        assert pattern in rule_index_and_owners, f"{pattern} missing from .github/CODEOWNERS"
        idx, owners = rule_index_and_owners[pattern]
        assert owners == expected_framework_owners, (
            f"{pattern} owners {sorted(owners)} != expected {sorted(expected_framework_owners)}"
        )
        # CODEOWNERS uses last-matching-rule-wins precedence: specific rules must appear after broad catch-alls.
        if pattern.startswith("/miles/"):
            assert idx > miles_catchall_idx, f"{pattern} must appear after /miles/ catch-all in .github/CODEOWNERS"
        if pattern.startswith("/.github/"):
            assert idx > github_catchall_idx, f"{pattern} must appear after /.github/ catch-all in .github/CODEOWNERS"
