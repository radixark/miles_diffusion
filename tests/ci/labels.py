"""Canonical CI label registry.

Tests declare a domain label set in `register_cuda_ci(..., labels=[...])`,
`register_cpu_ci(..., labels=[...])` and `register_e2e_ci(..., labels=[...])`. The PR-side trigger for each label is
`run-ci-<key>`: each entry below MUST have a matching `run-ci-<key>` label in
the GitHub repo (maintainer-managed).

Adding a new label:
1) Add an entry below.
2) Create the matching `run-ci-<key>` label in GitHub repo Settings -> Labels.
   The workflow does not need editing -- the generic stage job filters tests
   by labels at runtime.

The meta-labels `run-ci-image` / `run-ci-all` are intentionally NOT listed
here: they bypass the per-test labels filter via `--match-all-labels`
(handled in run_suite.py).
"""

KNOWN_LABELS: dict[str, str] = {
    "basic": "Default e2e smoke set (every basic test also carries e2e)",
    "sglang-diffusion": "sglang_diffusion_utils engine / monkey patch tests",
    "e2e": "Full-recipe GPU e2e runs (opt-in: heavy, ~30-40 min each)",
    "fsdp": "FSDP backend + config tests",
    "torch": "Ported PyTorch regression tests",
    "rollout": "Rollout sampling / filter / strategy tests",
    "ray": "Ray actor / placement_group tests",
    "router": "Router routing decision tests",
    "arguments": "Top-level argparse / validate_args tests",
    "model-scripts": "train_diffusion.py + scripts/*.py smoke tests",
    "h3-probe": "One-off probe of the two H3 e2e (do not merge)",
}
