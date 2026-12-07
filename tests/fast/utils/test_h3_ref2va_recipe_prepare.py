"""The H3 Ref2VA DOVER++ recipe downloads its dataset and its reward checkpoint at pinned revisions.

Both are fetched by the launcher on every run, so an unpinned download would change the data or the reward under a
recipe that did not change.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import importlib.util
from pathlib import Path

RECIPE = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "h3_multiref_compass"
    / "run_diffusion_grpo_h3_ref2va_16gpu_multinode.py"
)


def test_prepare_downloads_the_pinned_dataset_and_dover_plus_plus(monkeypatch):
    spec = importlib.util.spec_from_file_location(RECIPE.stem, RECIPE)
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    downloads = []
    monkeypatch.setattr(
        recipe.U, "hf_download_dataset", lambda name, **kw: downloads.append((name, kw)) or kw["data_dir"]
    )
    monkeypatch.setattr(recipe.U, "exec_command", lambda cmd: None)
    monkeypatch.setattr(recipe, "hf_hub_download", lambda *a, **kw: downloads.append((a, kw)) or "/dover.pth")

    assert recipe.prepare(recipe.ScriptArgs(data_dir="/data")) == ("/data/h3_ref2va", "/dover.pth")
    assert downloads == [
        (recipe.DATASET, {"data_dir": "/data", "revision": recipe.DATASET_REVISION}),
        (
            (recipe.DOVER_REPO, recipe.DOVER_CHECKPOINT),
            {"revision": recipe.DOVER_REVISION, "local_dir": "/data/DOVER"},
        ),
    ]
