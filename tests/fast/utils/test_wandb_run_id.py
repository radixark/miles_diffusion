"""--wandb-run-id: the primary process logs to that run, resuming it, so a restarted job keeps one run."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from types import SimpleNamespace

import pytest

from miles.utils import wandb_utils


@pytest.mark.parametrize(
    "run_id, resumes",
    [(None, False), ("3k9x2m1q", True)],
)
def test_primary_run_takes_the_given_id(monkeypatch, run_id, resumes):
    inits = []

    def init(**kwargs):
        inits.append(kwargs)
        monkeypatch.setattr(wandb_utils.wandb, "run", SimpleNamespace(id=kwargs.get("id", "new")))

    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setattr(wandb_utils.wandb, "init", init)
    monkeypatch.setattr(wandb_utils, "_init_wandb_common", lambda: None)
    args = Namespace(
        use_wandb=True,
        wandb_mode=None,
        wandb_key=None,
        wandb_host=None,
        wandb_random_suffix=False,
        wandb_group="group",
        wandb_team=None,
        wandb_project="project",
        wandb_dir=None,
        wandb_run_id=run_id,
        rank=0,
    )

    wandb_utils.init_wandb_primary(args)

    (kwargs,) = inits
    assert (kwargs.get("id"), kwargs.get("resume")) == ((run_id, "allow") if resumes else (None, None))
    # The secondary processes join the run by this id.
    assert args.wandb_run_id == (run_id if resumes else "new")
