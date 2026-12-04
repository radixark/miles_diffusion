"""Train-vs-rollout log-prob drift is also logged per rollout resolution.

    args.diffusion_resolution_bucket_list           ─► schema declares ..._res_512x512, ..._res_672x384
    a micro-batch of 672x384 pairs                  ─► feeds ..._res_672x384 (and the overall metric)
    a resolution the buckets do not list            ─► only the overall metric (custom strategies)
    a fixed-resolution run                          ─► no per-resolution keys at all
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.fsdp_utils.loss_hub.flow_grpo import flow_grpo_loss_formula
from miles.backends.fsdp_utils.metrics import new_metric_buffer
from miles.backends.fsdp_utils.sde_step_backend import SdeStepOutput

OVERALL = "log_prob_mean_abs_diff"
STREAM = "visual"


class _FixedLogProbBackend:
    """sde_step_logprob stub: the 'new' log-prob is whatever the test put in the prediction."""

    def sde_step_logprob(self, pred, latents, *, prev_sample, noise_level, sigmas, next_sigmas, sigma_max):
        log_prob = pred.reshape(pred.shape[0], -1)[:, 0]
        ones = torch.ones_like(log_prob)
        return SdeStepOutput(
            prev_sample=prev_sample,
            log_prob=log_prob,
            prev_mean=pred,
            std_dev_t=ones,
            noise_std=ones,
        )


def _declared(*buckets):
    """What arg validation leaves on args.diffusion_resolution_bucket_list."""
    return Namespace(diffusion_resolution_bucket_list=tuple(buckets))


def _run_loss(metrics, resolution, log_prob_new, log_prob_old, log_prob_rollout=None, declared=(), **kwargs):
    bsz = len(log_prob_new)
    ctx = SimpleNamespace(
        args=Namespace(
            diffusion_clip_range=1e-4,
            # main keys these by latent stream; a single-stream run has just the one
            diffusion_noise_level={STREAM: 1.0},
            sde_step_backend_path={STREAM: "a backend"},
            diffusion_kl_beta={STREAM: 0.0},
            diffusion_score_centering=False,
            diffusion_resolution_bucket_list=tuple(declared),
        ),
        sde_backends={STREAM: _FixedLogProbBackend()},
        models={"transformer": None},
        device=torch.device("cpu"),
    )
    prepared = SimpleNamespace(
        latents={STREAM: torch.zeros(bsz, 1)},
        advantage=torch.ones(bsz),
        component_name="transformer",
        extras={
            "next_latents": {STREAM: torch.zeros(bsz, 1)},
            "log_prob_old": {STREAM: torch.tensor(log_prob_old)},
            "log_prob_rollout": (
                None
                if log_prob_rollout == "absent"
                else {STREAM: torch.tensor(log_prob_rollout if log_prob_rollout is not None else log_prob_old)}
            ),
            "sigmas": {STREAM: torch.zeros(bsz)},
            "next_sigmas": {STREAM: torch.zeros(bsz)},
            "sigma_max": {STREAM: torch.ones(bsz)},
        },
    )
    batch = [{"resolution": resolution} for _ in range(bsz)]
    flow_grpo_loss_formula(
        ctx,
        batch,
        prepared,
        new_pred={STREAM: torch.tensor(log_prob_new).reshape(bsz, 1)},
        old_pred=None,
        ref_pred=None,
        metrics=metrics,
        optim_step_idx=0,
        train_output_inputs=[],
        **kwargs,
    )


def _buffer(args):
    return new_metric_buffer(
        None, torch.device("cpu"), ["transformer"], resolutions=args.diffusion_resolution_bucket_list
    )


def test_drift_is_split_by_resolution():
    metrics = _buffer(_declared((512, 512), (672, 384)))
    declared = ((512, 512), (672, 384))
    _run_loss(metrics, (672, 384), log_prob_new=[1.0, 1.0], log_prob_old=[1.5, 0.5], declared=declared)
    _run_loss(metrics, (512, 512), log_prob_new=[2.0], log_prob_old=[1.9], declared=declared)

    out = metrics.reduce()

    assert out["log_prob_mean_abs_diff_res_672x384"] == pytest.approx(0.5)
    assert out["log_prob_mean_abs_diff_res_512x512"] == pytest.approx(0.1)
    assert out[OVERALL] == pytest.approx((0.5 * 2 + 0.1) / 3)


def test_an_undeclared_resolution_only_feeds_the_overall_metric():
    """A custom strategy may draw a size the run never declared; the schema has no key for it,
    so it counts in the overall drift and nowhere else."""
    declared = ((512, 512), (672, 384))
    metrics = _buffer(_declared(*declared))

    _run_loss(metrics, (384, 672), log_prob_new=[1.0], log_prob_old=[0.75], declared=declared)

    out = metrics.reduce()

    assert out[OVERALL] == pytest.approx(0.25)
    assert not [key for key in out if "_res_" in key]


def test_a_fixed_resolution_run_logs_no_per_resolution_keys():
    metrics = _buffer(_declared())
    _run_loss(metrics, None, log_prob_new=[1.0], log_prob_old=[0.5])

    out = metrics.reduce()

    assert out[OVERALL] == pytest.approx(0.5)
    assert not [key for key in out if "_res_" in key]


def test_the_drift_measures_replay_even_when_old_log_probs_are_recomputed():
    """--diffusion-recompute-old-log-prob makes log_prob_old a train-side value -- on the first
    optimizer step, log_prob_new itself. Reading it would show a flat zero, which looks like
    perfect alignment rather than like no measurement."""
    metrics = _buffer(_declared((512, 512)))

    _run_loss(
        metrics,
        (512, 512),
        log_prob_new=[1.0],
        log_prob_old=[1.0],  # what recompute leaves behind
        log_prob_rollout=[0.7],  # what the rollout actually reported
        declared=((512, 512),),
        old_log_prob_from_new=True,
    )

    out = metrics.reduce()
    assert out["log_prob_mean_abs_diff_res_512x512"] == pytest.approx(0.3)
    assert out[OVERALL] == pytest.approx(0.0)  # the overall metric keeps its existing meaning


def test_a_bucket_without_the_rollout_log_prob_says_so():
    """A conversion that labels resolutions but not rollout log-probs cannot support the metric;
    silently falling back to log_prob_old would misreport replay under recompute."""
    metrics = _buffer(_declared((512, 512)))

    with pytest.raises(ValueError, match="cannot measure how faithfully"):
        _run_loss(
            metrics, (512, 512), log_prob_new=[1.0], log_prob_old=[0.5], log_prob_rollout="absent",
            declared=((512, 512),),
        )


@pytest.mark.parametrize("stray", [512, "512x512", [512, 512], (512, 512)])
def test_a_fixed_resolution_run_ignores_a_stray_resolution_field(stray):
    """Some other conversion may put anything under "resolution". A run that declares no
    buckets must not reach into it -- unpacking 512 raised TypeError and "512x512" ValueError."""
    metrics = _buffer(_declared())
    _run_loss(metrics, stray, log_prob_new=[1.0], log_prob_old=[0.5], log_prob_rollout="absent")

    out = metrics.reduce()
    assert out[OVERALL] == pytest.approx(0.5)
    assert not [key for key in out if "_res_" in key]
