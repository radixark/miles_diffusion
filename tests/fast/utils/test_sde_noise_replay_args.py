"""--diffusion-sde-noise-replay requires policy_loss + --diffusion-recompute-old-log-prob and excludes score centering.

    policy_loss + recompute_old_log_prob (sde / cps / multi-stream) --> allowed
    nft / sft_loss / dmd2 / custom_loss                             --> rejected
    without --diffusion-recompute-old-log-prob                      --> rejected
    with --diffusion-score-centering                                --> rejected
    flag off                                                        --> anything goes
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.utils.arguments import validate_sde_noise_replay_args


def _args(**overrides):
    values = dict(
        diffusion_sde_noise_replay=True,
        loss_type="policy_loss",
        diffusion_recompute_old_log_prob=True,
        diffusion_score_centering=False,
    )
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(loss_type="nft"), "policy_loss"),
        (dict(loss_type="sft_loss"), "policy_loss"),
        (dict(loss_type="dmd2"), "policy_loss"),
        (dict(loss_type="custom_loss"), "policy_loss"),
        (dict(diffusion_recompute_old_log_prob=False), "--diffusion-recompute-old-log-prob"),
        (dict(diffusion_score_centering=True), "--diffusion-score-centering"),
    ],
)
def test_rejects_invalid_sde_noise_replay_configs(overrides, match):
    with pytest.raises(ValueError, match=match):
        validate_sde_noise_replay_args(_args(**overrides))


def test_accepts_flow_grpo_with_recompute():
    validate_sde_noise_replay_args(_args())


def test_flag_off_validates_nothing():
    validate_sde_noise_replay_args(
        _args(
            diffusion_sde_noise_replay=False,
            loss_type="nft",
            diffusion_recompute_old_log_prob=False,
            diffusion_score_centering=True,
        )
    )
