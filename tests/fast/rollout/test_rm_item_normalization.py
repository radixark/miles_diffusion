"""--rm-item-normalization group_zscore: each reward item is z-scored within its prompt group before a view's sum.

    sample.reward = {"hpsv3": raw, "clap": raw, ..., "<view>": raw weighted sum}       (batched_async_rm, unchanged)
        -> _post_process_rewards, per view:   R_view = sum_i w_i * (x_i - mean_group(x_i)) / (std_group(x_i) + 1e-4)  (1)
           groups are consecutive n_samples_per_prompt samples and never mix (2); a constant item adds 0 (3);
           w is the group's own weights, so a metadata.rm_type override counts, and a group mixing them fails (5)
        -> GRPO normalizes R_view as before, and the loss consumes it; none keeps the raw weighted sum (4)
        -> logged: raw_* stays the raw weighted sum, item_zscored_* is R_view (6)
Validation rejects the flags that would replace or skip R_view (7).
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import shlex
import sys
import types
from argparse import Namespace

import pytest
import torch

import miles.ray.rollout as rollout_module
from miles.ray.rollout import RolloutManager
from miles.rollout.rm_hub import group_zscore_view_rewards
from miles.utils.types import Sample

REWARDS = [
    {"hpsv3": 4.0, "clap": 0.10},
    {"hpsv3": 8.0, "clap": 0.30},
    {"hpsv3": 6.0, "clap": 0.20},
    {"hpsv3": -1.0, "clap": 0.90},
    {"hpsv3": 1.0, "clap": 0.50},
    {"hpsv3": 3.0, "clap": 0.70},
]


def _args(**overrides) -> Namespace:
    values = dict(
        reward_weights_by_stream_view={"visual": {"hpsv3": 1.0, "clap": 0.5, "none": 3.0}},
        rm_item_normalization="group_zscore",
        n_samples_per_prompt=3,
        reward_key=None,
        advantage_estimator="grpo",
        grpo_std_normalization=True,
        globalize_reward_mean=False,
        globalize_reward_std=False,
    )
    return Namespace(**(values | overrides))


def _samples(rewards, metadata=None) -> list[Sample]:
    return [Sample(reward=dict(r), metadata=dict(metadata or {})) for r in rewards]


def _zscore(values: list[float]) -> torch.Tensor:
    tensor = torch.tensor(values)
    return (tensor - tensor.mean()) / (tensor.std() + 1e-4)


def test_each_item_is_zscored_in_its_group_then_weighted():
    """(1, 2) A sum of raw scores lets HPSv3 (about 0-10) drown CLAP (about 0-1); z-scoring across groups mixes prompts."""
    got = torch.tensor(group_zscore_view_rewards(_args(), _samples(REWARDS), "visual"))

    expected = torch.cat(
        [
            _zscore([r["hpsv3"] for r in group]) + 0.5 * _zscore([r["clap"] for r in group])
            for group in (REWARDS[:3], REWARDS[3:])
        ]
    )
    torch.testing.assert_close(got, expected)


def test_a_constant_item_adds_nothing():
    """(3) A group where an item ties carries no signal for it; dividing by a zero std would blow it up."""
    rewards = [{"hpsv3": 2.0, "clap": c} for c in (0.1, 0.2, 0.3)]
    args = _args(reward_weights_by_stream_view={"visual": {"hpsv3": 1.0, "clap": 1.0}})
    torch.testing.assert_close(
        torch.tensor(group_zscore_view_rewards(args, _samples(rewards), "visual")), _zscore([0.1, 0.2, 0.3])
    )


def test_a_group_uses_its_own_metadata_rm_type():
    """(5) --rm-type weighs hpsv3, but this prompt's samples ask for clap; the default weights would train on hpsv3."""
    got = group_zscore_view_rewards(_args(), _samples(REWARDS[:3], {"rm_type": "clap"}), "visual")
    torch.testing.assert_close(torch.tensor(got), _zscore([r["clap"] for r in REWARDS[:3]]))


def test_a_group_whose_samples_weigh_the_items_differently_is_rejected():
    """(5) One mean and std per item cannot serve samples that sum different items."""
    samples = _samples(REWARDS[:3])
    samples[1].metadata = {"rm_type": "clap"}
    with pytest.raises(ValueError, match="group 0 weigh view 'visual' differently"):
        group_zscore_view_rewards(_args(), samples, "visual")


@pytest.mark.parametrize("normalization", ["none", "group_zscore"])
def test_post_process_feeds_the_normalized_view_reward_to_grpo(normalization):
    """(4) The flag must reach the view reward GRPO normalizes; none keeps each view's raw weighted sum."""
    weights = {"visual": {"hpsv3": 1.0}, "audio": {"clap": 1.0}}
    args = _args(reward_weights_by_stream_view=weights, rm_item_normalization=normalization)
    samples = [Sample(reward=r | {"visual": r["hpsv3"], "audio": r["clap"]}) for r in REWARDS]
    raw_cls = RolloutManager.__ray_metadata__.modified_class

    view_rewards, _ = raw_cls._post_process_rewards(
        Namespace(args=args, custom_reward_post_process_func=None), samples
    )

    if normalization == "none":
        assert view_rewards["visual"] == [r["hpsv3"] for r in REWARDS]
    else:
        expected = torch.cat([_zscore([r["clap"] for r in g]) for g in (REWARDS[:3], REWARDS[3:])])
        torch.testing.assert_close(torch.tensor(view_rewards["audio"]), expected)


def test_raw_stats_log_the_raw_weighted_sum_and_item_zscored_stats_what_the_loss_consumes(monkeypatch):
    """(6) Under group_zscore every view's sum has a group mean of 0, so raw_* would no longer show the reward curve."""
    logged = {}
    monkeypatch.setattr(rollout_module.tracking_utils, "log", lambda args, stats, step_key: logged.update(stats))
    monkeypatch.setattr(rollout_module.tracking_utils, "logs_rollout_media", lambda args, rollout_id: False)
    monkeypatch.setattr(rollout_module, "compute_rollout_step", lambda args, rollout_id: 0)
    args = _args(reward_weights_by_stream_view={"visual": {"hpsv3": 1.0}})
    samples = [Sample(reward=r | {"visual": r["hpsv3"]}) for r in REWARDS]
    raw_cls = RolloutManager.__ray_metadata__.modified_class
    manager = Namespace(
        args=args,
        rollout_id=0,
        custom_reward_post_process_func=None,
        conversion=Namespace(kind="pairs", fn=lambda args, samples, rewards, view_rewards: view_rewards),
    )
    manager._post_process_rewards = types.MethodType(raw_cls._post_process_rewards, manager)

    consumed = raw_cls._convert_samples_to_train_data(manager, samples)

    assert logged["rollout/reward/raw_mean"] == pytest.approx(sum(r["hpsv3"] for r in REWARDS) / len(REWARDS))
    assert logged["rollout/reward/item_zscored_mean"] == pytest.approx(0.0, abs=1e-6)
    torch.testing.assert_close(
        torch.tensor(consumed["visual"]),
        torch.cat([_zscore([r["hpsv3"] for r in g]) for g in (REWARDS[:3], REWARDS[3:])]),
    )


def _parse(monkeypatch, extra_args: str) -> Namespace:
    from miles.backends.fsdp_utils.arguments import load_fsdp_args
    from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args, set_default_diffusion_args

    argv = (
        "test --hf-checkpoint checkpoint --diffusion-model-family sd3 --diffusion-task t2i --prompt-data p.jsonl "
        "--rollout-batch-size 4 --n-samples-per-prompt 2 --global-batch-size 8 --num-rollout 1 "
        "--actor-num-gpus-per-node 2 --rollout-num-gpus 2 --rollout-num-gpus-per-engine 1 --micro-batch-size 1 "
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout --loss-type policy_loss "
        "--diffusion-sde-type sde --rm-type pickscore+hps --rm-item-normalization group_zscore " + extra_args
    )
    monkeypatch.setattr(sys, "argv", shlex.split(argv))
    args = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
    set_default_diffusion_args(args)
    miles_validate_args(args)
    return args


@pytest.mark.parametrize(
    "extra_args, message",
    [
        ("--reward-key pickscore", "--reward-key replaces"),
        ("--custom-convert-samples-to-train-data-path external.convert", "skips"),
        ("--n-samples-per-prompt 1 --global-batch-size 4", "at least 2 samples"),
    ],
)
def test_flags_that_replace_or_skip_the_view_reward_are_rejected(monkeypatch, extra_args, message):
    """(7) GRPO would train on a reward the flag never touched, without a word."""
    with pytest.raises(ValueError, match=message):
        _parse(monkeypatch, extra_args)


def test_a_group_zscore_run_parses(monkeypatch):
    assert _parse(monkeypatch, "").rm_item_normalization == "group_zscore"
