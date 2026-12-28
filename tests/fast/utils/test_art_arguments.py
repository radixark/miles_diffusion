"""--loss-type art validation: it rejects what DiffusionART cannot train and never fills args.

    rollout       ──► every stream ode, every step a train pair (sde_window over all --diffusion-num-steps, no
                      window range), sampled with the actor's weights
    train         ──► no KL term, a reference model exactly with --diffusion-art-reference-mse-beta > 0, no
                      --diffusion-recompute-old-log-prob (the loss hooks ask for the pass),
                      plain --micro-batch-size, no shape strategy
    layout        ──► at most 2 optimizer steps per rollout, contiguous DP split, prompts divisible by the DP
                      ranks, >= 2 samples per prompt and divisible by --num-steps-per-rollout, a rollout's
                      samples = --global-batch-size x that
    mask          ──► --diffusion-art-mask-threshold finite and positive
    not checked   ──► other loss types, --debug-rollout-only
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import math
from argparse import Namespace

import pytest

from miles.utils.arguments import validate_art_args


def _args(**overrides):
    """2 prompts x 4 samples over 2 DP ranks (2 nodes x 2 GPUs, sequence parallel 2), 2 optimizer steps of 4."""
    values = dict(
        loss_type="art",
        debug_rollout_only=False,
        diffusion_sde_type={"visual": "ode"},
        diffusion_step_strategy_path="miles.rollout.step_strategy_hub.sde_window",
        diffusion_sde_window_range=None,
        diffusion_num_steps=4,
        diffusion_num_sde_steps=4,
        rollout_weights="actor",
        ref_mode="none",
        diffusion_kl_beta={"visual": 0.0},
        diffusion_art_reference_mse_beta=0.0,
        diffusion_recompute_old_log_prob=False,
        micro_batch_size_sample=None,
        diffusion_shape_strategy_path=None,
        train_dp_split_mode="contiguous",
        actor_num_gpus_per_node=2,
        actor_num_nodes=2,
        sequence_parallel_size=2,
        rollout_batch_size=2,
        n_samples_per_prompt=4,
        global_batch_size=4,
        num_steps_per_rollout=2,
        diffusion_art_mask_threshold=1e-5,
    )
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"diffusion_sde_type": {"visual": "ode", "audio": "ode"}},
        # ART-Flash: random subset of high-noise steps.
        {
            "diffusion_step_strategy_path": "miles.rollout.step_strategy_hub.random_step_subset_and_return_last",
            "diffusion_sde_window_range": "0,3",
            "diffusion_num_sde_steps": 2,
        },
        # The anchor to the reference model, through the actor's LoRA base or a loaded one.
        {"diffusion_art_reference_mse_beta": 1e-3, "ref_mode": "lora_base"},
        {"diffusion_art_reference_mse_beta": 1e-3, "ref_mode": "ref"},
        # What neither runs the art loss nor trains is not held to its layout.
        {"loss_type": "policy_loss", "diffusion_sde_type": {"visual": "sde"}},
        {"debug_rollout_only": True, "diffusion_sde_type": {"visual": "sde"}},
    ],
)
def test_valid_art_args_pass_unchanged(overrides):
    args = _args(**overrides)
    original = vars(args).copy()
    validate_art_args(args)
    assert vars(args) == original


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"diffusion_sde_type": {"visual": "sde"}}, "set --diffusion-sde-type ode, got \\{'visual': 'sde'\\}"),
        ({"diffusion_sde_type": {"visual": "ode", "audio": "cps"}}, "set --diffusion-sde-type ode"),
        ({"diffusion_step_strategy_path": None}, "sde_window.*random_step_subset_and_return_last"),
        ({"diffusion_num_sde_steps": 3}, "sde_window --diffusion-num-sde-steps 4"),
        ({"diffusion_sde_window_range": "1,4"}, "without --diffusion-sde-window-range"),
        (
            {
                "diffusion_step_strategy_path": "miles.rollout.step_strategy_hub.random_step_subset_and_return_last",
                "diffusion_sde_window_range": "0,2",
                "diffusion_num_sde_steps": 3,
            },
            "1 <= --diffusion-num-sde-steps <= 2, got 3",
        ),
        (
            {
                "diffusion_step_strategy_path": "miles.rollout.step_strategy_hub.random_step_subset_and_return_last",
                "diffusion_num_sde_steps": 0,
            },
            "1 <= --diffusion-num-sde-steps <= 4, got 0",
        ),
        # DMD2's strategy returns no pair of the final step.
        (
            {"diffusion_step_strategy_path": "miles.rollout.step_strategy_hub.stop_at_random_step"},
            "sde_window.*random_step_subset_and_return_last",
        ),
        ({"rollout_weights": "ema"}, "drop --use-ema and --rollout-weights ema"),
        ({"ref_mode": "lora_base"}, "go together, got 0.0 and lora_base"),
        ({"diffusion_art_reference_mse_beta": 1e-3}, "go together, got 0.001 and none"),
        ({"diffusion_art_reference_mse_beta": -1e-3, "ref_mode": "lora_base"}, "finite and >= 0, got -0.001"),
        ({"diffusion_kl_beta": {"visual": 0.1}, "ref_mode": "lora_base"}, "has no KL term"),
        ({"diffusion_recompute_old_log_prob": True}, "drop --diffusion-recompute-old-log-prob"),
        ({"micro_batch_size_sample": 2}, "use --micro-batch-size, without"),
        ({"diffusion_shape_strategy_path": "strategies.by_resolution"}, "without --diffusion-shape-strategy-path"),
        ({"train_dp_split_mode": "stride"}, "needs --train-dp-split-mode contiguous"),
        # 3 prompts x 4 samples = 6 x 2, and 3 prompts do not divide over the 2 DP ranks.
        ({"rollout_batch_size": 3, "global_batch_size": 6}, "--rollout-batch-size 3 divisible by the 2 DP ranks"),
        # 2 prompts x 1 sample = 2 x 1: only the lone sample is wrong.
        (
            {"n_samples_per_prompt": 1, "global_batch_size": 2, "num_steps_per_rollout": 1},
            "--n-samples-per-prompt 1 >= 2",
        ),
        # 4 prompts x 9 samples = 18 x 2, and 9 samples do not split evenly over the 2 optimizer steps.
        (
            {"rollout_batch_size": 4, "n_samples_per_prompt": 9, "global_batch_size": 18},
            "--n-samples-per-prompt 9 >= 2 and divisible by --num-steps-per-rollout 2",
        ),
        # 2 prompts x 4 samples = 8, not 3 x 2.
        ({"global_batch_size": 3}, "8 samples equal to --global-batch-size 3 x --num-steps-per-rollout"),
        # 2 prompts x 6 samples = 4 x 3, an even split over more optimizer steps than the reference takes.
        (
            {"n_samples_per_prompt": 6, "global_batch_size": 4, "num_steps_per_rollout": 3},
            "got 3: pass --num-steps-per-rollout 2",
        ),
        # Derived from a small --global-batch-size, the step count is reported before the layout it breaks.
        ({"n_samples_per_prompt": 9, "global_batch_size": 2, "num_steps_per_rollout": 9}, "got 9: pass"),
        ({"diffusion_art_mask_threshold": 0.0}, "must be finite and positive, got 0.0"),
        ({"diffusion_art_mask_threshold": math.inf}, "must be finite and positive, got inf"),
    ],
)
def test_unsupported_art_args_are_rejected(overrides, message):
    args = _args(**overrides)
    original = vars(args).copy()
    with pytest.raises(ValueError, match=message):
        validate_art_args(args)
    assert vars(args) == original
