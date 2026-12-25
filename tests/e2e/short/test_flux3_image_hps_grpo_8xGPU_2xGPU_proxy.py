"""2-GPU proxy for the 8-GPU FLUX.3 image full-finetune Flow-GRPO recipe with the HPSv2.1 reward.

`--two-gpu-ci` keeps the fully colocated layout (train, rollout and reward on every GPU) and cuts it to FSDP
DP=2 and 2 rollout engines with 4 prompts x 4 samples. The recipe runs under --deterministic-mode, so every
metric is compared strictly, bit for bit against the registered standard (tests/ci/fixtures/e2e_standards/).

--num-rollout is also cut down, 200 -> 2: the second rollout samples the weights the first step synced, which
guards the full-weight sync and its QK-norm renames.
"""

from tests.ci.e2e_metrics_registry import register_e2e_ci

register_e2e_ci(
    est_time=1800,
    suite="stage-c-3-gpu-h200",
    script="scripts/run_diffusion_grpo_flux3_image_hps_8gpu.py",
    args=["--num-rollout", "2", "--two-gpu-ci"],
    labels=["e2e"],
    metrics=[
        "rollout/reward/raw_num_samples",
        "rollout/reward/raw_mean",
        "rollout/reward/raw_median",
        "rollout/reward/raw_std",
        "train/log_prob_old_idx_0",
        "train/log_prob_new_idx_0",
        "train/log_prob_mean_abs_diff",
        "train/grad_norm",
    ],
)
