"""E2E: MiniMax H3 t2va PickScore Flow-GRPO + online eval with --rollout-denoise-backend trainer,
2-GPU colocate (FSDP DP=2 + one tp2 sglang 0-step encode engine with --skip-dit-load and
--vae-load-mode none, H3TrainerDecoder with load_encoder=False, CPU PickScore, Mooncake output store),
2 rollouts of 8 videos plus post-rollout online eval (2 prompts) — runs the Flow-GRPO recipe script
with --rollout-denoise-backend trainer and checks its metric series, including exact on-policy
log-prob parity (train/log_prob_mean_abs_diff == 0.0 on the first optimizer step of each rollout)
and eval/pickscore_val, against the registered standard (tests/ci/fixtures/e2e_standards/). Runs
with --deterministic-mode, so every metric is compared strictly, bit for bit."""

from tests.ci.e2e_metrics_registry import register_e2e_ci

register_e2e_ci(
    est_time=3000,
    suite="stage-c-3-gpu-h200",
    labels=["e2e"],
    script="scripts/run_diffusion_grpo_h3_t2va_2gpu.py",
    args=[
        "--num-rollout",
        "2",
        "--n-samples-per-prompt",
        "4",
        "--eval-interval",
        "1",
        "--eval-size",
        "2",
        "--extra-args",
        "--rollout-denoise-backend trainer --use-output-store --output-store-mooncake-master 127.0.0.1:50062 "
        "--skip-eval-before-train --diffusion-eval-num-steps 6",
    ],
    metrics=[
        "rollout/reward/raw_num_samples",
        "rollout/reward/raw_mean",
        "rollout/reward/raw_median",
        "rollout/reward/raw_std",
        "train/log_prob_old_idx_0",
        "train/log_prob_new_idx_0",
        "train/log_prob_mean_abs_diff",
        "train/grad_norm",
        "eval/pickscore_val",
    ],
)
