"""E2E: MiniMax H3 t2va 4-step DMD2 (data-free) with --rollout-denoise-backend trainer,
2-GPU colocate (FSDP DP=2 over the student, the critic and the teacher; one tp2 sglang
0-step encode engine with --skip-dit-load and --vae-load-mode none, no reward), 2 rollouts of
4 prompts: 2 critic steps of 2 samples, then 1 student step on the last 2, both streams
distilled — runs the DMD2 recipe script with --rollout-denoise-backend trainer and checks
its metric series, including bitwise train-rollout x0 parity (train/x0_max_abs_diff == 0.0),
against the registered standard (tests/ci/fixtures/e2e_standards/). Runs with
--deterministic-mode, so every metric is compared strictly, bit for bit."""

from tests.ci.e2e_metrics_registry import register_e2e_ci

register_e2e_ci(
    est_time=1200,
    suite="stage-c-3-gpu-h200",
    labels=["e2e"],
    script="scripts/run_diffusion_dmd2_h3_t2va_16gpu_multinode.py",
    args=[
        "--num-nodes",
        "1",
        "--num-gpus-per-node",
        "2",
        "--num-rollout",
        "2",
        "--rollout-batch-size",
        "4",
        "--critic-steps-per-rollout",
        "2",
        "--eval-interval",
        "0",
        "--save-interval",
        "0",
        "--num-frames",
        "96",
        "--lora",
        "--extra-args",
        "--deterministic-mode --rollout-denoise-backend trainer",
    ],
    metrics=[
        "train/critic-loss",
        "train/critic-grad_norm",
        "train/grad_norm",
        "train/dmd2_grad_abs_mean",
        "train/dmd2_score_gap_abs_mean",
        "train/dmd2_teacher_dist_abs_mean",
        "train/dmd2_x0_mean",
        "train/dmd2_x0_std",
        "train/x0_max_abs_diff",
        "train/x0_mean_abs_diff",
        "train/x0_mean_abs_diff_visual",
        "train/x0_mean_abs_diff_audio",
        "train/dmd2_grad_abs_mean_audio",
    ],
)
