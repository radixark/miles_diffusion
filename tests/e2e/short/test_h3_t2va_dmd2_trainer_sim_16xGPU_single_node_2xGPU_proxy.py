"""E2E: the H3 DMD2 2-GPU proxy (test_h3_t2va_dmd2_16xGPU_single_node_2xGPU_proxy.py) running backward simulation on
the FSDP trainer with engine denoising skipped (--dmd2-backward-simulation trainer --dmd2-skip-engine-denoising).

The engine stops before step 0 (rollout_stop_step_index=-1, zero DiT forwards), skips loading DiT (--skip-dit-load
since --eval-interval 0), and returns only the initial noise and conditioning; the trainer draws each sample's stop
step from its seed, rebuilds H3's visual and audio step grids from H3TrainPipelineConfig.rollout_step_grids, and steps
the student through 0..i in rank lockstep before the critic trains. Same knobs otherwise: 2 rollouts of 4 prompts, 2 critic steps of 2
samples, 1 student step on the last 2, LoRA over frozen bf16 bases, --deterministic-mode, so every metric is compared
bit for bit — including train/x0_max_abs_diff == 0.0 on both student steps."""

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
        "--deterministic-mode --dmd2-backward-simulation trainer --dmd2-skip-engine-denoising",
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
        "train/x0_mean_abs_diff",
        "train/x0_max_abs_diff",
        "train/x0_mean_abs_diff_visual",
        "train/x0_mean_abs_diff_audio",
        "train/dmd2_grad_abs_mean_audio",
    ],
)
