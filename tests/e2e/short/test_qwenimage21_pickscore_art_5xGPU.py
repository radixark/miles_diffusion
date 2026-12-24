"""E2E: Qwen-Image 2.1 PickScore DiffusionART, 5-GPU (4 colocated FSDP DP=4 +
sglang rollout engines, 1 dedicated pickscore GPU) — runs the example script's
real configuration and checks its metric series against the registered standard
(tests/ci/fixtures/e2e_standards/). Runs with --deterministic-mode, so every
metric is compared strictly, bit for bit.

Only --num-rollout is cut down, 100 -> 2: each rollout takes two optimizer
steps (step 1 stores v_old with zero masking; step 2 exercises the trust-region
mask against v_old), and the second rollout covers one weight-sync round trip.
"""

from tests.ci.e2e_metrics_registry import register_e2e_ci

register_e2e_ci(
    est_time=1200,
    suite="stage-c-5-gpu-h200",
    script="scripts/run_diffusion_art_qwenimage21_pickscore_5gpu.py",
    args=["--num-rollout", "2", "--extra-args", "--use-output-store --output-store-mooncake-master 127.0.0.1:50069"],
    labels=["e2e"],
    metrics=[
        "rollout/reward/raw_num_samples",
        "rollout/reward/raw_mean",
        "rollout/reward/raw_median",
        "rollout/reward/raw_std",
        "train/loss",
        "train/grad_norm",
        "train/art_guided_frac",
        "train/art_masked_frac",
        "train/art_step_kl",
    ],
)
