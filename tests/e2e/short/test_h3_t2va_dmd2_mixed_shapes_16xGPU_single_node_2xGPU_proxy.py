"""E2E: the H3 DMD2 2-GPU proxy (test_h3_t2va_dmd2_16xGPU_single_node_2xGPU_proxy.py) with each prompt group
drawing its own canvas and video length, through the recipe's bucket flags: balanced_paired over (768x1344, 96),
(1344x768, 96) and (768x768, 144), so the run takes every shape once per cycle of 3 prompt groups. It covers a
group's shape reaching the H3 request (target.aspect_ratio / short_edge / duration_seconds), the DMD2 pairs labelled
with their shape, the one-shape micro-batches and the per-bucket x0 replay metrics, and a length two canvases share
(paired buckets may repeat a canvas or a length). No shape has more tokens than the proxy's own 768x1344 at 96
frames, so the 140 GB H200 holds it as it holds that proxy. Same knobs otherwise: 2 rollouts of 4 prompts, 2 critic
steps, LoRA, --deterministic-mode, so every metric is compared bit for bit.

The student steps on groups 1 and 3 of each rollout, which at --rollout-seed 42 draw (768x1344, 96) and
(768x768, 144) in both rollouts: their per-bucket replay metrics are checked, and each equals its paired twin bit for
bit. 1344x768 is rendered and trains the critic, but reaches no student step, so it has no per-bucket metric here.

The critic's frozen LoRA base is the teacher here (--teacher-from-lora-base), where that proxy loads one: the standard
was recorded with a loaded teacher, so the two give the same metrics bit for bit."""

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
        "--resolution-buckets",
        "768x1344,1344x768,768x768",
        "--num-frames-buckets",
        "96,96,144",
        "--pair-buckets",
        "--balanced-buckets",
        "--lora",
        "--extra-args",
        "--deterministic-mode --teacher-from-lora-base",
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
        "train/x0_mean_abs_diff_visual",
        "train/x0_mean_abs_diff_audio",
        "train/dmd2_grad_abs_mean_audio",
        "train/x0_mean_abs_diff_res_768x1344",
        "train/x0_mean_abs_diff_res_768x768",
        "train/x0_mean_abs_diff_frames_96",
        "train/x0_mean_abs_diff_frames_144",
    ],
)
