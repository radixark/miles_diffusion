"""MiniMax H3 Ref2VA Flow-GRPO on MultiRef-Compass, scored by DOVER++, on 2 nodes x 8 colocated GPUs.

The launcher downloads MultiRef-Compass and DOVER++ at pinned revisions into --data-dir and converts the dataset there
on every launch. The reward is DOVER++'s overall score (technical + aesthetic); DOVER's code is under the S-Lab License
1.0 (non-commercial) and the teowu/DOVER weights' card says MIT, and whoever runs this recipe complies with both. Only
the video is trained; the audio rolls out as ode. Clips are 5 s on the 16:9 canvas at short edge 384 (MiniMax verifies
only 768), with reference images scaled to the canvas area to keep the sequences short.

--data-dir and --output-dir must be one path on every node. On a host with fragmented memory, pass
NUMPY_MADVISE_HUGEPAGE=0 through --extra-env-vars, or the trainer's output-store reads can stall for minutes.

Usage, on the head of a ray cluster brought up as in docs/user-guide/launch-script.md (Multi-node training):
    MILES_SCRIPT_EXTERNAL_RAY=1 python3 scripts/h3_multiref_compass/run_diffusion_grpo_h3_ref2va_16gpu_multinode.py \
        --data-dir <shared>/datasets --output-dir <shared>/runs
Single node (the script starts its own ray cluster):
    python3 scripts/h3_multiref_compass/run_diffusion_grpo_h3_ref2va_16gpu_multinode.py --num-nodes 1
"""

import shlex
from dataclasses import dataclass
from pathlib import Path

import typer
from huggingface_hub import hf_hub_download

import miles.utils.external_utils.command_utils as U
from miles.utils.http_utils import get_host_info

MODEL = "MiniMaxAI/MiniMax-H3"
DATASET = "zxhhhhhh/MultiRef-Compass"
DATASET_REVISION = "fd20c0ce439399d8dd0e2fbd6fff9ab0cdda9b7d"
DOVER_REPO = "teowu/DOVER"
DOVER_REVISION = "841d2f90f8ed5e30e7d60213fd6b4354fd56b06c"
DOVER_CHECKPOINT = "DOVER_plus_plus.pth"
CONVERTER = Path(__file__).with_name("convert_multiref_compass.py")
WANDB_PROJECT = "miles-diffusion-grpo"


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    num_rollout: int = 80
    rollout_batch_size: int = 32
    n_samples_per_prompt: int = 8
    num_steps_per_rollout: int = 2
    eval_interval: int = 5
    # The first eval_size rows of eval.jsonl: four per board.
    eval_size: int = 16
    save_interval: int = 5
    # Colocated train + rollout GPUs; one node starts its own ray cluster.
    num_nodes: int = 2
    data_dir: str = "/root/datasets"
    extra_args: str = ""


def prepare(args: ScriptArgs) -> tuple[str, str]:
    """Download MultiRef-Compass and convert it, and download DOVER++; returns the rows folder and the checkpoint."""
    dataset_dir = U.hf_download_dataset(DATASET, data_dir=args.data_dir, revision=DATASET_REVISION)
    rows_dir = f"{dataset_dir}/h3_ref2va"
    U.exec_command(f"python3 {shlex.quote(str(CONVERTER))} {shlex.quote(dataset_dir)} {shlex.quote(rows_dir)}")
    dover_checkpoint = hf_hub_download(
        DOVER_REPO, DOVER_CHECKPOINT, revision=DOVER_REVISION, local_dir=f"{args.data_dir}/DOVER"
    )
    return rows_dir, dover_checkpoint


def _eval_slice(rows_dir: str, eval_size: int) -> str:
    """The first eval_size rows of eval.jsonl, rewritten on every launch as the rows are."""
    eval_data = Path(rows_dir) / f"val_{eval_size}.jsonl"
    with open(Path(rows_dir) / "eval.jsonl") as f:
        lines = [next(f) for _ in range(eval_size)]
    eval_data.write_text("".join(lines))
    return str(eval_data)


def execute(args: ScriptArgs, rows_dir: str, dover_checkpoint: str) -> None:
    run_name = f"diffusion_grpo_h3_ref2va_{U.create_run_id()}"

    ckpt_args = (
        f"--hf-checkpoint {MODEL} --diffusion-task ref2va "
        "--update-weight-target-module transformer --hf-checkpoint-component transformer=transformer_ref "
        f"--save {args.output_dir}/{run_name}/ckpt "
        f"--save-interval {args.save_interval} "
    )

    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        f"--prompt-data {rows_dir}/train.jsonl "
        "--input-key input "
        "--rollout-shuffle "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--num-steps-per-rollout {args.num_steps_per_rollout} "
        f"--num-rollout {args.num_rollout} "
        "--rollout-microgroup-size 1 "
        "--rollout-parser-num-workers 2 "
        "--micro-batch-size-sample 1 "
        "--micro-batch-size-tstep 1 "
        "--diffusion-train-iter-order sample_major "
        # a reference-video row costs more than an image row: deal samples round-robin so no rank holds a whole group
        "--train-dp-split-mode stride "
    )

    diffusion_args = (
        "--diffusion-num-steps 10 "
        "--diffusion-guidance-scale 1.0 "
        "--diffusion-noise-level 0.8 "
        "--diffusion-sde-type visual=cps,audio=ode --fsdp-supervised-streams visual "
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.sde_window "
        "--diffusion-num-sde-steps 3 "
        "--diffusion-sde-window-range 0,9 "
        # H3's 16:9 canvas at short edge 384
        "--diffusion-height 384 --diffusion-width 672 "
        # 5 s at H3's 24 fps
        "--diffusion-output-num-frames 120 "
        "--diffusion-h3-reference-resize-mode match "
        "--diffusion-audio-flow-shift 3.0 "
        "--diffusion-flow-shift 12.0 "
        "--diffusion-fps 24 "
    )

    eval_args = ""
    if args.eval_interval:
        eval_args = (
            f"--eval-interval {args.eval_interval} "
            f"--eval-prompt-data ref2va_val {_eval_slice(rows_dir, args.eval_size)} "
            "--n-samples-per-eval-prompt 1 "
            "--diffusion-eval-num-steps 20 "
        )

    grpo_args = (
        "--advantage-estimator grpo --globalize-reward-std --diffusion-clip-range 1e-4 --diffusion-kl-beta 0.0 "
    )

    optimizer_args = "--lr 3e-4 --weight-decay 1e-4 --adam-eps 1e-8 "

    lora_args = "--use-lora --lora-ipc-weight-sync --lora-rank 64 --lora-alpha 128 "

    reward_args = (
        "--rm-type dover "
        "--dover-score-type overall "
        f"--dover-checkpoint-path {shlex.quote(dover_checkpoint)} "
        "--dover-reward-colocate "
        "--dover-batch-size 4 "
    )

    wandb_args = U.get_default_wandb_args(__file__, run_id=run_name, project=WANDB_PROJECT, wandb_log_num_images=4)

    sglang_args = (
        "--use-miles-router "
        "--sglang-model-variant ref2va "
        "--sglang-server-concurrency 2 "
        # merging the LoRA into bf16 engine weights rounds away about half of its update
        "--sglang-lora-merge-mode dynamic "
        "--sglang-tp-size 2 "
        "--sglang-sp-degree 1 "
        "--sglang-ulysses-degree 1 "
        "--sglang-ring-degree 1 "
        "--sglang-dit-precision bf16 "
        # the conditioning cache pins a snapshot per unseen shape, and multiref rollouts keep bringing new ones
        "--sglang-disable-conditioning-cache "
        "--update-weight-buffer-size 2147483648 "
        f"--use-output-store --output-store-mooncake-master {get_host_info()[1]}:50071 "
        "--rollout-video-dtype uint8 "
    )

    train_backend_args = (
        "--train-backend fsdp --diffusion-forward-dtype bf16 --fsdp-attention-backend _flash_4 "
        f"--dp-replicate-size {args.num_nodes} "
    )

    perf_args = "--gradient-checkpointing "

    num_gpus = args.num_nodes * 8
    misc_args = (
        f"--actor-num-nodes {args.num_nodes} "
        "--actor-num-gpus-per-node 8 "
        f"--rollout-num-gpus {num_gpus} "
        "--rollout-num-gpus-per-engine 2 "
        "--num-gpus-per-node 8 "
        "--colocate "
        "--deterministic-mode "
        "--rollout-health-check-interval 60 "
        "--miles-router-health-check-failure-threshold 30 "
    )

    U.execute_train(
        train_args=(
            f"{ckpt_args} {rollout_args} {diffusion_args} {eval_args} {grpo_args} {optimizer_args} "
            f"{lora_args} {reward_args} {wandb_args} {sglang_args} {train_backend_args} {perf_args} "
            f"{misc_args} {args.extra_args}"
        ),
        num_gpus_per_node=8,
        config=args,
        extra_env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    execute(args, *prepare(args))


if __name__ == "__main__":
    typer.run(main)
