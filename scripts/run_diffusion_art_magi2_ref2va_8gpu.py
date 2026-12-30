"""MAGI-2 Ref2VA DiffusionART-Flash with LoRA on MultiRef-Compass, scored by DOVER++: one node of 8 colocated B300s.

scripts/h3_multiref_compass's Flow-GRPO recipe for MiniMax H3, on MAGI-2: the same dataset, reward, LoRA learning rate,
10 sampling steps and 5 s clips, with the video trained and the audio rolled out only. What differs: DiffusionART-Flash
on two of the first four steps in place of Flow-GRPO, and 448x256, half of MAGI-2's 896x512, so that one node gets
through a rollout. A reference image is about 4,100 rows at any output size, next to 14,784 for the video.

DOVER's code is under the S-Lab License 1.0 (non-commercial). The reward reads neither the prompt nor the references
and is easily reward-hacked; see docs/models/magi2/magi2.md.

Usage:
    python3 scripts/run_diffusion_art_magi2_ref2va_8gpu.py --hf-checkpoint /data/MAGI-2/ckpt --data-dir /data/datasets
"""

import os
import shlex
from dataclasses import dataclass
from pathlib import Path

import typer
from huggingface_hub import hf_hub_download

import miles.utils.external_utils.command_utils as U

DATASET = "zxhhhhhh/MultiRef-Compass"
DATASET_REVISION = "fd20c0ce439399d8dd0e2fbd6fff9ab0cdda9b7d"
DOVER_REPO, DOVER_CHECKPOINT = "teowu/DOVER", "DOVER_plus_plus.pth"
DOVER_REVISION = "841d2f90f8ed5e30e7d60213fd6b4354fd56b06c"
CONVERTER = Path(__file__).parent / "h3_multiref_compass/convert_multiref_compass.py"
WANDB_PROJECT = "miles-diffusion-magi2-art"
NUM_GPUS = 8


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    hf_checkpoint: str = "/root/models/MAGI-2/ckpt"
    data_dir: str = "/root/datasets"
    num_rollout: int = 80
    rollout_batch_size: int = 8
    n_samples_per_prompt: int = 8
    lora_rank: int = 32
    lr: float = 3e-4
    # In rollouts; the base model is scored too, before the first one.
    eval_interval: int = 10
    # The first eval_size of the 64 rows of eval.jsonl, which take the boards in turn.
    eval_size: int = 32
    # In rollouts. The newest two checkpoints are kept.
    save_interval: int = 2
    # The ckpt directory of an earlier run to continue from.
    load: str = ""
    # B300s need FlashAttention-4, H200s take _flash_3.
    attention_backend: str = "_flash_4"
    run_name: str = ""
    extra_args: str = ""


def prepare(args: ScriptArgs) -> tuple[Path, str]:
    """Download MultiRef-Compass and convert it, and download DOVER++; returns the rows folder and the checkpoint."""
    dataset_dir = U.hf_download_dataset(DATASET, data_dir=args.data_dir, revision=DATASET_REVISION)
    rows_dir = Path(dataset_dir) / "magi2_ref2va"
    U.exec_command(
        f"python3 {shlex.quote(str(CONVERTER))} {shlex.quote(dataset_dir)} {shlex.quote(str(rows_dir))} magi2"
    )
    with open(rows_dir / "eval.jsonl") as rows:
        (rows_dir / f"val_{args.eval_size}.jsonl").write_text("".join(next(rows) for _ in range(args.eval_size)))
    dover_checkpoint = hf_hub_download(
        DOVER_REPO, DOVER_CHECKPOINT, revision=DOVER_REVISION, local_dir=f"{args.data_dir}/DOVER"
    )
    return rows_dir, dover_checkpoint


def execute(args: ScriptArgs, rows_dir: Path, dover_checkpoint: str) -> None:
    run_name = args.run_name or f"magi2_ref2va_art_lora{args.lora_rank}_{U.create_run_id()}"

    ckpt_args = (
        f"--hf-checkpoint {args.hf_checkpoint} --hf-checkpoint-component transformer=base "
        "--diffusion-model-family magi2 --update-weight-target-module transformer "
        f"--save {args.output_dir}/{run_name}/ckpt --save-interval {args.save_interval} --save-total-limit 2 "
    )
    if args.load:
        # The trainer starts from the base model when it finds no checkpoint there.
        if not (Path(args.load) / "latest_checkpointed_iteration.txt").is_file():
            raise FileNotFoundError(f"--load {args.load} holds no checkpoint")
        ckpt_args += f"--load {args.load} "
    elif (Path(args.output_dir) / run_name / "ckpt/latest_checkpointed_iteration.txt").is_file():
        raise FileExistsError(
            f"{args.output_dir}/{run_name} holds a run: continue it with --load, or name this one apart"
        )

    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        f"--prompt-data {rows_dir}/train.jsonl --input-key input --rollout-shuffle "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--num-rollout {args.num_rollout} "
        "--num-steps-per-rollout 2 "
    )
    # A rollout's few prompts are new each time, so its rewards are noisy; these are the same prompts and seeds each time.
    eval_args = (
        f"--eval-prompt-data ref2va_val {rows_dir}/val_{args.eval_size}.jsonl --n-samples-per-eval-prompt 1 "
        f"--eval-interval {args.eval_interval} --save-eval-media-dir {args.output_dir}/{run_name}/eval_media "
    )
    if args.load:
        eval_args += "--skip-eval-before-train "

    diffusion_args = (
        # 130 frames, not 126: DOVER++'s aesthetic half reads every (frames // 32)th frame, 32 of them.
        "--diffusion-width 448 --diffusion-height 256 --diffusion-output-num-frames 130 --diffusion-fps 25 "
        "--diffusion-num-steps 10 --diffusion-guidance-scale 1.0 "
    )

    art_args = (
        "--loss-type art --fsdp-supervised-streams visual "
        "--diffusion-sde-type ode "
        # ART-Flash: each clip trains two of its first four steps, drawn for it alone.
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.random_step_subset_and_return_last "
        "--diffusion-num-sde-steps 2 --diffusion-sde-window-range 0,4 "
        # The reward reads neither the prompt nor the references: this holds the policy to the base model and logs its drift.
        "--diffusion-art-reference-mse-beta 1e-3 --ref-mode lora_base "
    )

    reward_args = (
        "--rm-type dover --dover-score-type overall --dover-reward-colocate --dover-batch-size 4 "
        f"--dover-checkpoint-path {shlex.quote(dover_checkpoint)} "
    )

    optimizer_args = f"--lr {args.lr} --weight-decay 1e-4 --clip-grad 1.0 --seed 42 --rollout-seed 42 "

    lora_args = (
        f"--use-lora --lora-rank {args.lora_rank} --lora-alpha {2 * args.lora_rank} "
        # The forward runs on the merged weights the rollout gets, so both compute alike.
        "--lora-forward merged "
        # The frozen base in bf16: fp32 would take 225 GiB of each GPU.
        "--fsdp-frozen-params-in-forward-dtype "
    )

    # The run's name is its wandb id too: a restart under the same --run-name continues the same curves.
    wandb_args = U.get_default_wandb_args(
        __file__,
        run_id=run_name,
        project=WANDB_PROJECT,
        wandb_run_id=run_name,
        wandb_log_num_images=4,
        wandb_log_image_interval=5,
    )
    # The ray cluster this script starts inherits WANDB_API_KEY. On the command line the key would reach the log and the
    # run's config.
    wandb_args = wandb_args.replace(f"--wandb-key '{os.environ.get('WANDB_API_KEY')}' ", "")

    layout_args = (
        f"--num-gpus-per-node {NUM_GPUS} --actor-num-gpus-per-node {NUM_GPUS} "
        # The trainer and the engine take turns on the GPUs; the engine drops its DiT while the trainer has them.
        "--colocate --offload-rollout-drop-weights "
        f"--sequence-parallel-size {NUM_GPUS} --expert-parallel-size {NUM_GPUS} "
        f"--rollout-num-gpus-per-engine {NUM_GPUS} --sglang-tp-size 1 --sglang-sp-degree {NUM_GPUS} "
        "--use-miles-router --sglang-server-concurrency 1 "
        # The router never takes back an engine it gave up on, and this is the only one.
        "--rollout-health-check-interval 60 --miles-router-health-check-failure-threshold 30 "
    )

    train_backend_args = (
        "--train-backend fsdp --fsdp-master-dtype fp32 --fsdp-reduce-dtype fp32 --diffusion-forward-dtype bf16 "
        f"--fsdp-attention-backend {args.attention_backend} --gradient-checkpointing --micro-batch-size 1 "
    )

    U.execute_train(
        train_args=(
            f"{ckpt_args} {rollout_args} {eval_args} {diffusion_args} {art_args} {reward_args} {optimizer_args} {lora_args} "
            f"{wandb_args} {layout_args} {train_backend_args} {args.extra_args}"
        ),
        num_gpus_per_node=NUM_GPUS,
        config=args,
        # torch 2.11 cannot share expandable segments between the trainer and the engine on some Blackwell systems.
        extra_env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"},
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    execute(args, *prepare(args))


if __name__ == "__main__":
    typer.run(main)
