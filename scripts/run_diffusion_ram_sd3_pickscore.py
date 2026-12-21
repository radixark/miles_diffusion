"""SD3.5-medium RAM (Reinforce Adjoint Matching) with PickScore, 2-GPU colocate.

RAM samples under pi_old, the EMA copy, with a plain ODE; each sample's final image then trains the velocity at 8 noise
levels against a target built from the LoRA-free base model and the advantage. The reward multiplier is the authors'
PickScore value. Unlike their config, this samples 10 steps instead of 20, clips gradients at 1.0 and keeps Adam's
default beta2. Eval runs on pi_old; the authors evaluate a second EMA without the warmup.

Usage:
    python3 scripts/run_diffusion_ram_sd3_pickscore.py
"""

import os
from dataclasses import dataclass

import typer

import miles.utils.external_utils.command_utils as U

MODEL = "stabilityai/stable-diffusion-3.5-medium"
DATASET = "rockdu/miles-diffusion-datasets"
SUBSET = "flowgrpo_pickscore"
WANDB_PROJECT = "miles-diffusion-ram"


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    num_rollout: int = 200
    data_dir: str = "/root/datasets"
    extra_args: str = ""


def prepare(args: ScriptArgs) -> str:
    local_dir = U.hf_download_dataset(DATASET, include=f"{SUBSET}/**", data_dir=args.data_dir)
    return f"{local_dir}/{SUBSET}"


def execute(args: ScriptArgs, data_dir: str) -> None:
    run_name = f"diffusion_ram_sd3_pickscore_{U.create_run_id()}"

    ckpt_args = (
        f"--hf-checkpoint {MODEL} --diffusion-task t2i --save {args.output_dir}/{run_name}/ckpt --save-interval 20 "
    )

    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        f"--prompt-data {data_dir}/train.jsonl "
        "--input-key input "
        f"--num-rollout {args.num_rollout} "
        "--rollout-batch-size 48 "
        "--n-samples-per-prompt 24 "
        "--rollout-microgroup-size 24 "
        "--num-steps-per-rollout 1 "
        "--diffusion-num-steps 10 "
        "--diffusion-guidance-scale 2.0 "
        "--diffusion-negative-prompt ' ' "
        "--diffusion-noise-level 0.0 "
        "--diffusion-sde-type ode "
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.ode_and_return_last "
        "--diffusion-height 512 "
        "--diffusion-width 512 "
    )

    eval_args = (
        "--diffusion-eval-num-steps 40 --skip-eval-before-train "
        f"--eval-prompt-data pickscore_test {data_dir}/test.jsonl --eval-interval 30 "
    )

    ram_args = (
        "--loss-type ram "
        "--diffusion-ram-reward-multiplier 1000 "
        "--diffusion-ram-num-targets 8 "
        "--fsdp-flow-shift 3.0 "
        "--advantage-estimator grpo "
        "--globalize-reward-std "
    )

    ema_args = (
        "--use-ema "
        "--rollout-weights ema "
        "--ema-decay-init 0.0 "
        "--ema-decay-ramp 0.01 "
        "--ema-decay-max 0.9 "
        "--ema-decay-flat-steps 0 "
    )

    optimizer_args = "--lr 3e-4 --adam-beta2 0.999 --weight-decay 1e-4 --clip-grad 1.0 "

    lora_args = "--use-lora --lora-ipc-weight-sync --lora-rank 32 --lora-alpha 64 --lora-init-weights gaussian "

    reward_args = (
        "--rm-type pickscore "
        "--pickscore-num-workers 1 "
        "--pickscore-batch-size 24 "
        "--pickscore-reward-colocate "
        "--pickscore-processor-path laion/CLIP-ViT-H-14-laion2B-s32B-b79K "
        "--pickscore-model-path yuvalkirstain/PickScore_v1 "
    )

    wandb_args = U.get_default_wandb_args(
        __file__, run_id=run_name, project=WANDB_PROJECT, wandb_log_num_images=8, wandb_log_image_interval=10
    )

    sglang_args = (
        "--use-miles-router "
        "--rollout-fetch-in-parser "
        "--rollout-parser-num-workers 16 "
        "--sglang-server-concurrency 8 "
        "--sglang-lora-merge-mode merge "
        "--sglang-dit-precision fp16 "
        "--sglang-vae-slicing "
        "--update-weight-buffer-size 2147483648 "
    )

    train_backend_args = "--train-backend fsdp --diffusion-forward-dtype fp16 "

    perf_args = "--gradient-checkpointing --micro-batch-size 16 "

    misc_args = (
        "--actor-num-gpus-per-node 2 "
        "--rollout-num-gpus 2 "
        "--rollout-num-gpus-per-engine 1 "
        "--num-gpus-per-node 2 "
        "--colocate "
        "--deterministic-mode "
    )

    U.execute_train(
        train_args=(
            f"{ckpt_args} {rollout_args} {eval_args} {ram_args} {ema_args} "
            f"{optimizer_args} {lora_args} {reward_args} {wandb_args} {sglang_args} "
            f"{train_backend_args} {perf_args} {misc_args} {args.extra_args}"
        ),
        num_gpus_per_node=2,
        config=args,
        extra_env_vars={
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
        },
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    execute(args, prepare(args))


if __name__ == "__main__":
    typer.run(main)
