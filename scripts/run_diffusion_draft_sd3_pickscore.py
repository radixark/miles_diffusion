"""SD3.5-medium DRaFT-LV with PickScore, 1-GPU colocate.

DRaFT-LV trains on the reward's own gradient: each rollout image is noised twice at sigma 0.12, denoised in one step,
decoded and scored, and the gradient runs back through PickScore, the VAE decoder and that step. Batch, LoRA rank,
learning rate and weight decay are the paper's large-scale setting. Unlike the paper, this samples SD3.5 with 25 Euler
steps at CFG 3.5, keeps CFG's negative branch out of the gradient, leaves out the gradient of the sampler's own last
step, and runs 400 steps at a constant learning rate instead of 10,000 at a decaying one.

Training on a reward's gradient invites reward hacking: the training reward can keep rising while the images get worse.
Check samples and a reward the run does not train on before picking a checkpoint. With --diffusion-draft-reward hps in
--extra-args, HPSv2.1 is trained on and the logged and evaluated PickScore is that other reward.

Usage:
    python3 scripts/run_diffusion_draft_sd3_pickscore.py
"""

import os
from dataclasses import dataclass
from pathlib import Path

import typer

import miles.utils.external_utils.command_utils as U

MODEL = "stabilityai/stable-diffusion-3.5-medium"
DATASET = "rockdu/miles-diffusion-datasets"
SUBSET = "flowgrpo_pickscore"
WANDB_PROJECT = "miles-diffusion-draft"


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    num_rollout: int = 400
    data_dir: str = "/root/datasets"
    eval_size: int = 128
    extra_args: str = ""


def prepare(args: ScriptArgs) -> str:
    local_dir = U.hf_download_dataset(DATASET, include=f"{SUBSET}/**", data_dir=args.data_dir)
    return f"{local_dir}/{SUBSET}"


def _eval_slice(data_dir: str, eval_size: int) -> str:
    """The first test prompts: one GPU samples them one by one, so all 2,048 would take longer than the training."""
    eval_data = Path(data_dir) / f"val_{eval_size}.jsonl"
    if not eval_data.exists():
        with open(Path(data_dir) / "test.jsonl") as f:
            lines = [next(f) for _ in range(eval_size)]
        eval_data.write_text("".join(lines))
    return str(eval_data)


def execute(args: ScriptArgs, data_dir: str) -> None:
    run_name = f"diffusion_draft_sd3_pickscore_{U.create_run_id()}"

    ckpt_args = (
        f"--hf-checkpoint {MODEL} --diffusion-task t2i --save {args.output_dir}/{run_name}/ckpt --save-interval 50 "
    )

    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        f"--prompt-data {data_dir}/train.jsonl "
        "--input-key input "
        f"--num-rollout {args.num_rollout} "
        "--rollout-batch-size 16 "
        "--n-samples-per-prompt 1 "
        "--rollout-microgroup-size 1 "
        "--num-steps-per-rollout 1 "
        "--diffusion-num-steps 25 "
        "--diffusion-guidance-scale 3.5 "
        "--diffusion-negative-prompt ' ' "
        "--diffusion-noise-level 0.0 "
        "--diffusion-sde-type ode "
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.ode_and_return_last "
        "--diffusion-height 512 "
        "--diffusion-width 512 "
    )

    eval_args = (
        "--diffusion-eval-num-steps 40 "
        f"--eval-prompt-data pickscore_val {_eval_slice(data_dir, args.eval_size)} --eval-interval 100 "
    )

    draft_args = (
        "--loss-type draft "
        "--diffusion-draft-reward pickscore "
        "--diffusion-draft-sigma 0.12 "
        "--diffusion-draft-num-noises 2 "
    )

    optimizer_args = "--lr 2e-4 --adam-beta2 0.999 --weight-decay 0.1 --clip-grad 1.0 "

    lora_args = "--use-lora --lora-ipc-weight-sync --lora-rank 32 --lora-alpha 64 --lora-init-weights gaussian "

    # The rollout reward is only logged; the paths also load the PickScore the loss differentiates.
    reward_args = (
        "--rm-type pickscore "
        "--pickscore-num-workers 1 "
        "--pickscore-batch-size 8 "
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
        # Merged into fp16 weights, an update smaller than half a unit in the last place would be lost.
        "--sglang-lora-merge-mode dynamic "
        "--sglang-dit-precision fp16 "
        "--sglang-vae-slicing "
        "--update-weight-buffer-size 2147483648 "
    )

    train_backend_args = "--train-backend fsdp --diffusion-forward-dtype bf16 "

    perf_args = "--gradient-checkpointing --micro-batch-size 8 "

    misc_args = (
        "--actor-num-gpus-per-node 1 "
        "--rollout-num-gpus 1 "
        "--rollout-num-gpus-per-engine 1 "
        "--num-gpus-per-node 1 "
        "--colocate "
    )

    U.execute_train(
        train_args=(
            f"{ckpt_args} {rollout_args} {eval_args} {draft_args} {optimizer_args} {lora_args} {reward_args} "
            f"{wandb_args} {sglang_args} {train_backend_args} {perf_args} {misc_args} {args.extra_args}"
        ),
        num_gpus_per_node=1,
        config=args,
        extra_env_vars={
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
        },
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    data_dir = prepare(args)
    execute(args, data_dir)


if __name__ == "__main__":
    typer.run(main)
