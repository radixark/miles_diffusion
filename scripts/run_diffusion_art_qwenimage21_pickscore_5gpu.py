"""Qwen-Image 2.1 PickScore DiffusionART, 5-GPU recipe.

resolution=512, num_steps=10 with the ODE sampler, every step trained, guidance=1.0 (2.1 is CFG-distilled),
LoRA rank 64 / alpha 128.

Per rollout: 16 prompts x 16 samples = 256 samples, two optimizer steps, each on half of every prompt's samples;
lr 3e-4 and grad clip 1.0, as in the DiffusionART authors' image configs.

Layout: four train GPUs colocated with four sgld engines, a fifth GPU for the PickScore reward worker.

Usage:
    python3 scripts/run_diffusion_art_qwenimage21_pickscore_5gpu.py
    python3 scripts/run_diffusion_art_qwenimage21_pickscore_5gpu.py --eval-interval 20
"""

from dataclasses import dataclass

import typer

import miles.utils.external_utils.command_utils as U

MODEL = "Qwen/Qwen-Image-2.1"
DATASET = "rockdu/miles-diffusion-datasets"
DATASET_SUBSET = "flowgrpo_pickscore"
WANDB_PROJECT = "miles-diffusion-art"
TRAIN_GPUS = 4


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    num_rollout: int = 100
    hf_checkpoint: str = MODEL
    data_dir: str = "/root/datasets"
    # > 0: score the test prompts before training and every this many rollouts
    eval_interval: int = 0
    extra_args: str = ""


def prepare(args: ScriptArgs) -> str:
    local_dir = U.hf_download_dataset(DATASET, include=f"{DATASET_SUBSET}/**", data_dir=args.data_dir)
    return f"{local_dir}/{DATASET_SUBSET}"


def execute(args: ScriptArgs, data_dir: str) -> None:
    run_name = f"diffusion_art_qwenimage21_pickscore_5gpu_{U.create_run_id()}"

    ckpt_args = (
        f"--hf-checkpoint {args.hf_checkpoint} --diffusion-model-family qwen_image21 --diffusion-task t2i "
        f"--save {args.output_dir}/{run_name}/ckpt --save-interval 20 "
    )

    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        f"--prompt-data {data_dir}/train.jsonl "
        "--input-key input "
        "--rollout-batch-size 16 "
        "--n-samples-per-prompt 16 "
        f"--num-rollout {args.num_rollout} "
        "--num-steps-per-rollout 2 "
        "--rollout-microgroup-size 8 "
        "--diffusion-num-steps 10 "
        "--diffusion-guidance-scale 1.0 "
        "--diffusion-true-cfg-scale 1.0 "
        "--diffusion-height 512 "
        "--diffusion-width 512 "
        "--rollout-patch-group qwen_image21 "
    )

    if args.eval_interval:
        eval_args = (
            f"--eval-prompt-data pickscore_test {data_dir}/test.jsonl "
            f"--eval-interval {args.eval_interval} "
            "--diffusion-eval-num-steps 20 "
        )
    else:
        eval_args = "--skip-eval-before-train "

    # The ODE rollout with every step a train pair; the loss needs no noise level and no clip range.
    art_args = (
        "--loss-type art "
        "--diffusion-sde-type ode "
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.sde_window "
        "--diffusion-num-sde-steps 10 "
    )

    optimizer_args = "--lr 3e-4 --clip-grad 1.0 --adam-beta2 0.999 --weight-decay 1e-4 "

    lora_args = (
        "--use-lora --lora-ipc-weight-sync --lora-rank 64 --lora-alpha 128 --lora-init-weights gaussian "
        # PEFT evaluates adapters unmerged; merging rounds differently in bf16.
        "--sglang-lora-merge-mode dynamic "
    )

    reward_args = (
        "--rm-type pickscore "
        "--pickscore-num-workers 1 "
        "--pickscore-num-gpus-per-worker 1.0 "
        "--pickscore-batch-size 8 "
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
        "--sglang-server-concurrency 4 "
        "--sglang-attention-backend torch_sdpa "
        # Resolves the engine config when --hf-checkpoint is a local directory without the model name.
        "--sglang-model-id Qwen-Image-2.1 "
        "--update-weight-buffer-size 1073741824 "
    )

    train_backend_args = (
        "--train-backend fsdp --fsdp-master-dtype fp32 --fsdp-reduce-dtype fp32 --diffusion-forward-dtype bf16 "
    )

    perf_args = "--gradient-checkpointing --micro-batch-size 8 "

    misc_args = (
        f"--actor-num-gpus-per-node {TRAIN_GPUS} "
        f"--rollout-num-gpus {TRAIN_GPUS} "
        "--rollout-num-gpus-per-engine 1 "
        f"--num-gpus-per-node {TRAIN_GPUS + 1} "
        "--colocate "
        "--deterministic-mode "
    )

    U.execute_train(
        train_args=(
            f"{ckpt_args} {rollout_args} {eval_args} {art_args} {optimizer_args} "
            f"{lora_args} {reward_args} {wandb_args} {sglang_args} {train_backend_args} {perf_args} "
            f"{misc_args} {args.extra_args}"
        ),
        num_gpus_per_node=TRAIN_GPUS + 1,
        config=args,
        extra_env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    data_dir = prepare(args)
    execute(args, data_dir)


if __name__ == "__main__":
    typer.run(main)
