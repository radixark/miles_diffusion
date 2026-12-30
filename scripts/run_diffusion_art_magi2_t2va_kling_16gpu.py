"""MAGI-2 Base T2VA multi-stream DiffusionART (Kling AV reward setup) on 2x8 H200 GPUs with trainer rollout.

Both streams roll out deterministically (ODE) on the trainer (--rollout-denoise-backend trainer) and train as separate
StreamViews (--stream-mode separate):
  - R_video = z(VideoAlign) + z(PickScore)
  - R_audio = z(AudioBox PQ) + z(DeSync) + z(ImageBind)
with per-prompt-group item z-scoring (--rm-item-normalization group_zscore).

Key settings for 16x H200:
  - Trainer-side FSDP rollout: SGLang skips the 480B DiT and all VAEs (--skip-dit-load --vae-load-mode none), running
    only Qwen3.5-27B text encoding; FSDP denoises with EP=16 and decodes via Magi2TrainerDecoder (TurboVAE + EAR-VAE).
  - Non-expert LoRA only: MoE routed experts (W_gate_up, W_down) are excluded from --lora-target-modules.
  - Strong reference anchoring: --diffusion-art-reference-mse-beta 0.1 with --ref-mode lora_base.
  - 360p 16:9 canvas (640x352), 126 frames @ 25 fps (5.04 s, fits DeSync's 4.8 s window), VidProM T2VA prompts.

Usage on the head node of a 2-node Ray cluster:
    MILES_SCRIPT_EXTERNAL_RAY=1 python3 scripts/run_diffusion_art_magi2_t2va_kling_16gpu.py \
        --hf-checkpoint /scratch/MAGI-2 \
        --data-dir /personal/magi2-kling-data \
        --output-dir /scratch/magi2-kling-runs
"""

import os
import shlex
from dataclasses import dataclass
from pathlib import Path

import typer
from h3_vidprom_prompts import DEMO_PROMPTS, NUM_EVAL_TEST_PROMPTS, prepare_vidprom_prompts

import miles.utils.external_utils.command_utils as U

WANDB_PROJECT = "miles-diffusion-art"

# Every MAGI-2 projection EXCEPT the MoE routed experts (W_gate_up, W_down).
NON_EXPERT_LORA_MODULES = (
    "linear_qkv linear_proj gate_up_proj down_proj "
    "split_linear merge_linear "
    "shared_gate_up_proj shared_down_proj "
    "modality_gate_up_proj modality_down_proj"
)

REWARD_POOLS = ("videoalign", "pickscore", "audiobox", "desync", "imagebind")


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    hf_checkpoint: str = "/scratch/MAGI-2"
    num_rollout: int = 80
    rollout_batch_size: int = 16
    n_samples_per_prompt: int = 8
    num_steps_per_rollout: int = 2
    eval_interval: int = 5
    save_interval: int = 5
    lr: float = 1e-4
    lora_rank: int = 32
    reference_mse_beta: float = 0.1
    num_nodes: int = 2
    num_gpus_per_node: int = 8
    sequence_parallel_size: int = 4
    expert_parallel_size: int = 16
    rollout_num_gpus_per_engine: int = 4
    attention_backend: str = "_flash_3"
    width: int = 640
    height: int = 352
    num_frames: int = 126
    data_dir: str = "/personal/magi2-kling-data"
    run_name: str | None = None
    load: str | None = None
    extra_args: str = ""


def prepare(args: ScriptArgs) -> str:
    """Download and build the pinned VidProM T2VA prompt split."""
    return prepare_vidprom_prompts(args.data_dir)


def execute(args: ScriptArgs, prompt_dir: str) -> None:
    run_name = (
        args.run_name
        or f"magi2_t2va_kling_360p_ep{args.expert_parallel_size}_sp{args.sequence_parallel_size}_{U.create_run_id()}"
    )
    num_gpus = args.num_nodes * args.num_gpus_per_node

    ckpt_args = (
        f"--hf-checkpoint {shlex.quote(args.hf_checkpoint)} --diffusion-task t2va "
        "--hf-checkpoint-component transformer=base --diffusion-model-family magi2 "
        "--update-weight-target-module transformer "
        f"--save {shlex.quote(f'{args.output_dir}/{run_name}/ckpt')} "
        f"--save-interval {args.save_interval} --save-total-limit 2 "
    )
    if args.load:
        if not (Path(args.load) / "latest_checkpointed_iteration.txt").is_file():
            raise FileNotFoundError(f"--load {args.load} holds no checkpoint")
        ckpt_args += f"--load {shlex.quote(args.load)} "

    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        "--rollout-denoise-backend trainer "
        "--rollout-trainer-micro-batch-size 1 "
        f"--prompt-data {shlex.quote(f'{prompt_dir}/train.jsonl')} "
        "--input-key input "
        "--rollout-shuffle "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--num-steps-per-rollout {args.num_steps_per_rollout} "
        f"--num-rollout {args.num_rollout} "
        "--rollout-microgroup-size 1 "
        "--rollout-parser-num-workers 2 "
        "--micro-batch-size 1 "
        f"--global-batch-size {args.rollout_batch_size * args.n_samples_per_prompt // args.num_steps_per_rollout} "
        "--train-dp-split-mode contiguous "
    )

    eval_args = ""
    if args.eval_interval:
        eval_args = (
            f"--eval-interval {args.eval_interval} "
            f"--eval-prompt-data vidprom_eval {shlex.quote(f'{prompt_dir}/eval_media.jsonl')} "
            "--n-samples-per-eval-prompt 1 "
            "--diffusion-eval-num-steps 16 "
            f"--save-eval-media-dir {shlex.quote(f'{args.output_dir}/{run_name}/eval_media')} "
        )
        if args.load:
            eval_args += "--skip-eval-before-train "

    diffusion_args = (
        f"--diffusion-width {args.width} --diffusion-height {args.height} "
        f"--diffusion-output-num-frames {args.num_frames} --video-fps 25 "
        "--diffusion-num-steps 10 --diffusion-guidance-scale 1.0 "
    )

    art_args = (
        "--loss-type art "
        "--fsdp-supervised-streams visual,audio "
        "--stream-mode separate "
        "--diffusion-sde-type ode "
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.random_step_subset_and_return_last "
        "--diffusion-num-sde-steps 3 --diffusion-sde-window-range 0,5 "
        f"--diffusion-art-reference-mse-beta {args.reference_mse_beta} --ref-mode lora_base "
    )

    reward_args = (
        "--rm-type visual=videoalign+pickscore,audio=audiobox+desync+imagebind "
        "--rm-item-normalization group_zscore "
        "--pickscore-model-path yuvalkirstain/PickScore_v1 "
        "--pickscore-processor-path laion/CLIP-ViT-H-14-laion2B-s32B-b79K "
        "--pickscore-num-frames 8 "
        "--pickscore-batch-size 8 "
        "--audiobox-score-type pq "
        + "".join(f"--{rm}-reward-colocate --{rm}-num-workers 1 " for rm in REWARD_POOLS)
    )

    optimizer_args = (
        f"--lr {args.lr} --weight-decay 1e-4 --clip-grad 1.0 --adam-eps 1e-8 --seed 42 --rollout-seed 42 "
    )

    lora_args = (
        f"--use-lora --lora-rank {args.lora_rank} --lora-alpha {2 * args.lora_rank} "
        f"--lora-target-modules {NON_EXPERT_LORA_MODULES} "
        "--lora-forward merged "
        "--fsdp-frozen-params-in-forward-dtype "
    )

    wandb_args = U.get_default_wandb_args(
        __file__,
        run_id=run_name,
        project=WANDB_PROJECT,
        wandb_run_id=run_name,
        wandb_log_num_images=min(8, NUM_EVAL_TEST_PROMPTS + len(DEMO_PROMPTS)),
        wandb_log_image_interval=5,
    )
    if os.environ.get("WANDB_API_KEY"):
        wandb_args = wandb_args.replace(f"--wandb-key '{os.environ.get('WANDB_API_KEY')}' ", "")

    sp_extra = ""
    if args.sequence_parallel_size > 8:
        sp_extra = "--ulysses-degree 8 --ring-algorithm gather "

    sglang_args = (
        "--use-miles-router "
        "--sglang-server-concurrency 2 "
        f"--rollout-num-gpus {num_gpus} "
        f"--rollout-num-gpus-per-engine {args.rollout_num_gpus_per_engine} "
        f"--sglang-tp-size 1 --sglang-sp-degree {args.rollout_num_gpus_per_engine} "
        "--rollout-video-dtype uint8 "
        "--rollout-health-check-interval 60 "
        "--miles-router-health-check-failure-threshold 30 "
    )

    layout_args = (
        f"--actor-num-nodes {args.num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        f"--sequence-parallel-size {args.sequence_parallel_size} {sp_extra}"
        f"--expert-parallel-size {args.expert_parallel_size} "
        "--colocate "
    )

    train_backend_args = (
        "--train-backend fsdp --fsdp-master-dtype fp32 --fsdp-reduce-dtype fp32 --diffusion-forward-dtype bf16 "
        f"--fsdp-attention-backend {args.attention_backend} --gradient-checkpointing "
    )

    U.execute_train(
        train_args=(
            f"{ckpt_args} {rollout_args} {eval_args} {diffusion_args} {art_args} {reward_args} "
            f"{optimizer_args} {lora_args} {wandb_args} {sglang_args} {layout_args} "
            f"{train_backend_args} {args.extra_args}"
        ),
        num_gpus_per_node=args.num_gpus_per_node,
        config=args,
        extra_env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    execute(args, prepare(args))


if __name__ == "__main__":
    typer.run(main)
