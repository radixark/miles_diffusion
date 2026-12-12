"""MiniMax H3 Ref2VA 4-step DMD2 on one 4-GPU node: the backward-simulation A/B, at a reduced scale.

Three arms share every knob, seed, prompt order, initial noise and stop step, and differ only in who samples the
student and how the engine applies its LoRA:

    engine-merge     the engine samples the student, with the LoRA merged into its bf16 weights (the recipe default)
    engine-dynamic   the engine samples the student, with the LoRA applied unmerged
    trainer          the student's own FSDP forward samples it from the engine's initial noise
                     (--dmd2-backward-simulation trainer); the engine still rolls out, unmerged, for the drift metrics

engine-merge vs engine-dynamic isolates the merge rounding; engine-dynamic vs trainer isolates the kernel-level
mismatch between the engine's forward and the trainer's.

Recipe: LoRA (rank 128) student and critic over frozen bf16 bases, frozen MiniMax-H3 teacher unguided, 4 steps on the
shift-12 visual / shift-3 audio grid, plain Euler, critic in x0 space on the shift-12 / shift-3 grid, PDMD on, both
streams distilled. Clips are 5 s on the 16:9 canvas at short edge 384, with reference media scaled to the canvas area,
as the Ref2VA Flow-GRPO recipe renders them.

Prompts: an Omni-R2V Ref2VA prompt set exported by ref2va-distill-data (dataset/train.jsonl, read by --input-key
prompt, conditions resolved next to the file).

Usage (single node; the script starts its own ray cluster):
    python3 scripts/run_diffusion_dmd2_h3_ref2va_backward_simulation_ab.py --arm trainer \
        --prompt-data /scratch/sim-ab/dataset/train.jsonl --output-dir /scratch/sim-ab/runs
"""

from dataclasses import dataclass

import typer

import miles.utils.external_utils.command_utils as U

MODEL = "MiniMaxAI/MiniMax-H3"
ARMS = {
    "engine-merge": ("engine", "merge"),
    "engine-dynamic": ("engine", "dynamic"),
    "trainer": ("trainer", "dynamic"),
}


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    arm: str = "trainer"
    prompt_data: str = "/scratch/sim-ab/dataset/train.jsonl"
    eval_prompt_data: str = ""
    num_rollout: int = 60
    # critic_steps_per_rollout critic steps; the student steps on the last rollout_batch_size / critic_steps samples.
    rollout_batch_size: int = 20
    critic_steps_per_rollout: int = 5
    lora_rank: int = 128
    lora_alpha: int = 128
    # 0 disables eval / checkpoints.
    eval_interval: int = 0
    save_interval: int = 30
    num_gpus_per_node: int = 4
    height: int = 384
    width: int = 672
    num_frames: int = 120
    run_name: str = ""
    extra_args: str = ""


def execute(args: ScriptArgs) -> None:
    if args.arm not in ARMS:
        raise ValueError(f"--arm must be one of {sorted(ARMS)}, got {args.arm!r}")
    backward_simulation, merge_mode = ARMS[args.arm]
    run_name = args.run_name or f"dmd2_h3_ref2va_sim_ab_{args.arm}_{U.create_run_id()}"
    run_dir = f"{args.output_dir}/{run_name}"

    model_args = (
        f"--hf-checkpoint {MODEL} --diffusion-task ref2va "
        "--update-weight-target-module transformer --hf-checkpoint-component transformer=transformer_ref "
        f"--teacher-load {MODEL} "
    )
    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        f"--prompt-data {args.prompt_data} "
        "--input-key prompt "
        "--rollout-shuffle "
        f"--rollout-batch-size {args.rollout_batch_size} "
        "--n-samples-per-prompt 1 "
        "--num-steps-per-rollout 1 "
        "--rollout-microgroup-size 1 "
        "--rm-type none "
        "--rollout-video-dtype uint8 "
        f"--num-rollout {args.num_rollout} "
    )
    diffusion_args = (
        "--diffusion-num-steps 4 "
        "--diffusion-guidance-scale 1.0 "
        f"--diffusion-height {args.height} --diffusion-width {args.width} "
        f"--diffusion-output-num-frames {args.num_frames} "
        "--diffusion-h3-reference-resize-mode match "
        "--diffusion-flow-shift 12.0 "
        "--diffusion-audio-flow-shift 3.0 "
        "--diffusion-fps 24 "
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.stop_at_random_step "
        "--diffusion-sde-type ode "
    )
    dmd2_args = (
        "--loss-type dmd2 "
        "--dmd2-teacher-guidance-scale 1.0 "
        f"--dmd2-critic-steps-per-rollout {args.critic_steps_per_rollout} "
        "--dmd2-score-sigma-range 0.001 0.999 "
        "--dmd2-critic-loss-space x0 "
        "--dmd2-pdmd "
        f"--dmd2-backward-simulation {backward_simulation} "
        "--fsdp-flow-shift visual=12.0,audio=3.0 "
        "--fsdp-supervised-streams visual,audio "
    )
    lora_args = (
        f"--use-lora --lora-ipc-weight-sync --lora-rank {args.lora_rank} --lora-alpha {args.lora_alpha} "
        f"--sglang-lora-merge-mode {merge_mode} "
        "--lr 1e-4 --critic-lr 1e-4 --weight-decay 0.01 "
        "--fsdp-master-dtype bf16 --fsdp-reduce-dtype bf16 "
    )
    train_args = (
        "--train-backend fsdp --diffusion-forward-dtype bf16 --fsdp-attention-backend _flash_4 "
        "--gradient-checkpointing --deterministic-mode "
        # Model only (2.6 GB per group at rank 128): node-local /scratch is small and shared.
        f"--save {run_dir}/ckpt --save-interval {args.save_interval} --no-save-optim "
    )
    eval_args = ""
    if args.eval_interval > 0 and args.eval_prompt_data:
        eval_args = (
            f"--eval-interval {args.eval_interval} "
            f"--eval-prompt-data ref2va_eval {args.eval_prompt_data} "
            "--n-samples-per-eval-prompt 1 "
            f"--save-eval-media-dir {run_dir}/eval_media "
        )
    sglang_args = (
        "--use-miles-router "
        "--sglang-model-variant ref2va "
        "--sglang-server-concurrency 2 "
        "--sglang-tp-size 2 "
        "--sglang-sp-degree 1 "
        "--sglang-ulysses-degree 1 "
        "--sglang-ring-degree 1 "
        "--sglang-dit-precision bf16 "
        "--update-weight-buffer-size 2147483648 "
    )
    topology_args = (
        "--actor-num-nodes 1 "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        f"--rollout-num-gpus {args.num_gpus_per_node} "
        "--rollout-num-gpus-per-engine 2 "
        f"--rollout-parser-num-workers {args.num_gpus_per_node} "
        "--colocate "
        "--rollout-health-check-interval 60 "
        "--miles-router-health-check-failure-threshold 30 "
    )

    U.execute_train(
        train_args=(
            f"{model_args} {rollout_args} {diffusion_args} {dmd2_args} {lora_args} {train_args} {eval_args} "
            f"{sglang_args} {topology_args} {args.extra_args}"
        ),
        num_gpus_per_node=args.num_gpus_per_node,
        config=args,
        extra_env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    execute(args)


if __name__ == "__main__":
    typer.run(main)
