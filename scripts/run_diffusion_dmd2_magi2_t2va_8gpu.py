"""MAGI-2 T2VA / Ref2VA 4-step DMD2 distillation with LoRA and pDMD at 720p (5 s, 25 fps).

Data-free distillation from MAGI-2 Base (16 steps, unguided, shifts 7.0 / 3.0) to a 4-step student:
  * LoRA student and critic (default rank 32, alpha 64) over frozen bf16 bases; the critic shares its frozen base as
    the teacher (--teacher-from-lora-base);
  * both video and audio streams are distilled (--fsdp-supervised-streams visual,audio) with pDMD (--dmd2-pdmd),
    critic x0 loss, TTUR 5 (--dmd2-critic-steps-per-rollout 5), and scoring shifts visual=5.0,audio=2.142857;
  * default 1280x720, 126 frames at 25 fps with 44.1 kHz stereo audio; training rollouts skip VAE decode
    (--rm-type none) and T2VA eval decodes MP4 clips.

Multi-node (--num-nodes > 1): start the Ray cluster across all nodes first (see docs/user-guide/launch-script.md),
then submit on the head node with MILES_SCRIPT_EXTERNAL_RAY=1 and a shared --output-dir visible on every node.

Usage:
    python3 scripts/run_diffusion_dmd2_magi2_t2va_8gpu.py --hf-checkpoint /data/MAGI-2/ckpt --data-dir /data/datasets
    python3 scripts/run_diffusion_dmd2_magi2_t2va_8gpu.py --hf-checkpoint /data/MAGI-2/ckpt --reference teacher
    MILES_SCRIPT_EXTERNAL_RAY=1 python3 scripts/run_diffusion_dmd2_magi2_t2va_8gpu.py \\
        --hf-checkpoint /shared/MAGI-2/ckpt --output-dir /shared/runs --num-nodes 4 --num-gpus 8 \\
        --attention-backend _flash_3 --diffusion-task ref2va --rollout-denoise-backend trainer \\
        --non-expert-lora-only --save-total-limit 20 \\
        --prompt-data /shared/ref2va/magi2_ref2va/train.jsonl --input-key prompt --eval-interval 0
"""

import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

import typer

import miles.utils.external_utils.command_utils as U
from miles.backends.fsdp_utils.configs.magi2 import NON_EXPERT_LORA_TARGETS

WANDB_PROJECT = "miles-diffusion-magi2-dmd2"
NUM_GPUS = 8
PREPARE_VIDPROM = Path(__file__).with_name("prepare_vidprom.py")
NUM_EVAL_MEDIA_PROMPTS = 26


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    hf_checkpoint: str = "/root/models/MAGI-2/ckpt"
    data_dir: str = "/root/datasets"
    # Optional prebuilt prompt JSONL; required for --diffusion-task ref2va, skips VidProM when eval is off.
    prompt_data: str = ""
    input_key: str = "input"
    # "t2va" (text-to-audio-video) or "ref2va" (reference-conditioned audio-video).
    diffusion_task: str = "t2va"
    width: int = 1280
    height: int = 720
    num_gpus: int = NUM_GPUS
    num_rollout: int = 200
    # Must be divisible by critic_steps_per_rollout: 20 = 5 critic steps x 4 samples + 1 actor step of 4.
    rollout_batch_size: int = 20
    critic_steps_per_rollout: int = 5
    lora_rank: int = 32
    non_expert_lora_only: bool = False
    # "engine" (sglang DiT) or "trainer" (0-step sglang encode + FSDP trainer denoising).
    rollout_denoise_backend: str = "engine"
    lr: float = 1e-4
    critic_lr: float = 1e-4
    # In rollouts; 0 disables eval / checkpoints.
    eval_interval: int = 10
    # Prefix of eval_media.jsonl to render (1..26: 16 test + 10 AV demo prompts).
    eval_size: int = NUM_EVAL_MEDIA_PROMPTS
    save_interval: int = 10
    # Newest N checkpoints to keep; 0 keeps all checkpoints.
    save_total_limit: int = 2
    # Actor checkpoint directory to resume from; its sibling <load>_critic holds the critic.
    load: str = ""
    # B200/B300 need FlashAttention-4, H200s take _flash_3.
    attention_backend: str = "_flash_4"
    # "teacher" (16 steps) or "base4" (4 steps): render the eval prompts without training.
    reference: str = ""
    run_name: str = ""
    extra_args: str = ""


def _validate_eval_size(eval_size: int) -> None:
    if not 1 <= eval_size <= NUM_EVAL_MEDIA_PROMPTS:
        raise ValueError(f"--eval-size must be in 1..{NUM_EVAL_MEDIA_PROMPTS}, got {eval_size}")


def _validate_multinode_args(args: ScriptArgs) -> None:
    if args.num_nodes <= 1:
        return
    if not U.get_bool_env_var("MILES_SCRIPT_EXTERNAL_RAY"):
        raise ValueError(
            f"--num-nodes {args.num_nodes} requires an existing multi-node Ray cluster "
            "(see docs/user-guide/launch-script.md); start Ray on every node first, "
            "then run on the head node with MILES_SCRIPT_EXTERNAL_RAY=1"
        )
    if args.save_interval > 0 and (not args.output_dir or args.output_dir == U.ExecuteTrainConfig.output_dir):
        raise ValueError(
            f"--num-nodes {args.num_nodes} with --save-interval {args.save_interval} requires an explicit "
            "--output-dir on shared storage mounted at the same path on every node (or pass --save-interval 0)"
        )


def _validate_task_args(args: ScriptArgs) -> None:
    if args.diffusion_task not in ("t2va", "ref2va"):
        raise ValueError(f"--diffusion-task must be 't2va' or 'ref2va', got {args.diffusion_task!r}")
    if args.width <= 0 or args.height <= 0:
        raise ValueError(f"--width and --height must be positive, got {args.width}x{args.height}")
    if args.diffusion_task == "ref2va":
        if not args.prompt_data:
            raise ValueError("--diffusion-task ref2va requires --prompt-data pointing to a Ref2VA JSONL")
        if args.reference:
            raise ValueError("--reference is only supported for --diffusion-task t2va")
        if args.eval_interval > 0:
            raise ValueError("--diffusion-task ref2va has no built-in eval split; pass --eval-interval 0")


def prepare(args: ScriptArgs) -> str:
    """Prepare the training/eval prompt directory; returns empty string when --prompt-data needs no eval splits."""
    _validate_task_args(args)
    if args.prompt_data and not args.reference and args.eval_interval <= 0:
        if not Path(args.prompt_data).is_file():
            raise FileNotFoundError(f"--prompt-data file not found: {args.prompt_data}")
        return ""
    _validate_eval_size(args.eval_size)
    U.exec_command(f"{shlex.quote(sys.executable)} {shlex.quote(str(PREPARE_VIDPROM))} {shlex.quote(args.data_dir)}")
    prompt_dir = Path(args.data_dir) / "vidprom-extended/prompts"
    if args.eval_size < NUM_EVAL_MEDIA_PROMPTS:
        with open(prompt_dir / "eval_media.jsonl", encoding="utf-8") as rows:
            (prompt_dir / f"eval_media_{args.eval_size}.jsonl").write_text(
                "".join(next(rows) for _ in range(args.eval_size)), encoding="utf-8"
            )
    return str(prompt_dir)


def execute(args: ScriptArgs, prompt_dir: str) -> None:
    _validate_eval_size(args.eval_size)
    _validate_multinode_args(args)
    _validate_task_args(args)
    if args.save_total_limit < 0:
        raise ValueError(f"--save-total-limit must be >= 0, got {args.save_total_limit}")
    if args.reference and args.load:
        raise ValueError("--reference renders the base model without training; drop --load")

    tag = args.reference or f"lora{args.lora_rank}"
    run_name = args.run_name or f"magi2_{args.diffusion_task}_dmd2_{tag}_{U.create_run_id()}"
    run_dir = f"{args.output_dir}/{run_name}"

    if args.rollout_denoise_backend not in ("engine", "trainer"):
        raise ValueError(
            f"--rollout-denoise-backend must be 'engine' or 'trainer', got {args.rollout_denoise_backend!r}"
        )
    use_trainer_rollout = args.rollout_denoise_backend == "trainer"
    model_args = (
        f"--hf-checkpoint {args.hf_checkpoint} --hf-checkpoint-component transformer=base "
        "--diffusion-model-family magi2 --update-weight-target-module transformer "
    )
    if use_trainer_rollout or args.diffusion_task == "ref2va":
        model_args += f"--diffusion-task {args.diffusion_task} "
    if use_trainer_rollout:
        model_args += "--rollout-denoise-backend trainer "

    prompt_data = args.prompt_data or f"{prompt_dir}/train.jsonl"
    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        f"--prompt-data {prompt_data} --input-key {args.input_key} --rollout-shuffle "
        f"--rollout-batch-size {args.rollout_batch_size} --n-samples-per-prompt 1 "
        "--num-steps-per-rollout 1 --rollout-microgroup-size 1 "
        "--rm-type none --rollout-video-dtype uint8 "
    )

    diffusion_args = (
        # Default 720p 16:9, 5 s at 25 fps (4n+2 = 126 frames); 4-step unguided student.
        f"--diffusion-width {args.width} --diffusion-height {args.height} "
        "--diffusion-output-num-frames 126 --diffusion-fps 25 "
        "--diffusion-num-steps 4 --diffusion-guidance-scale 1.0 "
    )

    eval_file = (
        f"{prompt_dir}/eval_media.jsonl"
        if args.eval_size == NUM_EVAL_MEDIA_PROMPTS
        else f"{prompt_dir}/eval_media_{args.eval_size}.jsonl"
    )
    eval_args = ""
    if args.reference or args.eval_interval > 0:
        eval_interval = 1 if args.reference else args.eval_interval
        eval_args = (
            f"--eval-prompt-data dmd2_media {eval_file} --n-samples-per-eval-prompt 1 "
            f"--eval-interval {eval_interval} --save-eval-media-dir {run_dir}/eval_media "
        )
        if args.load:
            eval_args += "--skip-eval-before-train "

    wandb_args = U.get_default_wandb_args(
        __file__,
        run_id=run_name,
        project=WANDB_PROJECT,
        wandb_run_id=run_name,
        wandb_log_num_images=args.eval_size,
    )
    # Ray inherits WANDB_API_KEY; keep it off argv so it stays out of logs and run configs.
    wandb_args = wandb_args.replace(f"--wandb-key '{os.environ.get('WANDB_API_KEY')}' ", "")

    # Across multiple nodes, shard each intra-node EP rank's experts via FSDP rather than replicating them.
    expert_fsdp_args = f"--expert-fsdp-size {args.num_nodes} " if args.num_nodes > 1 else ""
    offload_flag = "" if use_trainer_rollout else "--offload-rollout-drop-weights "
    layout_args = (
        f"--actor-num-nodes {args.num_nodes} "
        f"--num-gpus-per-node {args.num_gpus} --actor-num-gpus-per-node {args.num_gpus} "
        f"--colocate {offload_flag}"
        f"--sequence-parallel-size {args.num_gpus} --expert-parallel-size {args.num_gpus} {expert_fsdp_args}"
        f"--rollout-num-gpus-per-engine {args.num_gpus} --sglang-tp-size 1 --sglang-sp-degree {args.num_gpus} "
        "--use-miles-router --sglang-server-concurrency 1 "
        "--rollout-health-check-interval 60 --miles-router-health-check-failure-threshold 30 "
    )

    if args.reference:
        reference_steps = {"teacher": 16, "base4": 4}
        if args.reference not in reference_steps:
            raise ValueError(f"--reference must be teacher or base4, got {args.reference!r}")
        eval_steps = reference_steps[args.reference]
        mode_args = (
            f"{model_args}"
            "--debug-rollout-only --diffusion-sde-type visual=sde,audio=ode --fsdp-supervised-streams visual "
            f"--num-rollout 0 --diffusion-eval-num-steps {eval_steps} "
        )
    else:
        ckpt_args = model_args
        if args.save_interval > 0:
            save_limit_arg = f"--save-total-limit {args.save_total_limit} " if args.save_total_limit > 0 else ""
            ckpt_args += f"--save {run_dir}/ckpt --save-interval {args.save_interval} {save_limit_arg}"
        if args.load:
            actor_marker = Path(args.load) / "latest_checkpointed_iteration.txt"
            critic_marker = Path(args.load.rstrip("/") + "_critic") / "latest_checkpointed_iteration.txt"
            if not (actor_marker.is_file() and critic_marker.is_file()):
                raise FileNotFoundError(
                    f"--load {args.load} requires both actor ({actor_marker}) and critic ({critic_marker}) checkpoints"
                )
            ckpt_args += f"--load {args.load} "
        elif args.save_interval > 0 and (Path(run_dir) / "ckpt/latest_checkpointed_iteration.txt").is_file():
            raise FileExistsError(f"{run_dir} holds a run: continue it with --load, or name this one apart")

        dmd2_args = (
            f"--num-rollout {args.num_rollout} "
            "--loss-type dmd2 "
            f"--teacher-load {args.hf_checkpoint} --teacher-from-lora-base "
            "--dmd2-teacher-guidance-scale 1.0 "
            f"--dmd2-critic-steps-per-rollout {args.critic_steps_per_rollout} "
            "--dmd2-score-sigma-range 0.001 0.999 "
            "--dmd2-critic-loss-space x0 "
            "--dmd2-pdmd "
            "--fsdp-flow-shift visual=5.0,audio=2.142857 "
            "--fsdp-supervised-streams visual,audio "
            "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.stop_at_random_step "
            "--diffusion-sde-type ode "
        )
        lora_args = (
            f"--use-lora --lora-rank {args.lora_rank} --lora-alpha {2 * args.lora_rank} "
            # The student runs on the merged weights the rollout gets, so both compute alike.
            "--lora-forward merged "
            "--fsdp-frozen-params-in-forward-dtype "
        )
        if args.non_expert_lora_only:
            lora_args += f"--lora-target-modules {' '.join(NON_EXPERT_LORA_TARGETS)} "
        optimizer_args = (
            f"--lr {args.lr} --critic-lr {args.critic_lr} --weight-decay 0.01 --clip-grad 1.0 "
            "--seed 42 --rollout-seed 42 "
        )
        train_backend_args = (
            "--train-backend fsdp --fsdp-master-dtype fp32 --fsdp-reduce-dtype fp32 --diffusion-forward-dtype bf16 "
            f"--fsdp-attention-backend {args.attention_backend} --gradient-checkpointing --micro-batch-size 1 "
        )
        mode_args = f"{ckpt_args} {dmd2_args} {lora_args} {optimizer_args} {train_backend_args}"

    # torch 2.11 cannot share expandable segments across trainer and engine on some Blackwell systems (_flash_4);
    # Hopper (_flash_3) keeps expandable segments enabled to reduce 720p MoE allocator fragmentation.
    expandable_segments = args.attention_backend != "_flash_4"
    U.execute_train(
        train_args=(
            f"{mode_args} {rollout_args} {diffusion_args} {eval_args} {wandb_args} {layout_args} {args.extra_args}"
        ),
        num_gpus_per_node=args.num_gpus,
        config=args,
        extra_env_vars={"PYTORCH_CUDA_ALLOC_CONF": f"expandable_segments:{expandable_segments}"},
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    execute(args, prepare(args))


if __name__ == "__main__":
    typer.run(main)
