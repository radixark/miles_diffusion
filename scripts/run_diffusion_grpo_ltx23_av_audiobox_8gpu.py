"""LTX-2.3 (ltx_av) audio-video Flow-GRPO on the AudioBox-Aesthetics test reward, 8 GPUs.

The joint audio-video family (`--diffusion-model-family ltx_av --fsdp-supervised-streams visual,audio`)
rolls out and trains both streams, and returns the decoded soundtrack, which `--rm-type audiobox` scores
with `--audiobox-score-type pq` (Production Quality); the eval rollout, run every `--eval-interval` steps
on the held-out prompts, reports that same score under `eval/audiobox_val`.

Train, rollout engines and the AudioBox actor are colocated on the 8 GPUs.

Usage:
    python3 scripts/run_diffusion_grpo_ltx23_av_audiobox_8gpu.py
    python3 scripts/run_diffusion_grpo_ltx23_av_audiobox_8gpu.py --num-rollout 1000 --eval-interval 10
"""

from dataclasses import dataclass
from pathlib import Path

import typer

import miles.utils.external_utils.command_utils as U

MODEL = "Lightricks/LTX-2.3"
DATASET = "rockdu/miles-diffusion-datasets"
DATASET_SUBSET = "flowgrpo_pickscore"
WANDB_PROJECT = "miles-diffusion-grpo"


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    num_rollout: int = 1000
    eval_interval: int = 10
    eval_size: int = 16
    save_interval: int = 100
    audiobox_score_type: str = "pq"
    data_dir: str = "/root/datasets"
    extra_args: str = ""


def prepare(args: ScriptArgs) -> str:
    local_dir = U.hf_download_dataset(DATASET, include=f"{DATASET_SUBSET}/**", data_dir=args.data_dir)
    return f"{local_dir}/{DATASET_SUBSET}"


def _eval_slice(prompt_dir: str, eval_size: int) -> str:
    """A held-out slice of the test prompts, created once next to the dataset."""
    eval_data = Path(prompt_dir) / f"val_{eval_size}.jsonl"
    if not eval_data.exists():
        with open(Path(prompt_dir) / "test.jsonl") as f:
            lines = [next(f) for _ in range(eval_size)]
        eval_data.write_text("".join(lines))
    return str(eval_data)


def execute(args: ScriptArgs, prompt_dir: str) -> None:
    run_name = f"diffusion_grpo_ltx23_av_audiobox_8gpu_{U.create_run_id()}"

    ckpt_args = (
        f"--hf-checkpoint {MODEL} --diffusion-task t2v "
        f"--save {args.output_dir}/{run_name}/ckpt --save-interval {args.save_interval} "
    )

    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        "--custom-generate-function-path miles.rollout.ltx23_eval_guidance.generate_microgroup_with_eval_guidance "
        f"--prompt-data {prompt_dir}/train.jsonl "
        "--input-key input "
        "--rollout-batch-size 8 "
        "--n-samples-per-prompt 8 "
        f"--num-rollout {args.num_rollout} "
        "--num-steps-per-rollout 2 "
        "--rollout-microgroup-size 1 "
        "--train-dp-split-mode stride "
        "--diffusion-train-iter-order sample_major "
        "--diffusion-model-family ltx_av "
        "--fsdp-supervised-streams visual,audio "
        "--stream-mode flatten "
        "--diffusion-num-steps 24 "
        "--diffusion-output-num-frames 57 "
        "--diffusion-fps 24 "
        "--diffusion-guidance-scale 1.0 "
        "--diffusion-noise-level 0.8 "
        "--diffusion-height 512 "
        "--diffusion-width 768 "
        "--diffusion-sde-type cps "
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.epoch_global_random_choice "
        "--diffusion-num-sde-steps 3 "
        "--diffusion-sde-candidate-steps 0,1,2,3,4,5,6,7,8,9 "
    )

    eval_args = ""
    if args.eval_interval:
        eval_args = (
            f"--eval-interval {args.eval_interval} "
            f"--eval-prompt-data audiobox_val {_eval_slice(prompt_dir, args.eval_size)} "
            "--n-samples-per-eval-prompt 1 "
            "--diffusion-eval-num-steps 24 "
        )

    grpo_args = (
        "--advantage-estimator grpo --globalize-reward-std --diffusion-clip-range 1e-5 --diffusion-kl-beta 0.0 "
    )

    optimizer_args = "--lr 2e-4 --adam-beta2 0.999 --weight-decay 1e-4 "

    lora_args = "--use-lora --lora-rank 64 --lora-alpha 128 --lora-init-weights gaussian "

    reward_args = (
        f"--rm-type audiobox --audiobox-score-type {args.audiobox_score_type} "
        "--audiobox-num-workers 1 "
        "--audiobox-batch-size 8 "
        "--audiobox-reward-colocate "
    )

    wandb_args = U.get_default_wandb_args(__file__, run_id=run_name, project=WANDB_PROJECT)

    sglang_args = (
        "--use-miles-router "
        "--rollout-fetch-in-parser "
        "--sglang-server-concurrency 4 "
        "--sglang-lora-merge-mode merge "
        "--sglang-attention-backend torch_sdpa "
        "--sglang-dit-precision bf16 "
        # 2 GiB buckets OOM during weight sync when the engine and trainer overlap; 512 MiB is the default.
        "--update-weight-buffer-size 536870912 "
    )

    train_backend_args = (
        "--train-backend fsdp "
        "--fsdp-master-dtype bf16 "
        "--fsdp-reduce-dtype bf16 "
        "--diffusion-forward-dtype bf16 "
        "--fsdp-attention-backend sdpa_math "
    )

    perf_args = (
        "--gradient-checkpointing "
        "--micro-batch-size-sample 1 "
        "--micro-batch-size-tstep 1 "
        "--rollout-parser-num-workers 32 "
    )

    misc_args = (
        "--actor-num-nodes 1 "
        "--actor-num-gpus-per-node 8 "
        "--rollout-num-gpus 8 "
        "--rollout-num-gpus-per-engine 1 "
        "--num-gpus-per-node 8 "
        "--colocate "
        "--deterministic-mode "
        "--rollout-health-check-interval 120 "
        "--miles-router-health-check-failure-threshold 30 "
    )

    U.execute_train(
        train_args=(
            f"{ckpt_args} {rollout_args} {eval_args} {grpo_args} {optimizer_args} {lora_args} "
            f"{reward_args} {wandb_args} {sglang_args} {train_backend_args} {perf_args} "
            f"{misc_args} {args.extra_args}"
        ),
        num_gpus_per_node=8,
        config=args,
        extra_env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    prompt_dir = prepare(args)
    execute(args, prompt_dir)


if __name__ == "__main__":
    typer.run(main)
