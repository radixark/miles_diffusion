"""SD3.5-medium GRPO on GenEval plus PickScore through the sglang-diffusion /rollout/generate path.

GenEval checks the objects, counts, colours and positions of a prompt and nothing else: trained alone it is satisfied
by plain objects on a flat background, so ``weighted_mixture_rm`` adds PickScore. Between images of one prompt
PickScore varies 20 to 30 times less than GenEval, hence its weight. Prompts are Flow-GRPO's 50,000 GenEval training
rows, shuffled per epoch; every other flag matches the OCR + PickScore recipe.

2-GPU colocate: FSDP DP=2 plus 2 rollout engines time-multiplexed on the same GPUs, with the GenEval worker on one
and the PickScore worker on the other.

SD3.5 is gated, so HF_TOKEN must be set even when the weights are cached — sglang still
fetches model_index.json from the hub at startup.

Usage:
    python3 scripts/run_diffusion_grpo_sd3_geneval_pickscore_sglang.py
    MILES_SCRIPT_DEBUG_ALIGNMENT=1 python3 scripts/run_diffusion_grpo_sd3_geneval_pickscore_sglang.py
"""

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import typer

import miles.utils.external_utils.command_utils as U

MODEL = "stabilityai/stable-diffusion-3.5-medium"
PROMPTS_URL = (
    "https://raw.githubusercontent.com/yifan123/flow_grpo/879042cf5707f8b90daa98d147d7deac2317c5da/"
    "dataset/geneval/train_metadata.jsonl"
)
WANDB_PROJECT = "miles-diffusion-grpo"

# master_sglang carries native SD3 /rollout/generate support; prepending it to PYTHONPATH
# shadows the editable install at /sgl-workspace/sglang.
MASTER_SGLANG_PYTHON = "/sgl-workspace/master_sglang/sglang/python"


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    num_rollout: int = 600
    data_dir: str = "/root/datasets"
    debug_alignment: bool = False
    extra_args: str = ""


def prepare(args: ScriptArgs) -> Path:
    """Flow-GRPO's rows ``{"tag", "include", "prompt"}`` as miles prompt rows, the first two under ``metadata``."""
    prompt_data = Path(args.data_dir) / "flowgrpo_geneval" / "train.jsonl"
    if prompt_data.exists():
        return prompt_data
    prompt_data.parent.mkdir(parents=True, exist_ok=True)
    partial = prompt_data.with_suffix(".partial")
    with urllib.request.urlopen(PROMPTS_URL) as response, partial.open("w") as output:
        for line in response:
            row = json.loads(line)
            spec = {"tag": row["tag"], "include": row["include"]}
            output.write(json.dumps({"input": row["prompt"], "metadata": spec}) + "\n")
    partial.rename(prompt_data)
    return prompt_data


def execute(args: ScriptArgs, prompt_data: Path) -> None:
    run_name = f"diffusion_grpo_sd3_geneval_pickscore_sglang_{U.create_run_id()}"

    ckpt_args = f"--hf-checkpoint {MODEL} --diffusion-task t2i --save {args.output_dir}/{run_name}/ckpt "

    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        f"--prompt-data {prompt_data} "
        "--input-key input "
        "--rollout-batch-size 8 "
        "--n-samples-per-prompt 16 "
        f"--num-rollout {args.num_rollout} "
        "--global-batch-size 64 "
        "--rollout-microgroup-size 8 "
        "--rollout-shuffle "
        "--train-dp-split-mode stride "
        "--diffusion-num-steps 10 "
        "--diffusion-guidance-scale 4.5 "
        "--diffusion-negative-prompt ' ' "
        "--diffusion-noise-level 0.7 "
        "--diffusion-height 512 "
        "--diffusion-width 512 "
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.sde_window "
        "--diffusion-num-sde-steps 10 "
        "--diffusion-sde-window-range 0,10 "
        "--rollout-return-full-trajectory "
    )

    eval_args = "--diffusion-eval-num-steps 40 "

    grpo_args = (
        "--advantage-estimator grpo --globalize-reward-std --diffusion-clip-range 1e-4 --diffusion-kl-beta 0.04 "
    )

    optimizer_args = "--lr 3e-4 --adam-beta2 0.999 --weight-decay 1e-4 "

    lora_args = "--use-lora --lora-ipc-weight-sync --lora-rank 32 --lora-alpha 64 --lora-init-weights gaussian "

    reward_args = (
        "--custom-rm-path miles.rollout.rm_hub.weighted_mixture_rm.weighted_mixture_rm "
        "--custom-rm-args geneval=1,pickscore=20 --reward-key weighted "
        "--geneval-num-workers 1 --geneval-batch-size 8 --geneval-reward-colocate "
        "--pickscore-num-workers 1 --pickscore-batch-size 8 --pickscore-reward-colocate "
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
        "--sglang-dit-precision fp16 "
        "--sglang-vae-slicing "
        "--update-weight-buffer-size 2147483648 "
    )

    train_backend_args = "--train-backend fsdp --diffusion-forward-dtype fp16 "

    perf_args = "--gradient-checkpointing --micro-batch-size-sample 16 --micro-batch-size-tstep 5 "

    misc_args = (
        "--actor-num-gpus-per-node 2 "
        "--rollout-num-gpus 2 "
        "--rollout-num-gpus-per-engine 1 "
        "--num-gpus-per-node 2 "
        "--colocate "
        "--deterministic-mode "
    ) + ("--diffusion-debug-mode --debug-skip-optimizer-step " if args.debug_alignment else "")

    U.execute_train(
        train_args=(
            f"{ckpt_args} {rollout_args} {eval_args} {grpo_args} {optimizer_args} "
            f"{lora_args} {reward_args} {wandb_args} {sglang_args} {train_backend_args} {perf_args} "
            f"{misc_args} {args.extra_args}"
        ),
        num_gpus_per_node=2,
        config=args,
        extra_env_vars={
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": MASTER_SGLANG_PYTHON,
            "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
            **({"MILES_VERIFY_WEIGHT_SYNC": "1"} if args.debug_alignment else {}),
        },
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    execute(args, prepare(args))


if __name__ == "__main__":
    typer.run(main)
