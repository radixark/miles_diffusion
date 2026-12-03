"""MiniMax H3 Ref2VA PickScore + CLAP Flow-GRPO: 8-GPU FSDP train + four tp=2 sglang rollout engines on one node,
rewards colocated.

Each request carries its dataset row's reference images / video, and the Ref2VA DiT (the checkpoint's
transformer_ref) trains as the module `transformer` and runs on the engines' Ref2VA partition. Data:
MultiRef-Compass, which the launcher downloads at a pinned revision into --data-dir and converts there with
convert_multiref_compass.py on every launch.

Both streams roll out as cps at noise level 0.8 and both are trained: the reward has a video term (PickScore over 8
frames) and an audio term (CLAP on the soundtrack), summed on raw scores by miles' weighted mixture. The weights
keep the ratio of 1 / the mean within-group std of the two terms at zero LoRA, so both terms move the GRPO advantage
by similar amounts (advantages are divided by the global reward std, so only the ratio matters): PickScore 0.0074,
CLAP 0.044 at short edge 384 (19 groups of 8), PickScore 0.0063, CLAP 0.037 at short edge 768 (10 groups of 8 or 4
samples), a ratio of about 5.9 at both. Both rewards read the prompt text cut at 77 tokens, about the first half of
a MultiRef-Compass prompt, and neither sees the references.

10 inference steps; a window of 2 contiguous SDE steps inside [0, 9): cps has no singularity at step 0. 5 s clips at
16:9 on a short edge of 384 (--diffusion-h3-short-edge), with reference images scaled to the canvas area
(--diffusion-h3-reference-resize-mode match): a three-image sample is estimated at about 10k rows instead of about
60k at 768 with references at a 2048 short edge, and a rollout of 8 x 8 samples on 8 H200 took 4.4 min (its rollout
1) instead of 43-49 min at 768 (rollouts 1-8 of a 768 run). MiniMax verifies only 768; sglang-diffusion warns on
384, and quality at 384 is not covered by any MiniMax measurement. Eval runs at the same canvas. H3 drops fps from
the request, so --diffusion-fps 24 only sets the playback rate of the saved media. train.jsonl is ordered by board,
hence --rollout-shuffle. LoRA 64/128, lr 3e-4, weight decay 1e-4, no KL.

Trainer attention runs on the installed FlashAttention-4 (--fsdp-attention-backend _flash_4), deterministic. Samples
are dealt to the DP ranks round-robin (--train-dp-split-mode stride): a reference-video row costs more than a
three-image row (1.5-1.9x measured at short edge 768; sglang sizes reference videos from 768 whatever the target, so
at 384 the reference video is estimated at several times the target rows), and the contiguous split would give whole
groups to single ranks, so every optimizer step would wait for the ranks holding the expensive group. When the DP
size divides n_samples_per_prompt, stride gives every rank the same groups in each step. It also changes what a step
trains on: each optimizer step holds whole groups (here 4 prompts x 8 samples) instead of half of every group (8
prompts x 4 samples).

--sglang-lora-merge-mode dynamic: merging the LoRA into bf16 engine weights rounds away about half of its update.

--use-output-store: the engines put each training request's latents, conditions and generated output in Mooncake
(over RDMA) and answer with a reference; the reward actors and the trainer read them there. --rollout-video-dtype
uint8 makes a clip a quarter of its float size (0.09 GiB at short edge 384; at 768, 64 float clips of 1.43 GiB would
not fit the default 72gb store); PickScore quantizes the same way, and CLAP reads the audio.

Batch math: rollout_batch_size prompts x n_samples_per_prompt samples per rollout, split into
num_steps_per_rollout optimizer steps; the GRPO group is n_samples_per_prompt.

Usage:
    python3 scripts/h3_multiref_compass/run_diffusion_grpo_h3_ref2va_8gpu.py
"""

import shlex
from dataclasses import dataclass
from pathlib import Path

import typer

import miles.utils.external_utils.command_utils as U

MODEL = "MiniMaxAI/MiniMax-H3"
DATASET = "zxhhhhhh/MultiRef-Compass"
DATASET_REVISION = "fd20c0ce439399d8dd0e2fbd6fff9ab0cdda9b7d"
CONVERTER = Path(__file__).with_name("convert_multiref_compass.py")
WANDB_PROJECT = "miles-diffusion-grpo"


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    num_rollout: int = 20
    rollout_batch_size: int = 8
    n_samples_per_prompt: int = 8
    num_steps_per_rollout: int = 2
    eval_interval: int = 5
    # The first eval_size rows of eval.jsonl, four per board: 16 rows at 20 steps take ~7 min on 8 GPUs.
    eval_size: int = 16
    save_interval: int = 5
    data_dir: str = "/root/datasets"
    extra_args: str = ""


def prepare(args: ScriptArgs) -> str:
    """Download MultiRef-Compass and convert it; returns the folder of the rollout rows, inside the dataset's."""
    dataset_dir = U.hf_download_dataset(DATASET, data_dir=args.data_dir, revision=DATASET_REVISION)
    rows_dir = f"{dataset_dir}/h3_ref2va"
    U.exec_command(f"python3 {shlex.quote(str(CONVERTER))} {shlex.quote(dataset_dir)} {shlex.quote(rows_dir)}")
    return rows_dir


def _eval_slice(rows_dir: str, eval_size: int) -> str:
    """The first eval_size rows of eval.jsonl, rewritten on every launch as the rows are."""
    eval_data = Path(rows_dir) / f"val_{eval_size}.jsonl"
    with open(Path(rows_dir) / "eval.jsonl") as f:
        lines = [next(f) for _ in range(eval_size)]
    eval_data.write_text("".join(lines))
    return str(eval_data)


def execute(args: ScriptArgs, rows_dir: str) -> None:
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
        "--micro-batch-size-sample 1 "
        "--micro-batch-size-tstep 1 "
        "--diffusion-train-iter-order sample_major "
        "--train-dp-split-mode stride "
    )

    stream_args = "--diffusion-sde-type visual=cps,audio=cps --fsdp-supervised-streams visual,audio "

    diffusion_args = (
        "--diffusion-num-steps 10 "
        "--diffusion-guidance-scale 1.0 "
        "--diffusion-noise-level 0.8 "
        f"{stream_args}"
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.sde_window "
        "--diffusion-num-sde-steps 2 "
        "--diffusion-sde-window-range 0,9 "
        "--diffusion-h3-aspect-ratio 16:9 "
        "--diffusion-h3-duration-seconds 5 "
        "--diffusion-h3-short-edge 384 "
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

    optimizer_args = "--lr 3e-4 --weight-decay 1e-4 --adam-eps 1e-15 "

    lora_args = "--use-lora --lora-ipc-weight-sync --lora-rank 64 --lora-alpha 128 "

    reward_args = (
        "--custom-rm-path miles.rollout.rm_hub.weighted_mixture_rm.weighted_mixture_rm "
        "--custom-rm-args pickscore=160,clap=27 "
        "--reward-key weighted "
        "--pickscore-processor-path laion/CLIP-ViT-H-14-laion2B-s32B-b79K "
        "--pickscore-model-path yuvalkirstain/PickScore_v1 "
        "--pickscore-num-frames 8 "
        "--pickscore-num-workers 1 "
        "--pickscore-num-gpus-per-worker 0 "
        "--pickscore-batch-size 4 "
        "--clap-model-path laion/larger_clap_general "
        "--clap-num-workers 1 "
        "--clap-num-gpus-per-worker 0 "
        "--clap-batch-size 8 "
        "--rollout-parser-num-workers 2 "
    )

    wandb_args = U.get_default_wandb_args(__file__, run_id=run_name, project=WANDB_PROJECT, wandb_log_num_images=4)

    # the launcher starts the Mooncake master on the --output-store-mooncake-master port
    sglang_args = (
        "--use-miles-router "
        "--sglang-model-variant ref2va "
        "--sglang-server-concurrency 2 "
        "--sglang-lora-merge-mode dynamic "
        "--sglang-tp-size 2 "
        "--sglang-sp-degree 1 "
        "--sglang-ulysses-degree 1 "
        "--sglang-ring-degree 1 "
        "--sglang-dit-precision bf16 "
        "--update-weight-buffer-size 2147483648 "
        "--use-output-store --output-store-mooncake-master 127.0.0.1:50071 "
        "--rollout-video-dtype uint8 "
    )

    train_backend_args = (
        "--train-backend fsdp "
        "--fsdp-master-dtype bf16 "
        "--fsdp-reduce-dtype bf16 "
        "--diffusion-forward-dtype bf16 "
        "--fsdp-attention-backend _flash_4 "
    )

    perf_args = "--gradient-checkpointing "

    misc_args = (
        "--actor-num-nodes 1 "
        "--actor-num-gpus-per-node 8 "
        "--rollout-num-gpus 8 "
        "--rollout-num-gpus-per-engine 2 "
        "--num-gpus-per-node 8 "
        "--colocate "
        "--pickscore-reward-colocate "
        "--clap-reward-colocate "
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
    rows_dir = prepare(args)
    execute(args, rows_dir)


if __name__ == "__main__":
    typer.run(main)
