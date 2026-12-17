"""MiniMax H3 t2va 4-step DMD2 distillation, 2 nodes x 8 GPU, data-free (prompts only).

Multi-node: this script submits into an EXISTING ray cluster of 2 x 8 colocated train/rollout GPUs --
see docs/user-guide/launch-script.md (Multi-node training) for the bring-up, then run it on the head
node with MILES_SCRIPT_EXTERNAL_RAY=1.

Recipe: FastVideo's FastH3 Preview v1 Dense / Data-Free (checkpoint_metadata.json of
FastVideo/FastVideo-FastH3-4-step-Preview-v1-Dense-DataFree, released at step 1000), mapped onto
--loss-type dmd2:
  * full-parameter student and critic, both from MiniMax-H3, frozen MiniMax-H3 teacher; fp32 master,
    bf16 forward; AdamW (0.9, 0.999), weight decay 0.01, constant lr 2e-6 for both, grad clip 1.0;
  * 4 student steps on the uniform shift-12 grid (FastH3's rungs 999/749/500/250 within 1.4e-4 in
    sigma), backward simulation by stopping each rollout at a random step, plain Euler (ode) rollout;
  * teacher unguided (H3 has no CFG; FastH3 real_score_guidance_scale 1.0), critic loss in x0 space;
  * scoring and critic sigma: unshifted range 0.001-0.999 read through shift 5. FastH3 sets
    score_timestep_shift 2.4 on its own clock, documented as FastGen's shift 5 (12 / 5 = 2.4);
  * one rollout = 5 critic steps of 64 samples + 1 student step on the last 64 (FastH3's
    generator_update_interval 5 at global batch 64), so 1000 FastH3 steps = 200 rollouts.
Deviations: 768p 16:9, 5 s only unless --resolution-buckets / --num-frames-buckets draw each sample's canvas
and length, crossed or, with --pair-buckets, paired (FastH3 mixes shapes). Both streams are distilled: the critic and the
teacher score the audio on its own grid, shift 1.25, which pairs the two clocks as the rollout does
(12 : 3 = 5 : 1.25), and the two streams' losses add with equal weight. The audio side has no
reference recipe to follow and is not validated -- listen to the media.

Prompts: the 248,219 unique VidProM prompts (248,221 lines) of vidprom_filtered_extended.txt (the list Self-Forcing, NVlabs/rcm
and FastVideo's Wan data-free DMD train on), downloaded at a pinned revision and split here
deterministically: train 247,219 / test 1,000 / eval_media 26 (16 test prompts + 10 FastGen-DMD
demo prompts that also describe sound). The output hashes are pinned, so every node builds the same files.

What to watch: eval media at rollout 0 is the base model at 4 steps; every --eval-interval rollouts
the student renders the same prompts and seeds. Videos (with audio once the engine returns it) go to
W&B eval_media/ and to <output_dir>/<run>/eval_media/eval_<rollout>/. References on the same prompts
and seeds, for side-by-side comparison:
    MILES_SCRIPT_EXTERNAL_RAY=1 python3 scripts/run_diffusion_dmd2_h3_t2va_16gpu_multinode.py --reference teacher
    MILES_SCRIPT_EXTERNAL_RAY=1 python3 scripts/run_diffusion_dmd2_h3_t2va_16gpu_multinode.py --reference fasth3
teacher = MiniMax-H3 at its default 50 steps; fasth3 = the FastH3 Dense / Data-Free student at 4 steps.

Usage (after the multi-node bring-up, on the head node):
    MILES_SCRIPT_EXTERNAL_RAY=1 python3 scripts/run_diffusion_dmd2_h3_t2va_16gpu_multinode.py

Single node, for smoke runs and the e2e CI: the script starts its own ray cluster. Two GPUs hold the
rollout engine (tp2) and FSDP DP=2 over the student, the critic and the teacher in one of two ways:
  --lora               the student and the critic train LoRA adapters (rank 64, lr 1e-4) over frozen
                       bf16 bases, with no CPU offload; what the e2e CI runs, not a tuned recipe;
  --fsdp-cpu-offload   the full-parameter recipe with its parameters, gradients and optimizer states
                       in host memory (about 1.6 TB with the engine). The master stays fp32: H3 keeps
                       proj_in / time_embedder / proj_out in fp32, and FSDP2 wants one original dtype
                       across a group's trainable parameters.
    python3 scripts/run_diffusion_dmd2_h3_t2va_16gpu_multinode.py --num-nodes 1 --num-gpus-per-node 2 \
        --rollout-batch-size 4 --critic-steps-per-rollout 2 --num-rollout 2 --eval-interval 0 \
        --save-interval 0 --lora
"""

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import typer

import miles.utils.external_utils.command_utils as U

MODEL = "MiniMaxAI/MiniMax-H3"
FASTH3_MODEL = "FastVideo/FastVideo-FastH3-4-step-Preview-v1-Dense-DataFree"
WANDB_PROJECT = "miles-diffusion-dmd2"

PROMPT_REPO = "gdhe17/Self-Forcing"
PROMPT_FILE = "vidprom_filtered_extended.txt"
PROMPT_REVISION = "2f8b779212da279d212c22a509b66ad6552f350e"
PROMPT_SHA256 = "7896742f468bc8aef9e4547424d1ce0a951acdb2a82233790155401a99bf5aa5"
PROMPT_SPLIT_SEED = 1234
NUM_TEST_PROMPTS = 1000
NUM_EVAL_TEST_PROMPTS = 16
# FastGen-DMD scripts/inference/prompts/flux3_t2va_demo.txt: short prompts that also describe sound.
DEMO_PROMPTS = [
    "a small red boat bobbing on gentle ocean waves at sunset, seagulls calling in the distance",
    "a golden retriever running through autumn leaves in a park, leaves crunching underfoot",
    "close-up of rain falling on a city street at night, neon reflections, soft rain sounds",
    "a steam locomotive pulling into a rural station, whistle blowing, steam hissing",
    "a campfire crackling on a beach under a starry sky, waves breaking softly",
    "a busy street market in Marrakech, vendors calling out, colorful fabrics swaying",
    "time-lapse of clouds rolling over snowy mountain peaks, wind howling",
    "a jazz drummer playing a fast solo in a smoky club, cymbals shimmering",
    "children playing soccer on a sunny field, laughter and a whistle",
    "a waterfall cascading into a jungle pool, birds singing, water roaring",
]
SPLIT_SHA256 = {
    "train.jsonl": "ec9ecd057ec5d3aa4b383224bc9071edfb73cf4a77b6594a5c9708068c39bc71",
    "test.jsonl": "be22ea8ecdbe6d909099cd943fcd20cb4e5b0870160212b3483ad085e9f0684c",
    "eval_media.jsonl": "9a9faf270a94fe98adbe28dfcb059a6acbc6d5f3d5f8da7a3e9a51c57e18fe60",
}


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    num_rollout: int = 200
    # critic_steps_per_rollout critic steps x 64 samples; the student steps on the last 64.
    rollout_batch_size: int = 320
    critic_steps_per_rollout: int = 5
    # 0 disables eval / checkpoints.
    eval_interval: int = 5
    save_interval: int = 50
    # Colocated train + rollout GPUs; one node starts its own ray cluster.
    num_nodes: int = 2
    num_gpus_per_node: int = 8
    # Below 16 GPUs the two 31B optimizers do not fit: keep params, grads and optimizer states in
    # host memory (the optimizer steps on the CPU).
    fsdp_cpu_offload: bool = False
    # Or train LoRA adapters of the student and the critic over frozen bf16 bases.
    lora: bool = False
    # 5 s at H3's 24 fps
    num_frames: int = 120
    # H3 canvases to draw one per sample, height first, e.g. "768x1344,1344x768,768x768" for 16:9, 9:16 and 1:1 at
    # the verified short edge 768; empty renders every sample at 16:9. Eval stays at the recipe's 16:9 canvas.
    resolution_buckets: str = ""
    # Frame counts at 24 fps to draw one per sample, e.g. "96,120,192" for 4, 5 and 8 s; empty renders every sample
    # at --num-frames, as eval does. With --resolution-buckets too, every canvas meets every length
    # (weighted_product). A sample's tokens grow with its length.
    num_frames_buckets: str = ""
    # Pair the i-th canvas of --resolution-buckets with the i-th length of --num-frames-buckets instead
    # (weighted_paired), e.g. to keep a long video on a small canvas.
    pair_buckets: bool = False
    # Take every bucket once per cycle of prompt groups, in a shuffled order, instead of drawing them at random
    # (balanced_*).
    balanced_buckets: bool = False
    data_dir: str = "/root/datasets"
    # "teacher" or "fasth3": render the eval prompts with that model instead of training.
    reference: str = ""
    extra_args: str = ""


def _shape_args(args: ScriptArgs) -> str:
    """The shape strategy that picks from the buckets given: a canvas, a length, or both."""
    if args.pair_buckets and not (args.resolution_buckets and args.num_frames_buckets):
        raise ValueError("--pair-buckets pairs --resolution-buckets with --num-frames-buckets; give both")
    if args.balanced_buckets and not (args.resolution_buckets or args.num_frames_buckets):
        raise ValueError(
            "--balanced-buckets takes every bucket of --resolution-buckets / --num-frames-buckets once per cycle; "
            "give at least one"
        )
    if args.resolution_buckets and args.num_frames_buckets:
        picks = "paired" if args.pair_buckets else "product"
    elif args.resolution_buckets:
        picks = "resolution"
    elif args.num_frames_buckets:
        picks = "num_frames"
    else:
        return ""
    strategy = f"{'balanced' if args.balanced_buckets else 'weighted'}_{picks}"
    bucket_args = "".join(
        f"--diffusion-{flag}-buckets {value} "
        for flag, value in (("resolution", args.resolution_buckets), ("num-frames", args.num_frames_buckets))
        if value
    )
    return f"--diffusion-shape-strategy-path miles.rollout.shape_strategy_hub.{strategy} {bucket_args}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, prompts: list[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for prompt in prompts:
            f.write(json.dumps({"input": prompt}, ensure_ascii=False) + "\n")


def prepare(args: ScriptArgs) -> str:
    """Download the pinned prompt list and split it; returns the directory of the jsonl files."""
    from huggingface_hub import hf_hub_download

    root = Path(args.data_dir) / "vidprom-extended"
    prompt_dir = root / "prompts"
    if all((prompt_dir / name).exists() and _sha256(prompt_dir / name) == h for name, h in SPLIT_SHA256.items()):
        return str(prompt_dir)

    raw = Path(hf_hub_download(PROMPT_REPO, PROMPT_FILE, revision=PROMPT_REVISION, local_dir=root / "raw"))
    if _sha256(raw) != PROMPT_SHA256:
        raise RuntimeError(f"{raw} does not match the pinned sha256 {PROMPT_SHA256}")
    prompts = list(dict.fromkeys(line.strip() for line in raw.read_text(encoding="utf-8").splitlines()))
    prompts = [prompt for prompt in prompts if prompt]
    order = list(range(len(prompts)))
    random.Random(PROMPT_SPLIT_SEED).shuffle(order)
    shuffled = [prompts[i] for i in order]
    test = shuffled[:NUM_TEST_PROMPTS]
    splits = {
        "train.jsonl": shuffled[NUM_TEST_PROMPTS:],
        "test.jsonl": test,
        "eval_media.jsonl": test[:NUM_EVAL_TEST_PROMPTS] + DEMO_PROMPTS,
    }
    prompt_dir.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        _write_jsonl(prompt_dir / name, split)
        if _sha256(prompt_dir / name) != SPLIT_SHA256[name]:
            raise RuntimeError(f"{prompt_dir / name} does not match the pinned split sha256")
    return str(prompt_dir)


def execute(args: ScriptArgs, prompt_dir: str) -> None:
    run_name = f"diffusion_dmd2_h3_t2va_{args.reference or 'student'}_{U.create_run_id()}"
    run_dir = f"{args.output_dir}/{run_name}"

    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        f"--prompt-data {prompt_dir}/train.jsonl "
        "--input-key input "
        f"--rollout-batch-size {args.rollout_batch_size} "
        "--n-samples-per-prompt 1 "
        "--num-steps-per-rollout 1 "
        "--rollout-microgroup-size 1 "
        "--rm-type none "
        "--rollout-video-dtype uint8 "
    )

    diffusion_args = (
        "--diffusion-task t2va "
        "--diffusion-num-steps 4 "
        "--diffusion-guidance-scale 1.0 "
        # H3's 16:9 canvas
        "--diffusion-height 768 --diffusion-width 1344 "
        f"--diffusion-output-num-frames {args.num_frames} "
        "--diffusion-flow-shift 12.0 "
        "--diffusion-audio-flow-shift 3.0 "
        # H3 drops fps from the request; this sets the playback rate of the logged and saved media.
        "--diffusion-fps 24 "
    )

    eval_args = (
        f"--eval-prompt-data dmd2_media {prompt_dir}/eval_media.jsonl "
        "--n-samples-per-eval-prompt 1 "
        f"--save-eval-media-dir {run_dir}/eval_media "
    )
    if not args.reference and args.eval_interval <= 0:
        eval_args = ""

    # Every eval video; training rollouts carry no media, since --rm-type none skips their decode.
    wandb_args = U.get_default_wandb_args(
        __file__,
        run_id=run_name,
        project=WANDB_PROJECT,
        wandb_log_num_images=NUM_EVAL_TEST_PROMPTS + len(DEMO_PROMPTS),
    )

    sglang_args = (
        "--use-miles-router "
        "--sglang-server-concurrency 2 "
        "--sglang-tp-size 2 "
        "--sglang-sp-degree 1 "
        "--sglang-ulysses-degree 1 "
        "--sglang-ring-degree 1 "
        "--sglang-dit-precision bf16 "
        # Every request here draws its own prompt (--n-samples-per-prompt 1), so the cross-request
        # conditioning cache never hits and only accumulates: it snapshots each entry into pinned host
        # memory, which torch's host allocator keeps for good, and a new block size per unseen shape.
        "--sglang-disable-conditioning-cache "
        "--update-weight-buffer-size 4294967296 "
    )

    num_gpus = args.num_nodes * args.num_gpus_per_node
    topology_args = (
        f"--actor-num-nodes {args.num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        f"--rollout-num-gpus {num_gpus} "
        "--rollout-num-gpus-per-engine 2 "
        f"--rollout-parser-num-workers {num_gpus} "
        "--colocate "
        # H3 denoising blocks the engine's event loop for tens of seconds per sample.
        "--rollout-health-check-interval 60 "
        "--miles-router-health-check-failure-threshold 30 "
    )

    if args.reference:
        if args.resolution_buckets or args.num_frames_buckets or args.pair_buckets or args.balanced_buckets:
            raise ValueError(
                "--reference renders the eval prompts, which stay at the recipe's 16:9 canvas and --num-frames; drop "
                "--resolution-buckets / --num-frames-buckets / --pair-buckets / --balanced-buckets"
            )
        if args.reference == "teacher":
            checkpoint, eval_steps = MODEL, 50
        elif args.reference == "fasth3":
            checkpoint, eval_steps = FASTH3_MODEL, 4
        else:
            raise ValueError(f"--reference must be teacher or fasth3, got {args.reference!r}")
        # A render trains nothing; its default loss still wants the unsupervised audio rolled out as ode.
        render_sde_args = "--diffusion-sde-type visual=sde,audio=ode "
        mode_args = (
            f"--hf-checkpoint {checkpoint} "
            # Every engine fetches the checkpoint by its Hub id; the FastH3 name matches no H3 pattern.
            "--diffusion-model-family h3 "
            "--debug-rollout-only "
            f"{render_sde_args}"
            "--fsdp-supervised-streams visual "
            "--num-rollout 0 "
            "--eval-interval 1 "
            f"--diffusion-eval-num-steps {eval_steps} "
        )
    else:
        save_args = f"--save {run_dir}/ckpt --save-interval {args.save_interval} " if args.save_interval > 0 else ""
        offload_args = "--fsdp-cpu-offload --teacher-cpu-offload " if args.fsdp_cpu_offload else ""
        if args.lora:
            # The adapters leave H3's fp32-pinned modules frozen, so the master can be bf16.
            params_args = (
                "--use-lora --lora-ipc-weight-sync --lora-rank 64 --lora-alpha 128 "
                "--sglang-lora-merge-mode merge "
                "--lr 1e-4 --critic-lr 1e-4 "
                "--fsdp-master-dtype bf16 --fsdp-reduce-dtype bf16 "
            )
        else:
            params_args = "--lr 2e-6 --critic-lr 2e-6 --fsdp-master-dtype fp32 --fsdp-reduce-dtype fp32 "
        shape_args = _shape_args(args)
        mode_args = (
            f"--hf-checkpoint {MODEL} "
            f"{save_args}"
            f"{shape_args}"
            f"--num-rollout {args.num_rollout} "
            f"{f'--eval-interval {args.eval_interval} ' if args.eval_interval > 0 else ''}"
            "--loss-type dmd2 "
            f"--teacher-load {MODEL} "
            "--dmd2-teacher-guidance-scale 1.0 "
            f"--dmd2-critic-steps-per-rollout {args.critic_steps_per_rollout} "
            "--dmd2-score-sigma-range 0.001 0.999 "
            "--dmd2-critic-loss-space x0 "
            "--fsdp-flow-shift visual=5.0,audio=1.25 "
            "--fsdp-supervised-streams visual,audio "
            "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.stop_at_random_step "
            "--diffusion-sde-type ode "
            f"{params_args}"
            "--weight-decay 0.01 "
            "--train-backend fsdp "
            "--diffusion-forward-dtype bf16 "
            "--gradient-checkpointing "
            f"{offload_args}"
        )

    U.execute_train(
        train_args=(
            f"{mode_args} {rollout_args} {diffusion_args} {eval_args} {wandb_args} {sglang_args} "
            f"{topology_args} {args.extra_args}"
        ),
        num_gpus_per_node=args.num_gpus_per_node,
        config=args,
        extra_env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    prompt_dir = prepare(args)
    execute(args, prompt_dir)


if __name__ == "__main__":
    typer.run(main)
