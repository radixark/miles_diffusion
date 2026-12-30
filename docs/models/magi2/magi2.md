---
title: MAGI-2
description: MAGI-2 Base recipes — Ref2VA DiffusionART-Flash + DOVER++ with LoRA on one node of 8 GPUs.
---

## 1. Model introduction

MAGI-2 Base is SandAI's joint audio-video generator: one mixture-of-experts transformer of about 480B parameters
denoises a packed sequence of text, video, audio and reference rows, and emits video with its soundtrack. It samples
without classifier-free guidance. The recipe below trains its **Ref2VA** workflow (reference images or videos plus text
to video and audio) with LoRA, video stream only: the audio is rolled out but not trained.

## 2. Supported variants

| Model | Checkpoint | Notes |
|---|---|---|
| MAGI-2 Base | [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) in `base/` and [`sand-ai/MAGI-2-TurboVAED`](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) in `turbo_vae/`, with `text_encoder/` ([`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B)), `vae/` (`Wan2.2_VAE.pth` of [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)) and `ear_vae/` (`pretrained_weight/ear_vae_44k.pyt` of [`earlab/EAR_VAE`](https://huggingface.co/earlab/EAR_VAE)) in one folder, the `--hf-checkpoint` | Ref2VA and text-to-video-and-audio rollouts; LoRA training of the video stream with DiffusionART, as the recipe does. Flow-GRPO (`policy_loss`) and training the audio stream pass the checks but have not been run. Rollouts with a given first frame are not supported. |

MAGI-2's weights are under the [MAGI Model Community License](https://huggingface.co/sand-ai/MAGI-2/blob/main/LICENSE):
non-commercial use is free; commercial use, which includes any use by a for-profit organization, needs a written license
from Sand AI.

The rollout engine is sglang-diffusion with MAGI-2 Base served on `/rollout/generate` per stream, `drop_weights` on
`/release_memory_occupation`, and the 448x256 rollout tier. These live on sglang's `sglang-miles-magi2` branch, not on
`sglang-miles`: build the image with `--build-arg SGLANG_DIFFUSION_BRANCH=sglang-miles-magi2` (see
[Installation](../../getting-started/installation.md)), or check that branch out in a local install.

## 3. Family config

From `miles/backends/fsdp_utils/configs/magi2.py`:

| Property | Value | Why |
|---|---|---|
| Model code | Native package `miles/backends/fsdp_utils/models/native/magi2/` on `MilesModelBackend` | The DiT's own code: attention with a learned sink per head (`models/sink_attention.py`) and multi-head experts stacked per layer (`expert_parallel.StackedExperts`). Every rank reads its own shards of `base/` |
| Streams | `visual` and `audio` in one forward; `--fsdp-supervised-streams visual` or `visual,audio` (only `visual` has been run) | The engine rolls out both; the trainer replays both and trains the ones named |
| Loss types | `policy_loss`, `art`, `sft_loss`, `custom_loss` (asserted) | SFT noises both streams and needs `--fsdp-flow-shift visual=...,audio=...` (asserted) |
| CFG training | Off (asserted) | MAGI-2 Base samples unguided |
| Dtypes | `--diffusion-forward-dtype bf16`, `--fsdp-master-dtype fp32` (asserted) | The checkpoint's float32 tensors (norms, router, sinks, hyper-connections) stay float32, and so do the adapters under `--lora-forward merged` |
| Attention | `--fsdp-attention-backend _flash_3` (Hopper) or `_flash_4` (Blackwell) (asserted) | A sink needs the log-sum-exp these return; flash-attn 3 drops the sink's gradient, which the package adds back |
| Sequence parallelism | `--sequence-parallel-size` with Ulysses over the 8 key-value heads; a ring stage beyond it needs `--ring-algorithm gather` (asserted) | The packed sequence is split where it enters the model and the velocity gathered where it leaves |
| Expert parallelism | `--expert-parallel-size`, independent of the engine's expert split | The weight sync sends every expert, and each engine rank keeps the rows of its own heads. A row's experts add up in the order of their ids and the ranks' sums in rank order, so their sum does not depend on the order CUDA adds them in. While `--expert-parallel-size` divides the 16 heads, so that every training rank holds whole heads, the trainer's velocity is the engine's bit for bit at any split |
| LoRA | Native (`lora_implementation = "native"`), one adapter per expert and per modality weight; targets `linear_qkv`, `linear_proj`, `gate_up_proj`, `down_proj`, `split_linear`, `merge_linear`, `shared_gate_up_proj`, `shared_down_proj`, `modality_gate_up_proj`, `modality_down_proj` and the experts' `W_gate_up` and `W_down` | The per-modality projections and the experts are `GroupedLinear`s. Under `--lora-forward merged`, which the recipe passes, the forward runs on each weight with its adapter merged in, the weight the sync sends, so the engine serves the trainer's exact weights and runs no LoRA. The rest is [native LoRA](../../advanced/lora.md#native-lora)'s: a colocated full sync (no `--lora-ipc-weight-sync`), `--lora-init-weights gaussian` or `kaiming-uniform`, a `--lora-rank` that is a multiple of 8. `--ref-mode lora_base` works. Adapters cannot be exported on their own yet |
| Weight sync | Full merged weights, colocated | The `magi2` ParamTransform (`weight_bridge.py`) writes sglang-diffusion's names, layout and dtypes: the router and experts of every head, gate and up rows interleaved, the frozen `expert_bias` not sent |
| Rollout data | `denoising_env.pos_cond_kwargs.magi2_packed_sequence` | The engine's packed sequence but for its target rows (text features, coordinates, modality, time ids, static rows), which the trainer replays next to the streams' latents |
| References | A dataset row's `conditions` with `role: reference` become the request's `reference_groups`, in the order the prompt cites them (`ref_1`, `ref_2`, ...) | A reference video brings its sound. Any other role is refused |
| Rollout canvas | The engine's 720p and 540p sizes, and 448x256 / 256x448 for rollouts; 25 fps | A reference image costs about 4,100 rows at any output size, next to 14,784 for a 448x256 clip of 130 frames |
| Sample micro-batch | 1 (asserted) | One packed sequence per forward |

On 8 GPUs two flags make the model fit: `--offload-rollout-drop-weights`, with which the sleeping engine frees its DiT
instead of copying it to host memory (about 1.1 TiB less host memory), and `--fsdp-frozen-params-in-forward-dtype`,
which keeps the frozen base in bf16 on the trainer.

## 4. Launch

### 4.1 Ref2VA DiffusionART-Flash + DOVER++ on MultiRef-Compass (8 GPUs, LoRA)

Recipe: `scripts/run_diffusion_art_magi2_ref2va_8gpu.py` — the
[MultiRef-Compass](https://huggingface.co/datasets/zxhhhhhh/MultiRef-Compass) benchmark (254 train / 64 eval rows after
conversion, CC BY 4.0), rewarded by DOVER++'s overall score; LoRA rank 32, alpha 64; 8 prompts x 8 clips per rollout;
448x256, 130 frames at 25 fps, 10 sampling steps. Both streams are sampled with the deterministic ODE sampler; the video
is trained, the audio is not. The script downloads the dataset and `DOVER_plus_plus.pth` at pinned revisions into
`--data-dir`, converts the dataset, and keeps every evaluation clip under `<output-dir>/<run>/eval_media`. DOVER's code
is under the S-Lab License 1.0 (non-commercial).

**Status:** [○ NV — Not verified](../../user-guide/recipe-verification.md#nv)

```bash
python3 scripts/run_diffusion_art_magi2_ref2va_8gpu.py \
  --hf-checkpoint /data/MAGI-2/ckpt --data-dir /data/datasets --output-dir /data/runs --run-name magi2_ref2va

# continue a run: the same --run-name, and its checkpoints
python3 scripts/run_diffusion_art_magi2_ref2va_8gpu.py \
  --hf-checkpoint /data/MAGI-2/ckpt --data-dir /data/datasets --output-dir /data/runs --run-name magi2_ref2va \
  --load /data/runs/magi2_ref2va/ckpt
```

`WANDB_API_KEY` in the environment turns wandb on; the script keeps it off the command line. The run name is also the
wandb run id, so a continued run writes the same curves.

## 5. Recipe notes

- DiffusionART-Flash: each clip trains two of its first four sampling steps; a rollout's 64 clips make two updates of
  32.
- An MSE to the base model's velocity, weight 1e-3, holds the policy near the base model
  (`--diffusion-art-reference-mse-beta 1e-3 --ref-mode lora_base`).
- Learning rate 3e-4, 80 rollouts.
- 130 frames, not 126: DOVER++'s aesthetic half reads every `(frames // 32)`th frame, 32 of them, so 126 frames would
  stop at frame 93.
- The evaluation renders the first 32 eval rows with fixed seeds every 10 rollouts and before the first.
- A checkpoint holds the adapters of every expert with their Adam state, about 34B parameters at rank 32: about 400 GB
  by that count. The script saves every 2 rollouts and keeps the newest 2 (`--save-total-limit 2`).
- Memory in the run of [§6.1](#61-ref2va-diffusionart-flash--dover-8x-b300): at most 233 GB per GPU while training
  (`train/device_memory_used_gb`) and 236 GiB per GPU overall; the host, with about 2.9 TiB, was up to 98% used
  (the whole machine, not the run alone).

## 6. Reference results

### 6.1 Ref2VA DiffusionART-Flash + DOVER++ (8x B300)

One run of the [§4.1](#41-ref2va-diffusionart-flash--dover-on-multiref-compass-8-gpus-lora) command on 8 B300 GPUs,
stopped after 24 of its 80 rollouts. A rollout took 80 minutes (median), one with an evaluation 17 minutes more. This
run drew its two Flash steps once per rollout, the same for every clip; the script now draws them for each clip
(`random_step_subset_and_return_last`), which has not been run at this scale.

- Eval DOVER++ (`eval/ref2va_val`, 32 rows): **0.590** before training, **0.833** after 10 rollouts, **0.895** after 20.
- Train `rollout/reward/raw_mean` (64 clips per rollout): **0.648** over the first 5 rollouts, **0.897** over the last 5.

<p>
  <img src="../../assets/images/magi2/dover_eval.png" alt="MAGI-2 Ref2VA eval DOVER++" width="49%" />
  <img src="../../assets/images/magi2/dover_rollout.png" alt="MAGI-2 Ref2VA train rollout DOVER++" width="49%" />
</p>

DOVER++ reads neither the prompt nor the references and is fragile, so the policy reward-hacks it easily: by rollout 20
the four evaluation clips logged to wandb look alike whatever the prompt asks for.

## 7. Pairs well with

- [Rewards](../../user-guide/rewards.md) — the colocated DOVER++ pool.
- [LoRA Training and Weight Sync](../../advanced/lora.md) — native LoRA, which MAGI-2 trains with, and its merged
  weight sync.
