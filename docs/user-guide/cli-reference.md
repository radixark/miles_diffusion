---
title: CLI Reference
description: Every flag train_diffusion.py accepts, grouped by subsystem.
---
miles-diffusion is configured entirely through flags on `train_diffusion.py`, coming from three
places:

| Source | Where | Notes |
|---|---|---|
| Training-backend flags | `FSDPArgs` in `miles/backends/fsdp_utils/arguments.py` | Every dataclass field becomes `--field-name` automatically |
| miles flags | `miles/utils/arguments.py` | Added on top as an `extra_args_provider` |
| sglang-d passthrough | The rollout engine's own CLI | Re-registered with a `--sglang-` prefix; a short skip list covers what miles sets itself (`model_path`, ports, `base_gpu_id`, `random_seed`, …) |

`--custom-config-path <file.yaml>` loads YAML keys into the namespace at the very end of argument
validation. A key that collides with an existing argument **overrides it** (with a logged warning) —
the YAML wins over the command line, but the override skips every check and derived value computed
before it (a YAML `global_batch_size`, for example, does not re-derive `num_steps_per_rollout`).
By then `diffusion_sde_type`, `diffusion_noise_level`, `diffusion_log_prob_no_const`,
`sde_step_backend_path` and `diffusion_kl_beta` are resolved into a mapping from latent stream to value,
so the YAML gives them in that form (`diffusion_noise_level: {visual: 0.5}`).

`--config <file.yaml>` is different: it only adds YAML keys that are not arguments at all, so it
cannot change any flag.

Reading the prefixes:

| Prefix | Marks |
|---|---|
| `diffusion-` | Diffusion-specific settings — denoising, SDE, CFG, latents, frames, and the diffusion variants of loss knobs (`--diffusion-clip-range`, `--diffusion-kl-beta`). Shared knobs (EMA, LoRA, batching) do not take it |
| `fsdp-` | The training side — compare `--fsdp-flow-shift` (SFT training sigma grid) with `--diffusion-flow-shift` (the engine's generation schedule) |
| `rollout-` / `sglang-` | The engine side |

The prefix does not tell you which argument group a flag lives in — groups follow concern, not
name. `python3 train_diffusion.py --help` is always the ground truth.

---

## Essentials

### The required flags

| Flag | What |
|---|---|
| `--hf-checkpoint` | The diffusers pipeline to train, as an HF repo id or a local directory. |
| `--diffusion-task` | The task to train on that family, e.g. `t2i` for SD3, `t2v` for Wan2.2. |

One value serves three readers: training loads components from it, the sglang-d
engine serves it, and the **model family** is matched from its name. Add
`--diffusion-model-family` when the name carries no family hint — which local weights usually
do not.

### Cluster topology

| Flag | Default | What |
|---|---|---|
| `--actor-num-nodes` | `1` | Nodes for the training actor. |
| `--actor-num-gpus-per-node` | `8` | GPUs per actor node. Train world size is the product. |
| `--rollout-num-gpus` | – | GPUs for rollout-side work. Forced to the train world size under `--colocate`. |
| `--rollout-num-gpus-per-engine` | `1` | GPUs per sglang-d engine (its `num_gpus`). By default they all go to TP (`--sglang-tp-size`); SP is opt-in via `--sglang-sp-degree`, with `tp × sp` equal to this value (checked when both are set). CFG-parallel (`--sglang-enable-cfg-parallel`) is not supported for training — the trainer's CFG combine does not match it. An engine larger than `--num-gpus-per-node` spans whole nodes, one sgl-d process per node. |
| `--num-gpus-per-node` | `8` | Total GPUs the job may use per node. **Set this when using fewer than 8.** |
| `--colocate` | off | Train and rollout share GPUs and sync weights over CUDA IPC. Without it, rollout runs on its own `--rollout-num-gpus` and weights sync over NCCL (required by `train_diffusion_async.py`). |

### Batch sizing

| Flag | Default | What |
|---|---|---|
| `--rollout-batch-size` | unset | Prompts per rollout. **Required** — the parser rejects a run without it. |
| `--n-samples-per-prompt` | `1` | Samples per prompt (GRPO group size). |
| `--global-batch-size` | derived | **Samples** per optimizer step. Must divide by `dp_size`. |
| `--num-steps-per-rollout` | derived | Optimizer steps per rollout. |
| `--micro-batch-size` | `1` | **Train pairs** per DiT forward (flat cut). |
| `--micro-batch-size-sample` × `--micro-batch-size-tstep` | – | 2D tile per DiT forward. Set together; overrides `--micro-batch-size` with their product. |
| `--num-rollout` | – | Total rollout iterations. Set it or `--num-epoch`. |
| `--num-epoch` | – | Alternative to `--num-rollout`; ignored if both are set. |

For how these batch arguments relate to each other, see
[the batch-knob invariant](concepts.md#the-batch-knob-invariant).

### Diffusion sampling

| Flag | Default | What |
|---|---|---|
| `--diffusion-num-steps` | `10` | Denoising steps per rollout sample. |
| `--diffusion-num-sde-steps` | `0` | How many steps become train pairs; read by the step strategy. |
| `--diffusion-step-strategy-path` | – | Which steps, e.g. `sde_window`. Flow-GRPO training needs one. |
| `--diffusion-noise-level` | `0.7` | SDE noise injected during rollout. |
| `--diffusion-guidance-scale` | `4.0` | CFG scale. |
| `--diffusion-height` / `--diffusion-width` | `512` | Output resolution. |
| `--diffusion-shape-strategy-path` | – | Draw a resolution, and a video's length, per prompt group, e.g. `weighted_resolution`. |
| `--diffusion-output-num-frames` | `1` | Frames — `1` for images. |
| `--rollout-microgroup-size` | `1` | Samples per prompt sent in one `POST /rollout/generate`. |

### Precision

| Flag | Default | What |
|---|---|---|
| `--diffusion-forward-dtype` | `bf16` | Training-side DiT compute — FSDP `param_dtype` and the input cast. It reaches the engine only as the LoRA-merge precision (`fp32` merges in fp32, see [LoRA](../advanced/lora.md)); the engine's DiT precision is `--sglang-dit-precision`, which is not derived from it — set both to the same value. |
| `--fsdp-master-dtype` | `fp32` | Sharded master weights and optimizer state. |
| `--fsdp-reduce-dtype` | `fp32` | Gradient reduce-scatter. |

See [Dtype Control](../advanced/dtype-control.md).

### Algorithm

| Flag | Default | What |
|---|---|---|
| `--loss-type` | `policy_loss` | `policy_loss` (Flow-GRPO), `nft`, `sft_loss`, `custom_loss`, `dmd2`, `art` (DiffusionART); selects each trainer group's hooks from the loss hub, only `custom_loss` reads the four `--custom-*-path` hook flags. |
| `--advantage-estimator` | `grpo` | Only `grpo` today. |
| `--diffusion-clip-range` | `1e-4` | PPO ratio clip. |
| `--diffusion-adv-clip-max` | `5.0` | Advantage clamp. |
| `--diffusion-kl-beta` | `0.0` | Reference-KL coefficient, one value or one per stream; any `> 0` turns on a reference forward. |
| `--globalize-reward-std` | off | Batch-wide std instead of per-group. |
| `--globalize-reward-mean` | off | Batch-wide mean instead of per-prompt. |

---

## Complete reference

### Cluster

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--actor-num-nodes` | int | `1` | |
| `--actor-num-gpus-per-node` | int | `8` | |
| `--rollout-num-gpus` | int | – | For train-only SFT, unset colocates encoders with training; set it to reserve dedicated encoder GPUs, which also lets encoding overlap training. |
| `--rollout-num-gpus-per-engine` | int | `1` | sgl-d `num_gpus` per engine; defaults to all-TP. Fits in one node or spans whole nodes. |
| `--num-gpus-per-node` | int | `8` | |
| `--colocate` | flag | off | Train and rollout share GPUs and sync weights over CUDA IPC; without it, rollout gets its own GPUs and weights sync over NCCL. Async training requires it off. |
| `--offload` | flag | off | `--offload-train` + `--offload-rollout`. |
| `--offload-train` / `--no-offload-train` | tri-state | – | On by default under `--colocate`. |
| `--offload-rollout` / `--no-offload-rollout` | tri-state | – | On by default under `--colocate`. |
| `--offload-rollout-drop-weights` | flag | off | Frees the engines' trained weights while they sleep instead of copying them to host memory; the next weight sync rewrites them. Not with a sync that sends LoRA adapters alone. |
| `--skip-train-actor-gc-collect` | flag | off | The train actor's `clear_memory` after each rollout's training skips `gc.collect()` and only releases the CUDA cache; saves 0.2-0.5 s per rollout on a large actor process. |
| `--distributed-backend` | str | `nccl` | |
| `--distributed-timeout-minutes` | int | `10` | |

### Training backend

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--train-backend` | enum | `fsdp` | Only value. |
| `--fsdp-master-dtype` | enum | `fp32` | `fp32` / `bf16` / `fp16`. Load, shard, and optimizer-state precision. |
| `--fsdp-reduce-dtype` | enum | `fp32` | `bf16` matches flow_grpo's all-bf16 policy but adds cross-rank add-noise. |
| `--fsdp-frozen-params-in-forward-dtype` | flag | off | Store frozen parameters (a LoRA model's base, the teacher and reference models) in the dtype the forward reads them in, cast once at load: the same forward values, half the shard memory under an fp32 master and a bf16 forward. Trainable parameters keep `--fsdp-master-dtype`, which must be `fp32`. Not with a PEFT LoRA weight sync that pushes merged weights (`--colocate` without `--lora-ipc-weight-sync`). |
| `--diffusion-forward-dtype` | enum | `bf16` | `bf16` / `fp16` / `fp32`. |
| `--fsdp-cpu-offload` | flag | off | Offloads params, grads, optimizer state; the optimizer then runs on CPU. |
| `--fsdp-cpu-backend` | str | `gloo` | CPU process group for the above. |
| `--dp-replicate-size` | int | `1` | Hybrid sharding: replica count. `dp_shard` takes the ranks left over from this and SP. |
| `--expert-parallel-size` | int | `1` | Splits each MoE layer's experts over this many ranks; tokens travel to their experts. Needs a model whose experts are a `StackedExperts`. With `--expert-fsdp-size`, must divide the world size. |
| `--expert-fsdp-size` | int | `1` | Shards each expert-parallel rank's experts over this many ranks, as FSDP does; the ranks left over by it and `--expert-parallel-size` hold whole copies of the experts. Independent of `--dp-replicate-size`. |
| `--sequence-parallel-size` | int | `1` | USP = Ulysses × Ring. |
| `--ulysses-degree` | int | `0` | `0` = auto (Ulysses fills SP). The ring degree is SP ÷ this. |
| `--ring-algorithm` | str | `rotate` | How a ring stage (ring degree > 1) attends, in every call of the run. `rotate`: torch's ring attention; needs torch ≥ 2.11, a ring-capable attention backend and a sequence length the SP size divides. `gather`: each member gathers the others' keys and values and attends once, on `--fsdp-attention-backend`, whatever the length. MiniMax H3 runs a ring stage only with `gather`. |
| `--fsdp-attention-backend` | str | – | diffusers `set_attention_backend` value. On diffusers models `_flash_3` / `_flash_4` run the flash-attn package installed in the image, with a backward; diffusers downloads nothing. MiniMax H3's native package takes `native`, `_flash_3` and `_flash_4`, on the same installed packages. |
| `--fsdp-flow-shift` | str | – | SFT training sigma grid shift per latent stream, e.g. `visual=12,audio=3`; a bare number is the visual shift. `dmd2` noises its critic on this grid and takes one shift per stream; other RL pairs carry their rollout sigmas instead. Distinct from `--diffusion-flow-shift`. |
| `--fsdp-supervised-streams` | str | – | Latent streams the main objective trains: SFT supervises them, Flow-GRPO scores them, DMD2 distills them, and DiffusionNFT / DiffusionART optimize them via `--stream-mode`. A stream left out is still fed to the DiT, but the main objective skips it. SFT defaults to `visual,audio` and must include `visual`; a rollout loss on a model whose forward reads several streams must name them. |
| `--stream-mode` | str | – | Required when `--fsdp-supervised-streams` names multiple streams on a stream-view loss (`nft`, `art`): `separate` builds one `StreamView` per stream with its own reward/advantage or guidance and sums $\sum_i w_i L_i$ (`--stream-loss-weight`, without dividing by $\sum_i w_i$); `flatten` concatenates all supervised streams into one `joint` `StreamView` with a shared advantage/guidance and per-element mean reduction (weighting each stream by latent element count). |
| `--stream-loss-weight` | str | – | Per-stream loss weights under `--stream-mode separate` (e.g. `visual=1.0,audio=0.5`), scaling the total loss directly as $\sum_i w_i L_i$ without normalizing by $\sum_i w_i`; omitted streams default to `1.0`. |
| `--stream-filter-policy` | str | `any` | Zero-std dynamic filter policy under `--stream-mode separate` with `--dynamic-sampling-filter-path`: `any` keeps a prompt group when at least one view has non-zero reward std; `all` requires every view to vary; `primary` checks only the primary stream view. Rejected when only one `StreamView` is active or when no dynamic filter is enabled. |
| `--gradient-checkpointing` | flag | off | |
| `--gradient-checkpointing-attention-output-cache-gib` | float | `0` | With `--gradient-checkpointing`: GiB per GPU of attention outputs a training forward keeps from its first pass until its backward, so that a checkpointed block is recomputed without its attention kernel, to the same gradients. A block whose output no longer fits recomputes it; the trainer logs how many blocks the first forward kept. MiniMax H3's native package only, on `_flash_3` / `_flash_4` and without sequence parallelism; it keeps all 50 blocks' in about 6.8 GiB per 10,000 rows of the packed sequence. |
| `--deterministic-mode` | flag | off | See [Deterministic Training](../advanced/deterministic.md). |
| `--train-env-vars` | JSON | `{}` | Extra env for the training processes. |

### Optimizer and schedule

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--optimizer` | str | `adam` | AdamW. The only value the actor accepts. |
| `--lr` | float | `1e-6` | |
| `--adam-beta1` / `--adam-beta2` | float | `0.9` / `0.999` | β₂ matches flow_grpo, not the LLM-side `0.95`. |
| `--adam-eps` | float | `1e-8` | |
| `--weight-decay` | float | `0.0` | |
| `--clip-grad` | float | `1.0` | |
| `--lr-decay-style` | str | `constant` | `constant` / `linear` / `cosine` / `inverse-square-root` / `WSD`. |
| `--min-lr` / `--lr-warmup-init` | float | `0.0` | |
| `--lr-warmup-iters` | int | `0` | |
| `--lr-warmup-fraction` | float | – | |
| `--lr-decay-iters` | int | – | |
| `--lr-wsd-decay-iters` / `--lr-wsd-decay-style` | int / str | – | For `--lr-decay-style WSD`; style is `linear` / `cosine` / `exponential` / `minus_sqrt`. |
| `--use-checkpoint-lr-scheduler` | flag | off | No effect in the FSDP backend, which always restores a saved LR-scheduler state from `--load`. |
| `--override-lr-scheduler` | flag | off | No effect in the FSDP backend; rejected together with `--use-checkpoint-lr-scheduler`. |
| `--seed` | int | `1234` | |

### Rollout

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--hf-checkpoint` | str | – | **Required.** Pipeline to train and to serve; also the family source. |
| `--diffusion-model-family` | str | – | Registered family key: `sd3`, `wan2_2`, `ltx`, `ltx_av`, `qwen_image`, `qwen_image21`, `cosmos3`, `krea2`, `h3`. Overrides name matching. The longest pattern wins, so `Qwen-Image-2.1` resolves to `qwen_image21`. An LTX-2.3 name resolves to `ltx` (video alone); `ltx_av` (video with audio) trains the same checkpoint and is only ever named here. |
| `--diffusion-task` | str | – | **Required** unless the config declares no `tasks`. The task to train, one of the family config's `tasks`: `t2i` (sd3, krea2, qwen_image, qwen_image21, cosmos3), `t2v` (wan2_2, ltx, ltx_av), `t2va` (h3) or `ref2va` (h3, ordered references; trains the checkpoint's `transformer_ref` DiT). |
| `--rollout-function-path` | str | `miles.rollout.sglang_rollout.generate_rollout` | Inherited Miles default; that module is not shipped in miles-diffusion, so set it — diffusion recipes pass `miles.rollout.sglang_diffusion_rollout.generate_rollout`. |
| `--train-pipeline-config-path` | str | – | Your own `TrainPipelineConfig` for an unregistered family. Mutually exclusive with `--diffusion-model-family`. |
| `--model-backend-path` | str | – | Override the family's model loader. |
| `--diffusion-num-steps` | int | `10` | |
| `--diffusion-flow-shift` | float | – | Generation-schedule shift, sent to the engine. |
| `--rollout-microgroup-size` | int | `1` | |
| `--video-fps` (alias `--diffusion-fps`) | float | family's fps | Video only. The fps the video renders at, fractional rates included; defaults to the family's (LTX 24, Wan2.2 16, H3 24). Sent to the engine as given, and the fps rewards read the video by and saved media play at. H3's engine renders only at 24, so any other value is an error there. |
| `--diffusion-output-num-frames` | int | `1` | Rollout frame count; SFT target media must already have it. An H3 rollout renders at 24 fps for 4 to 15 s; the request names it by duration, frames / 24. |
| `--rollout-video-dtype` | enum | `keep` | `keep` / `uint8`: dtype of the decoded video in rollout and eval responses. `uint8` quantizes engine-side by truncation (×255, then clamp), cutting the response ~4x (with `--use-output-store`, the stored output). That matches the PickScore reward path; HPS, OCR, the OpenAI-API, VideoAlign, DeSync and ImageBind rewards round instead, so keep `keep` for them and for any consumer that needs the float tensor. |
| `--diffusion-guidance-scale` | float | `4.0` | |
| `--diffusion-guidance-scale-2` | float | – | Wan2.2 low-noise expert; **required** when training it. |
| `--diffusion-true-cfg-scale` | float | – | |
| `--diffusion-negative-prompt` | str | – | Unset sends none, so the engine's per-model default applies; flow_grpo recipes pass `" "`. |
| `--diffusion-noise-level` | str | `0.7` | One value, or one per latent stream (`visual=0.7,audio=0.3`); must be positive for an `sde` or `cps` stream, and an `ode` stream ignores it. |
| `--diffusion-quality` | enum | `exact` | `exact` / `lossless` / `high`: sglang-diffusion request quality level. `exact` is the bit-identical reference path; the looser levels mount rounding-changing fusions. |
| `--diffusion-height` / `--diffusion-width` | int | `512` | Rollout output size; SFT target media must already be this size. An H3 rollout takes one of its canvases at short edge 768, or, with a warning, a canvas an aspect-ratio preset renders at its own short edge; the request names it by aspect ratio and short edge. |
| `--diffusion-h3-reference-resize-mode` | str | `diffusers` | MiniMax H3 only: `reference_resize_mode` (`diffusers`, `max` or `match`) sent with every rollout and eval request; `diffusers` is sgl-d's default. |
| `--diffusion-audio-flow-shift` | float | `3.0` | MiniMax H3 only: audio flow shift for rollout. |
| `--diffusion-sde-type` | str | `sde` | `sde` / `cps` / `ode`, checked at startup unless `--sde-step-backend-path` is set. Selects the train-side SDE backend too. One value for every stream, or one per stream (`visual=cps,audio=ode`); Flow-GRPO scores the non-`ode` streams, which must be the `--fsdp-supervised-streams` ([SDE Step Backends](../advanced/sde-backend.md)). |
| `--sde-step-backend-path` | str | – | Custom dynamics. See [SDE backends](#sde-step-backends). |
| `--diffusion-num-sde-steps` | int | `0` | Read by the step strategy. |
| `--diffusion-sde-window-range` | `"lo,hi"` | – | For `sde_window`. Defaults to `[0, num_inference_steps)`. |
| `--diffusion-sde-candidate-steps` | `"1,2,3"` | – | Required by `epoch_global_random_choice`. |
| `--diffusion-step-strategy-path` | str | – | `(args, sample, num_steps, seed) -> (sde, ret, stop)` choosing the SDE, returned and last steps, e.g. `miles.rollout.step_strategy_hub.sde_window`. Flow-GRPO needs one. |
| `--diffusion-shape-strategy-path` | str | – | Path to `(args, sample, seed) -> (height, width)`, or `(height, width, num_frames)` to set a video's length too, called once per training prompt group. Built-ins: `weighted_*` / `balanced_*` over `resolution`, `num_frames`, `product`, `paired`, and `metadata_shape`. Eval always uses `--diffusion-height` / `--diffusion-width` / `--diffusion-output-num-frames`, as does training when unset. See [mixed resolution](customization.md#--diffusion-shape-strategy-path). |
| `--diffusion-resolution-buckets` | `"HxW,HxW"` | – | Candidate sizes, height first, for the built-ins that draw a resolution. Each dimension must be a positive multiple of the model family's `resolution_granularity` (`16` for `qwen_image`, `32` for `h3`); an `h3` canvas must also be one its aspect-ratio presets render (see [H3](../models/h3/h3.md)). |
| `--diffusion-resolution-weights` | `"2,1,1"` | – | Relative sampling weights in bucket order, one per bucket. Omit for uniform sampling. |
| `--diffusion-num-frames-buckets` | `"96,120,192"` | – | Candidate video frame counts for the built-ins that draw a length. The family checks each (`h3`: 4 to 15 s at 24 fps). |
| `--diffusion-num-frames-weights` | `"2,1,1"` | – | Relative sampling weights for `--diffusion-num-frames-buckets`, one per bucket. Omit for uniform sampling; `weighted_paired` and the `balanced_*` strategies take none. |
| `--rollout-return-full-trajectory` | flag | off | Ask the engine for the whole denoising trajectory instead of only the steps the step strategy requests. The train tensors are identical; kept for debugging and A/B runs. |
| `--diffusion-log-prob-no-const` | flag | off | Drop log-prob constants on the engine (pairs with the CPS backend). Forced on for `cps` / `ode`. |
| `--diffusion-generator-device` | str | `cuda` | |
| `--rollout-patch-group` | str | – | Comma-separated numeric-parity patch groups: `qwen_image`, `wan`, `ltx` (the video-only `ltx` family needs it; `ltx_av` must not have it). |
| `--update-weight-target-module` | str | `transformer` | Modules to train and sync. Wan2.2: `transformer,transformer_2`. |
| `--hf-checkpoint-component` | str | – | `<module>=<component>[,...]`: the checkpoint component a trained module is read from, in every HF checkpoint the run loads. Default: the component of the module's own name. MiniMax H3 Ref2VA: `transformer=transformer_ref`. |
| `--update-weight-buffer-size` | int | 512 MiB | Weight-sync chunk size in bytes. |
| `--rollout-seed` | int | `42` | |
| `--rollout-shuffle` | flag | off | Shuffle the prompt order once per epoch (seeded by `--rollout-seed`). Off reads the jsonl in file order; the SFT rollout (`miles.rollout.sft_rollout`) shuffles every epoch regardless. |
| `--over-sampling-batch-size` | int | – | Must equal `--rollout-batch-size` today. |
| `--sglang-server-concurrency` | int | `512` | In-flight generate requests are capped at this × the number of engines — one global limit, with each request routed to the least-loaded engine. |
| `--use-distributed-post` | flag | off | Rollout HTTP POSTs go through per-node Ray actors instead of the local client (`--num-gpus-per-node` actors per node). |
| `--use-miles-router` | flag | off | **Required** — the SGLang router is not supported here. |
| `--miles-router-timeout` | float | – | |
| `--miles-router-max-connections` | int | – | |
| `--miles-router-health-check-failure-threshold` | int | `3` | |

### Data and batching

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--prompt-data` | str | – | jsonl, one row per prompt. |
| `--input-key` | str | `input` | |
| `--metadata-key` | str | `metadata` | |
| `--data-source-path` | str | – | Defaults to `RolloutDataSourceWithBuffer`. |
| `--disable-rollout-global-dataset` | flag | off | Manage data yourself. The shipped diffusion rollout asserts the global dataset, so this needs a custom `--rollout-function-path`. |
| `--rollout-batch-size` | int | – | **Required.** |
| `--n-samples-per-prompt` | int | `1` | |
| `--global-batch-size` | int | derived | |
| `--num-steps-per-rollout` | int | derived | |
| `--micro-batch-size` | int | `1` | Flat: train-pair dicts per DiT forward, contiguous within an optimizer window. |
| `--micro-batch-size-sample` | int | – | 2D: samples per DiT-forward tile. |
| `--micro-batch-size-tstep` | int | – | 2D: SDE timesteps per tile. Set with the above. |
| `--diffusion-train-iter-order` | enum | `sample_major` | `sample_major` / `timestep_major`. Tile visit order; only meaningful with the 2D pair. |
| `--train-dp-split-mode` | enum | `contiguous` | `contiguous` lets a micro-batch reproduce a rollout microgroup exactly; `stride` deals samples round-robin, which balances the ranks when samples of different prompts differ in cost. |
| `--train-balance-microbatches-by-length` | flag | off | `dmd2` only, on a family that reports each sample's train sequence length (H3): after the DP split, deals each optimizer step's samples to the ranks and micro-batch positions longest first, so the micro-batches FSDP runs in lockstep hold samples of similar length. Each step keeps its samples. Not with `--micro-batch-size-sample` or `--use-output-store`. |
| `--num-rollout` | int | – | Required unless `--num-epoch` is set. |
| `--num-epoch` | int | – | |
| `--start-rollout-id` | int | – | Resumed from `--load` when unset. |
| `--sft-encoder-checkpoint` | str | – | SFT only: tokenizer/text_encoder/vae source. |
| `--sft-frame-stride` | int | `1` | SFT encode temporal stride; target videos hold exactly `(num_frames - 1) * stride + 1` frames. |
| `--sft-offload-encoder` | flag | off | SFT only: keep the frozen encoder in host RAM, on the GPU only during encode bursts. |

### Evaluation

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--eval-interval` | int | – | Requires configured eval datasets. |
| `--eval-prompt-data` | str+ | – | `<name> <path>` pairs, all after one flag (repeating the flag keeps only the last). |
| `--eval-config` | str | – | OmegaConf YAML/JSON; overrides `--eval-prompt-data`. |
| `--eval-function-path` | str | – | Defaults to `--rollout-function-path`. |
| `--eval-input-key` | str | – | |
| `--n-samples-per-eval-prompt` | int | `1` | |
| `--diffusion-eval-num-steps` | int | – | Defaults to `--diffusion-num-steps`. |
| `--skip-eval-before-train` | flag | off | |
| `--eval-reward-key` | str | – | Defaults to `--reward-key`. |

### Algorithm and loss

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--loss-type` | enum | `policy_loss` | `policy_loss` / `nft` / `sft_loss` / `custom_loss` / `dmd2` / `art`. |
| `--advantage-estimator` | enum | `grpo` | |
| `--disable-grpo-std-normalization` | flag | off | Subtract the group mean only; skip dividing by the group std. Std normalization is also skipped when `n_samples_per_prompt == 1`, since a one-sample group has no std. With `--globalize-reward-mean` the batch mean is subtracted instead, and the batch-wide std from `--globalize-reward-std` is skipped too. |
| `--globalize-reward-mean` | flag | off | Leave **off** for flow_grpo parity. |
| `--globalize-reward-std` | flag | off | **On** for flow_grpo's PickScore recipe. |
| `--diffusion-clip-range` | float | `1e-4` | |
| `--diffusion-adv-clip-max` | float | `5.0` | Under `nft` this also sets the advantage-to-`r` slope. |
| `--diffusion-recompute-old-log-prob` | flag | off | Recompute old log-probs with the trainer forward instead of trusting the rollout's. `policy_loss` only. |
| `--diffusion-score-centering` | flag | off | Experimental: cancels the train/rollout drift in the PPO gradient with a closed-form centering term ([SDE Step Backend §5](../advanced/sde-backend.md#5-score-centering-experimental)); needs `--diffusion-sde-type sde` and `--diffusion-debug-mode`, not with `--diffusion-recompute-old-log-prob`. |
| `--diffusion-kl-beta` | str | `0.0` | Weight of the pull toward the `--ref-mode` model, one value or one per stream (`visual=0,audio=0.0001`). A scored Flow-GRPO stream adds the squared gap of its step means over `2·std²` ([SDE Step Backend](../advanced/sde-backend.md#per-latent-stream)); an `ode` stream, and every pair under `nft`, adds the velocity MSE `mean((v_θ − v_ref)²)`, which DiffusionNFT's code weights by `1e-4`. |
| `--diffusion-log-prob-weight` | str | – | Weight of each scored stream's per-element mean log-prob in the Flow-GRPO ratio, applied as typed: one value or one per scored stream (`visual=0.5,audio=0.5`). Unset: each stream's share of the latent elements ([SDE Step Backend](../advanced/sde-backend.md#per-latent-stream)). |
| `--ref-mode` | enum | – | KL reference: `none` / `lora_base` (actor with adapters disabled) / `ref` (the model from `--ref-load`). Auto: `lora_base` when any stream's KL > 0. |
| `--ref-load` | str | – | HF pipeline checkpoint of an independent frozen reference model. Requires `--ref-mode ref`. |
| `--ref-lora-adapter-path` | str+ | – | PEFT adapter directories applied to `--ref-load`, one per `--update-weight-target-module` entry, in order. |
| `--ref-cpu-offload` | flag | off | Keep the reference shards in pinned CPU memory between forwards (FSDP `CPUOffloadPolicy`). |
| `--teacher-load` | str | – | HF pipeline checkpoint of a frozen teacher model; the actor runs it without grad on the micro-batches whose prepare hook returns a `PreparedBatches.teacher` stage, and `--loss-type dmd2` scores the student's samples with it. |
| `--teacher-lora-adapter-path` | str+ | – | PEFT adapter directories applied to `--teacher-load`, one per `--update-weight-target-module` entry, in order. |
| `--teacher-cpu-offload` | flag | off | Keep the teacher shards in pinned CPU memory between forwards. |
| `--teacher-from-lora-base` | flag | off | Run the teacher's forwards on the model that trains LoRA over `--teacher-load` (under `dmd2`, the critic), with its adapters disabled, instead of loading that checkpoint a second time. Needs `--use-lora` with a `gaussian` or `kaiming-uniform` init and no teacher adapters. |
| `--custom-prepare-train-batch-path` | str | – | `custom_loss` only: builds DiT inputs. |
| `--custom-loss-function-path` | str | – | `custom_loss` only: loss **formula** only — the DiT forward stays in the actor. |
| `--custom-train-input-postprocess-path` | str | – | `custom_loss` only: preprocesses a rank's train pairs (the converted rollout output) before they are split into micro-batches, and returns the pairs to train on. `ctx.external_data` holds earlier trainer groups' outputs. |
| `--custom-train-output-function-path` | str | – | `custom_loss` only: runs without grad after a rollout's train steps; its return value reaches the paired rank of each later trainer group as `ctx.external_data[<role>]`. |
| `--diffusion-nft-beta` | float | `1.0` | |
| `--diffusion-nft-timestep-strategy-path` | str | `…nft.drop_random_steps` | `(args, num_steps, generator) -> list[int]` returning the denoising steps each sample trains on, in training order; `generator` is seeded per sample. Built in: `drop_random_steps` (random order), `drop_final_steps` (schedule order, noisiest first). The final clean output (σ = 0) is never a training step. |
| `--diffusion-nft-num-dropped-timesteps` | int | `0` | Steps the built-in strategies drop: random ones per sample for `drop_random_steps`, the final (lowest-noise) ones for `drop_final_steps`. |
| `--no-diffusion-nft-adaptive-weight` | flag | off | |
| `--diffusion-art-mask-threshold` | float | `1e-5` | `art` trust region: a pair whose velocity has moved from `v_old` by this much, as the per-element KL between their Flow-GRPO SDE steps at noise level 0.8, is left out of the loss while the update would push it further out. Logs the KL as `train/art_step_kl` and the share of pairs left out as `train/art_masked_frac`. |
| `--diffusion-art-reference-mse-beta` | float | `0.0` | `art`: weight of the MSE to the reference model's velocity (`--ref-mode lora_base` or `ref`), added to every pair's loss, a masked pair's too. Logs `train/art_reference_mse`. |
| `--dmd2-critic-steps-per-rollout` | int | `5` | Critic optimizer steps per rollout under `dmd2`, before the actor's single step. Each DP shard must split into this many steps. The last step's samples are scored by the critic before that step's update, and the actor trains on them only. |
| `--dmd2-teacher-guidance-scale` | float | – | Required by `dmd2`: the teacher's CFG scale when scoring the student's samples; `1` runs it unguided. |
| `--dmd2-score-sigma-range` | float float | `0.02 0.98` | `MIN MAX` of the unshifted sigma at which `dmd2` scores the student's samples: the last critic step draws grid points in this range and reads them through each stream's `--fsdp-flow-shift`. The default is the reference DMD2 range. |
| `--dmd2-critic-loss-space` | str | `velocity` | `velocity` or `x0`: the space of the critic's flow-matching loss. `x0` regresses x0 = x_σ − σ·v, which weights the velocity MSE by σ². |
| `--dmd2-critic-scoring` | str | `reuse-critic-step` | How the critic scores its last step's samples. `reuse-critic-step`: that step's training forward, drawn in `--dmd2-score-sigma-range`, is the score. `original`: the reference's separate draw and critic forward before the critic trains on them (one more critic forward per scored sample). |
| `--dmd2-critic-draw-seed` | str | `microbatch` | What seeds the critic's grid point and noise. `microbatch`: the micro-batch number and DP rank, as SFT seeds them. `sample`: the sample index, so a sample draws the same wherever `--train-balance-microbatches-by-length` places it. |
| `--dmd2-pdmd` | flag | off | PDMD (arXiv:2609.35768): per sample and distilled stream, the student update loses its component along the critic's x0 minus the student's sample, an estimate of the critic's own error. Logs the share of the update norm that is kept as `train/dmd2_grad_kept_norm_ratio` (also `_step{i}` and, with several distilled streams, `_<stream>`). |
| `--critic-load` | str | `--teacher-load` | `dmd2` only: HF pipeline checkpoint the critic starts from. Its checkpoints go to the sibling `<--save>_critic` dir. |
| `--critic-lr` | float | `--lr` | `dmd2` only: the critic's learning rate. |

### Reward

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--rm-type` | str | – | Single built-in reward (`pickscore` / `hps` / `hpsv3` / `geneval` / `ocr` / `clap` / `dover` / `audiobox` / `videoalign` / `desync` / `imagebind` / `openai_api` / `custom_api` / `none`), a real-weighted linear combination (`0.6*pickscore+0.4*clap`, `1.0*pickscore+0.0*hps` for monitor-only components, `1.0*pickscore-0.2*ocr` for penalty terms), or per-view mappings under `--stream-mode separate` (`visual=pickscore,audio=0.7*clap+0.3*audiobox`). `none` returns constant 0 and skips decoding training rollouts when no active scorer reads media. Overridable per sample via `metadata.rm_type`; ignored when `--custom-rm-path` is set. |
| `--custom-api-rm-config` | str | – | Required for `--rm-type custom_api`: a YAML file or inline `base64:<payload>` with `actor_class`, `actor_kwargs`, `max_concurrency`. A flat mapping configures the default OpenAI-compatible image actor. |
| `--openai-api-rm-config` | str | – | Required for `--rm-type openai_api`; same format as `--custom-api-rm-config`. |
| `--group-rm` | flag | off | Score a whole prompt group at once. |
| `--custom-rm-path` | str | – | `async def rm(args, samples) -> list[float \| dict[str, float]]`. Batched only; replaces the `--rm-type` dispatch entirely. Shipped: `miles.rollout.rm_hub.weighted_mixture_rm.weighted_mixture_rm` (weighted sum of built-in rewards). |
| `--custom-rm-args` | str | – | Opaque config string for the custom RM, read as `args.custom_rm_args`; e.g. `"hps=0.7,pickscore=0.3"` for `rm_hub.weighted_mixture_rm`. |
| `--rm-url` | str | – | URL of a remote reward service, e.g. `http://localhost:8000`; mirrors miles core. No built-in `--rm-type` reads it yet, so read it from a `--custom-rm-path` function. |
| `--reward-key` | str | – | For dict-valued rewards: the entry GRPO trains on. Every entry is also logged as `rollout/reward/<key>_mean` and `eval/<dataset>/<key>`. |
| `--custom-reward-post-process-path` | str | – | Replace advantage normalisation. |
| `--pickscore-model-path` | str | – | Required for `--rm-type pickscore`. |
| `--pickscore-processor-path` | str | – | Required for `--rm-type pickscore`. |
| `--pickscore-num-workers` | int | `1` | |
| `--pickscore-num-gpus-per-worker` | float | `1.0` | Standalone workers only; fractional values allowed. |
| `--pickscore-reward-colocate` | flag | off | Seats `--pickscore-num-workers` actors on the rollout GPUs, one per placement-group bundle, sharing them with the train actor and rollout engine. Requires `--colocate`. |
| `--pickscore-batch-size` | int | `8` | |
| `--pickscore-num-frames` | int | – | Frames scored per video; unset = all. |
| `--hps-num-workers` | int | `1` | |
| `--hps-num-gpus-per-worker` | float | `1.0` | Standalone workers only; fractional values allowed. |
| `--hps-reward-colocate` | flag | off | Seats `--hps-num-workers` actors on the rollout GPUs, one per placement-group bundle, sharing them with the train actor and rollout engine. Requires `--colocate`. |
| `--hps-batch-size` | int | `8` | |
| `--hps-version` | enum | `v2.1` | `v2.0` / `v2.1`. |
| `--hps-checkpoint-path` | str | – | Local checkpoint; unset downloads from Hugging Face. |
| `--hpsv3-num-workers` | int | `1` | |
| `--hpsv3-num-gpus-per-worker` | float | `1.0` | Standalone workers only; fractional values allowed. |
| `--hpsv3-reward-colocate` | flag | off | Seats `--hpsv3-num-workers` actors on the rollout GPUs, one per placement-group bundle, sharing them with the train actor and rollout engine. Requires `--colocate`. |
| `--hpsv3-batch-size` | int | `8` | |
| `--hpsv3-checkpoint-path` | str | – | Local `HPSv3.safetensors`; unset downloads from `MizzenAI/HPSv3`. |
| `--hpsv3-num-frames` | int | – | Frames scored per video; unset = all. |
| `--hpsv3-score-type` | enum | `mean` | `mean` or `art-paper-style` (clamp per-frame score at 15.0, then average top 30% frames). |
| `--hpsv3-prompt-metadata-key` | str | – | Optional key in each sample's metadata dict holding the visual prompt for HPSv3; unset scores against `sample.prompt`. |
| `--geneval-num-workers` | int | `1` | |
| `--geneval-num-gpus-per-worker` | float | `1.0` | Standalone workers only; fractional values allowed. |
| `--geneval-reward-colocate` | flag | off | Seats `--geneval-num-workers` actors on the rollout GPUs, one per placement-group bundle, sharing them with the train actor and rollout engine. Requires `--colocate`. |
| `--geneval-batch-size` | int | `8` | |
| `--geneval-checkpoint-path` | str | – | Local copy of GenEval's mmdet Mask2Former checkpoint; unset downloads it from `download.openmmlab.com`. |
| `--clap-num-workers` | int | `1` | |
| `--clap-num-gpus-per-worker` | float | `1.0` | Standalone workers only; fractional values allowed. |
| `--clap-reward-colocate` | flag | off | Seats `--clap-num-workers` actors on the rollout GPUs, one per placement-group bundle, sharing them with the train actor and rollout engine. Requires `--colocate`. |
| `--clap-batch-size` | int | `8` | |
| `--clap-model-path` | str | `laion/larger_clap_general` | CLAP checkpoint (transformers `ClapModel`) for `--rm-type clap`, which scores the rollout's waveform against its prompt. |
| `--clap-prompt-metadata-key` | str | – | Optional key in each sample's metadata dict holding the audio prompt for CLAP; unset scores against `sample.prompt`. |
| `--dover-num-workers` | int | `1` | |
| `--dover-num-gpus-per-worker` | float | `1.0` | Standalone workers only; fractional values allowed. |
| `--dover-reward-colocate` | flag | off | One worker per rollout GPU. Requires `--colocate`. |
| `--dover-batch-size` | int | `1` | Videos per actor call, each with three technical clips and one aesthetic clip. |
| `--dover-checkpoint-path` | str | – | Local DOVER or DOVER++ checkpoint; unset downloads `teowu/DOVER/DOVER.pth`. |
| `--dover-score-type` | enum | `overall` | `overall` / `aesthetic` / `technical`, using DOVER's official [0, 1] calibration. |
| `--audiobox-num-workers` | int | `1` | |
| `--audiobox-num-gpus-per-worker` | float | `1.0` | Standalone workers only; fractional values allowed. |
| `--audiobox-reward-colocate` | flag | off | One worker per rollout GPU. Requires `--colocate`. |
| `--audiobox-batch-size` | int | `8` | Samples per actor call; their 10 s windows are stacked into one forward. |
| `--audiobox-checkpoint-path` | str | – | `facebook/audiobox-aesthetics` repo id or a local dir; unset downloads the HF repo. |
| `--audiobox-score-type` | enum | `pq` | `pq` / `pc` / `ce` / `cu` / `art-paper-style`: single aesthetic axis or `(CE + CU + PQ - PC) / 40`. |
| `--videoalign-num-workers` | int | `1` | |
| `--videoalign-num-gpus-per-worker` | float | `1.0` | Standalone workers only; fractional values allowed. |
| `--videoalign-reward-colocate` | flag | off | One worker per rollout GPU. Requires `--colocate`. |
| `--videoalign-batch-size` | int | `4` | Videos per actor call, embedded in one forward. |
| `--videoalign-model-path` | str | `Qwen/Qwen2-VL-2B-Instruct` | Base model config and processor for `--rm-type videoalign`. |
| `--videoalign-checkpoint-path` | str | – | Local VideoReward `model.pth`; unset downloads it from `KwaiVGI/VideoReward`. |
| `--videoalign-score-type` | enum | `overall` | `overall` / `vq` / `mq` / `ta` / `art-paper-style`: `overall` sums all three normalized heads; `art-paper-style` computes `0.5 * VQ + 0.5 * TA`. |
| `--videoalign-prompt-metadata-key` | str | – | Optional key in each sample's metadata dict holding the visual prompt for VideoAlign; unset scores against `sample.prompt`. |
| `--desync-num-workers` | int | `1` | |
| `--desync-num-gpus-per-worker` | float | `1.0` | Standalone workers only; fractional values allowed. |
| `--desync-reward-colocate` | flag | off | One worker per rollout GPU. Requires `--colocate`. |
| `--desync-batch-size` | int | `8` | Samples per actor call. |
| `--desync-checkpoint-path` | str | – | Local `synchformer_state_dict.pth`; unset downloads it from `hkchengrex/MMAudio`. |
| `--desync-score-type` | enum | `neg-offset` | `neg-offset` (`-offset`) or `art-paper-style` (`1 / (1 + offset)`). |
| `--imagebind-num-workers` | int | `1` | |
| `--imagebind-num-gpus-per-worker` | float | `1.0` | Standalone workers only; fractional values allowed. |
| `--imagebind-reward-colocate` | flag | off | One worker per rollout GPU. Requires `--colocate`. |
| `--imagebind-batch-size` | int | `8` | Samples per actor call, embedded in one forward. |
| `--imagebind-checkpoint-path` | str | – | Local `imagebind_huge.pth`; unset downloads the official checkpoint. |
| `--ocr-num-workers` | int | `4` | |
| `--rollout-parser-num-workers` | int | `1` | Ray actors deserializing rollout responses. Raise when trajectory tensors are large. |
| `--rollout-fetch-in-parser` | flag | off | Parser actors pick the least-loaded engine through the miles router, then fetch and parse its response in place, skipping the router's data plane and the manager's event loop. Requires `--use-miles-router` and at least as many parser workers as concurrency slots. |

### Rollout customization hooks

Every one takes a dotted path.

| Flag | Replaces |
|---|---|
| `--custom-generate-function-path` | The inner `generate` call in the diffusion rollout. |
| `--dynamic-sampling-filter-path` | Per-group keep/drop (DAPO-style). |
| `--buffer-filter-path` | Buffer selection. |
| `--custom-convert-samples-to-train-data-path` | The whole samples → train-data conversion. |
| `--custom-expand-samples-to-train-pairs-path` | Just the sample → train-pair expansion. |
| `--custom-rollout-log-function-path` | Train rollout logging. |
| `--custom-eval-rollout-log-function-path` | Eval rollout logging. |

### LoRA

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--use-lora` | flag | off | |
| `--lora-rank` / `--lora-alpha` | int | `64` / `64` | |
| `--lora-adapter-path` | str+ | – | PEFT adapter directories the actor continues from, one per `--update-weight-target-module` entry, in order; `--lora-rank` / `--lora-alpha` must match their configs. |
| `--lora-target-modules` | str+ | – | Defaults per model family. |
| `--lora-init-weights` | str | `gaussian` | `kaiming-uniform` maps to PEFT's default; other PEFT schemes pass through. Native LoRA takes `gaussian` or `kaiming-uniform` only. |
| `--lora-forward` | str | `unmerged` | Native LoRA only. `unmerged` adds each adapter's low-rank update to its module's output; `merged` runs on the weight with the adapter merged in, the weight the sync sends the rollout, at the cost of a merge per weight per forward and the merged weight kept for the backward; needs `--gradient-checkpointing`. |
| `--lora-ipc-weight-sync` | flag | off | Push only `lora_A`/`lora_B` over CUDA IPC and let the rollout merge them (`weight_update_mode=lora_merge`); without it, the trainer merges LoRA into the base weights and pushes full weights. Requires `--use-lora`, and `--colocate` whenever weights are synced (not under `--train-only` / `--debug-rollout-only`). Without `--colocate`, LoRA always pushes `lora_A`/`lora_B` over NCCL for the rollout to merge. |

### EMA

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--use-ema` | flag | off | Maintains an EMA copy as `π_old`. Needs a consumer: `--rollout-weights ema`, or `--loss-type nft`, which trains against it and requires both this flag and `--rollout-weights ema`. |
| `--rollout-weights` | enum | `actor` | `actor` / `ema`: which weights get pushed to rollout. `ema` requires `--use-ema`. |
| `--ema-decay-init` | float | `0.001` | Decay during the flat period, counted in actor optimizer steps. |
| `--ema-decay-ramp` | float | `0.001` | Increase per actor optimizer step after the flat period; the ramp restarts from zero. |
| `--ema-decay-max` | float | `0.5` | Ceiling. |
| `--ema-decay-flat-steps` | int | `0` | |

### Checkpointing

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--save` | str | – | |
| `--save-interval` | int | – | Requires `--save`. |
| `--save-total-limit` | int | – | Keeps only the newest N checkpoints of `--save`, newest by modification time, deleting older ones after each save. Default: all. |
| `--no-save-optim` | flag | off | Skips AdamW and LR-scheduler state; `--load` still resumes the model, EMA, and RNG with a fresh optimizer. |
| `--load` | str | – | |
| `--ckpt-step` | int | – | Defaults to `latest_checkpointed_iteration.txt`. |
| `--no-load-optim` / `--no-load-rng` | flag | off | |
| `--async-exact-resume` | flag | off | Async training only. Also checkpoints the EMA from before the latest step and resamples the first resumed batch with it, so a resume matches an uninterrupted run. Off: that batch samples the loaded EMA. |

### Logging

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--use-wandb` | flag | off | |
| `--wandb-project` | str | – | |
| `--wandb-group` / `--wandb-team` / `--wandb-host` / `--wandb-key` | str | – | |
| `--wandb-run-id` | str | – | Logs to the W&B run with this id, resuming it if it exists, so a job restarted from a checkpoint keeps one run. Default: a new run. |
| `--wandb-mode` | enum | – | `online` / `offline` / `disabled`. Overrides `WANDB_MODE`. |
| `--wandb-dir` | str | – | Defaults to `./wandb`. |
| `--disable-wandb-random-suffix` | flag | off | Run names include a random suffix by default; pass this flag to disable it. |
| `--wandb-log-num-images` | int | `0` | Images/videos per rollout; `0` disables. |
| `--wandb-log-image-interval` | int | `1` | Send media every N rollouts. |
| `--log-loss-sigma-bucket` | int | `10` | Sigma buckets for the per-bucket loss curves (emitted by the SFT loss): `loss_<stream>_sigma_*` for each supervised stream, bucketed by its own sigma; the total `loss` is never bucketed, since each stream reads the shared grid index through its own shift. `0` disables. |
| `--use-miles-dashboard` | flag | off | Async phase/trajectory telemetry. |
| `--miles-dashboard-workspace` | str | `./miles_dashboard` | |

### Fault tolerance

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--use-fault-tolerance` | flag | off | Health-check rollout engines and kill one that fails a check; restarting it is not wired into the diffusion training loop. |
| `--rollout-health-check-interval` | float | `30.0` | Seconds between engine probes (`GET /health_generate`, a readiness check that runs no generation); the miles router polls `/health` on the same interval. |
| `--rollout-health-check-timeout` | float | `30.0` | |
| `--rollout-health-check-first-wait` | float | `0` | Grace period for compilation/init. |

### Debugging

| Flag | Type | Default | Notes |
|---|---|---|---|
| `--debug-rollout-only` | flag | off | Rollout, no training. |
| `--train-only` | flag | off | No engines, no weight sync, no eval. (`--debug-train-only` is a legacy alias.) |
| `--debug-skip-optimizer-step` | flag | off | No backward/step — weights never drift. Use it to measure pure forward divergence from the engine. |
| `--save-debug-rollout-data` | path template | – | Fills `{rollout_id}`. |
| `--save-eval-media-dir` | path | – | Keeps every eval sample's video (with its audio when the engine returns it) or image under `<dir>/eval_<rollout_id>/`, with an `index.jsonl` of prompts, seeds and rewards. Independent of `--wandb-log-num-images`. |
| `--load-debug-rollout-data` | path template | – | Replays a rollout with **no engines started**. |
| `--load-debug-rollout-data-subsample` | float | – | |
| `--save-debug-train-data` | path template | – | Fills `{rollout_id}` and `{rank}`. |
| `--dump-details` | dir | – | Sets the debug dump paths for post-hoc analysis. |
| `--diffusion-debug-mode` | flag | off | Engine returns per-step debug tensors; enables the `model_output_*_abs_diff` and `prev_mean_diff_over_noise_std` metrics. |

`--debug-skip-optimizer-step` + `--diffusion-debug-mode` is the standard train/rollout alignment
probe: frozen weights, and the metrics report exactly how far the two forwards drift.

### CI

`--ci-test`, `--ci-metric-checker-key`, `--ci-metric-checker-threshold`. Used by `tests/e2e`;
not meant for manual runs.

---

## SDE step backends

`--diffusion-sde-type` picks the train-side backend automatically:

| `--diffusion-sde-type` | Backend | Dynamics |
|---|---|---|
| `sde` | `FlowSdeStepBackend` | Flow-matching SDE over the rollout's recorded sigmas. |
| `ode` | none | Deterministic rollout (NFT, DMD2, DiffusionART); Flow-GRPO does not score an `ode` stream. |
| `cps` | `CpsSdeStepBackend` | CPS kernel over the rollout's recorded sigmas, log-prob without constants. |

`--sde-step-backend-path` overrides the mapping with your own `SdeStepBackend` subclass.
