---
title: Customization
description: Plug-points where you can drop in your own Python without forking miles-diffusion.
---
Most of miles-diffusion's behavior can be replaced with user-supplied Python by
passing a `--*-path` flag (loaded via `miles.utils.misc.load_function` as a
dotted import path). This page lists the diffusion-relevant hooks, the
signatures they expect, and the defaults they replace — in the same spirit as
[Miles customization](https://miles.radixark.com/docs/user-guide/customization).

## At a glance

| Stage | Flag | Replaces |
|---|---|---|
| **Rollout** | `--rollout-function-path` | The whole rollout loop |
| | `--eval-function-path` | The eval rollout |
| | `--data-source-path` | How prompts / buffer are loaded |
| | `--custom-generate-function-path` | One microgroup's generation |
| | `--diffusion-step-strategy-path` | Which denoising steps enter training |
| **Reward** | `--custom-rm-path` | Batched reward computation |
| | `--custom-reward-post-process-path` | Advantage normalization |
| **Filtering** | `--dynamic-sampling-filter-path` | Per-group keep / drop |
| | `--buffer-filter-path` | Buffer dequeue selection |
| **Training** | `--custom-expand-samples-to-train-pairs-path` | Trajectory → train pairs |
| | `--custom-convert-samples-to-train-data-path` | Full sample → train_data |
| | `--custom-prepare-train-batch-path` | DiT batch preparation |
| | `--custom-loss-function-path` | Loss formula only |
| | `--custom-train-input-postprocess-path` | Train-pair preprocessing before micro-batching |
| | `--custom-train-output-function-path` | Output handed to later trainer groups |
| | `--sde-step-backend-path` | Train-side SDE dynamics |
| **Logging** | `--custom-rollout-log-function-path` | Train-rollout logging |
| | `--custom-eval-rollout-log-function-path` | Eval-rollout logging |
| **Model family** | `--train-pipeline-config-path` | Family `TrainPipelineConfig` |
| | `--model-backend-path` | Model load / FSDP backend |

`--loss-type` (`policy_loss` / `nft` / `sft_loss` / `custom_loss` / `dmd2` / `art`) selects the train-side
hooks of each trainer group from the loss hub, and picks the default expand path; see § Training.

***

## Rollout

### `--rollout-function-path`

Replace the entire train rollout. Diffusion recipes pass
`miles.rollout.sglang_diffusion_rollout.generate_rollout`; the flag's default
(`miles.rollout.sglang_rollout.generate_rollout`, the LLM path) is not shipped in miles-diffusion.

```python
def generate_rollout(
    args, rollout_id, data_source, evaluation=False
) -> RolloutFnTrainOutput | RolloutFnEvalOutput:
    ...
```

`miles/ray/rollout.py` passes the data source positionally through `call_rollout_fn`.
Legacy list/dict returns are still wrapped into the corresponding output dataclass by
`miles.rollout.base_types.call_rollout_fn`.

With `--use-output-store`, a rollout function that does not go through `generate_rollout_async` sets
`GenerateState(args).media_outputs_left` to the number of outputs to keep for its media logging at the start of each
rollout, and calls `release_generated_outputs` after a reward it runs itself.

### `--eval-function-path`

Same shape as the rollout function. Defaults to `--rollout-function-path` when
unset.

### `--data-source-path`

**Class** (not a function). Default:
`miles.rollout.data_source.RolloutDataSourceWithBuffer`.

```python
class CustomDataSource:
    def __init__(self, args): ...
    def get_samples(self, num_samples) -> list[list[Sample]]: ...
    def add_samples(self, samples) -> None: ...
    def save(self, rollout_id) -> None: ...
    def load(self, rollout_id=None) -> None: ...
```

`RolloutManager` also reads `len(data_source.dataset)` when `--num-rollout` is unset.

### `--custom-generate-function-path`

Replace the inner microgroup generator inside
`generate_and_rm_microgroup`. Default: `generate_microgroup`.

```python
async def custom_generate(
    args, microgroup: list[Sample], sampling_params: dict, *, evaluation: bool = False
) -> list[Sample]:
    ...
```

`evaluation=` is optional — if your signature omits it, the caller skips that kwarg.

With `--use-output-store`, `generate_microgroup` leaves `sample.generated_output` as a `StoredTensor`: the output
stays in the store for the reward actors, and a custom generate function cannot read it.

### `--diffusion-step-strategy-path`

Select which denoising steps contribute SDE log-probs / train pairs, and which
latents the engine ships back for the trainer. Stock implementations live in
`miles/rollout/step_strategy_hub.py`.

```python
def strategy(args, sample, num_steps, seed) -> tuple[list[int] | None, list[int] | None, int | None]:
    # returns (sde_step_indices, return_step_indices, stop_step_index)
    # sde None = no per-step filter: every step uses --diffusion-sde-type
    # return None = the engine returns every step's latent
    # stop None = the engine runs every step; otherwise its last step goes straight to sigma 0
    ...
```

`--rollout-return-full-trajectory` overrides `return_step_indices` back to all
steps for debugging / A-B runs.

| Stock | Behavior |
|---|---|
| `sde_window` | Random contiguous window (`--diffusion-num-sde-steps`, `--diffusion-sde-window-range`); returns all latents its steps touch |
| `epoch_global_random_choice` | Subset of `--diffusion-sde-candidate-steps`, shared by each block of `--rollout-batch-size` consecutive prompt groups (one rollout, unless a dynamic-sampling filter drops groups); returns all latents its steps touch |
| `ode_and_return_last` | No step filter (every step uses `--diffusion-sde-type`, which the DiffusionNFT recipes set to `ode`); return only the final clean `x0` |
| `stop_at_random_step` | DMD2 backward simulation: no step filter; stop at a random step `i` and return `x_i` plus its `x0` prediction |
| `stop_at_balanced_step` | DMD2 backward simulation: no step filter; cover `0..num_steps - 1` once per cycle of prompt groups in a shuffled order seeded by `--rollout-seed`, reducing FSDP lockstep padding |

DiffusionNFT picks the timesteps it trains on with a separate hook,
`--diffusion-nft-timestep-strategy-path`: `(args, num_steps, generator) -> list[int]`, built in
`drop_random_steps` (default) and `drop_final_steps` in `miles/ray/data_conversion_hub/nft.py`.

### `--diffusion-shape-strategy-path`

Draw the output shape of each prompt group during training: its resolution and, for a
video, its length. With no strategy set, training uses `--diffusion-height` /
`--diffusion-width` and `--diffusion-output-num-frames`. Built-in strategies live in
`miles/rollout/shape_strategy_hub.py`. The `weighted_*` ones draw from the buckets
below at random by their weights; the `balanced_*` ones take every bucket once per cycle
of prompt groups, in an order shuffled per cycle (seeded by `--rollout-seed`), so each is
trained equally often without the order lining up with the train layout (no weights).

| Strategy | Picks | Reads |
|---|---|---|
| `weighted_resolution` / `balanced_resolution` | a resolution; the length stays fixed | `--diffusion-resolution-buckets` |
| `weighted_num_frames` / `balanced_num_frames` | a length; the resolution stays fixed | `--diffusion-num-frames-buckets` |
| `weighted_product` / `balanced_product` | a resolution and a length: every resolution meets every length (`weighted_product` draws them independently) | both |
| `weighted_paired` / `balanced_paired` | the i-th resolution with the i-th length (`weighted_paired` by `--diffusion-resolution-weights`) | both, of equal length; a resolution or a length may come back in several pairs |
| `metadata_shape` | the `height` / `width` / `num_frames` a dataset row names in its `metadata`; a missing one keeps the run's | buckets, if given, only name per-bucket metrics |

```bash
--diffusion-shape-strategy-path miles.rollout.shape_strategy_hub.weighted_resolution \
--diffusion-resolution-buckets 512x512,672x384,384x672 \
--diffusion-resolution-weights 2,1,1    # optional; omit this line to draw buckets uniformly

# a video: three canvases crossed with 4, 5 and 8 s at 24 fps
--diffusion-shape-strategy-path miles.rollout.shape_strategy_hub.weighted_product \
--diffusion-resolution-buckets 768x1344,1344x768,768x768 \
--diffusion-num-frames-buckets 96,120,192 \
--diffusion-num-frames-weights 2,1,1    # optional; a shape's probability is its two weights' product
```

Resolution buckets use `height x width`. Each side must be a positive multiple of the
model family's `resolution_granularity` (`16` for `qwen_image`, `32` for `h3`). H3 names a
canvas by aspect ratio and short edge, so it also takes only a canvas one of its presets
renders: `672x1536` (21:9), `768x1344` (16:9), `768x1024` (4:3), `768x768` (1:1),
`1024x768` (3:4) and `1344x768` (9:16) at short edge 768 are the ones MiniMax verifies,
and any other warns. Frame-count buckets are checked by the family too (`h3`: 4 to 15 s
at 24 fps). A built-in strategy takes exactly the buckets it reads, each listed once (a
paired one each pair once), and a `balanced_*` one no weights; a bucket or a weight with
no strategy, or one the strategy does not read, fails at startup.

```python
def strategy(args, sample, seed) -> tuple[int, int] | tuple[int, int, int]:
    # Return (height, width), or (height, width, num_frames) to set the length too, for
    # every request in this prompt group; RolloutShape names the fields. One function can
    # trade the two off, e.g. let a square canvas run longer than a wide one.
    ...
```

The strategy receives the group's first `Sample` and can use `seed` for a reproducible
draw, or read the shape from `sample.metadata` if your data source puts one there. All
samples in the group share one shape so GRPO compares their rewards at the same size
and length. A custom strategy's draw is checked against the family before its request.
Periodic evaluation during training uses the fixed shape.

**Training requirements**

- The built-in combinations are `qwen_image` with Flow-GRPO, and `h3` with Flow-GRPO
  or DMD2. Drawing a canvas needs a model family with `supports_mixed_resolution = True`
  and a positive `resolution_granularity`; its `check_rollout_resolution` /
  `apply_rollout_resolution` say which canvases it accepts and how a request names one
  (height and width by default, `target` for H3). Drawing a length needs
  `supports_mixed_num_frames = True`; `check_rollout_num_frames` /
  `apply_rollout_num_frames` / `rendered_num_frames` say which lengths it accepts, how a
  request names one (`num_frames` by default, `target.duration_seconds` for H3) and how
  many frames the engine returns (H3 snaps up to 17n+5), which the rollout checks on
  decoded media. The class attribute `default_video_fps` declares the fps the engine renders at when
  the request names none, the default of `--video-fps`; it resolves once as
  `args.video_fps`, which the request sends and every generated video then carries as
  `Sample.video_fps` (a video with no fps fails there). A family whose engine pins its fps
  rejects any other `--video-fps` in `validate_args`, as H3 does for 24. A family with lengths alone keeps the run's canvas: its strategy
  returns `--diffusion-height` / `--diffusion-width`, as the `*_num_frames` built-ins do,
  and that canvas is then neither checked, written nor labeled; any other fails. A
  custom train-pair converter must provide `resolution` and `num_frames` on each pair
  (`miles.ray.data_conversion_hub.rollout_shape_labels`) and declare
  `@miles.ray.data_conversion_hub.labels_rollout_shape`; a Flow-GRPO one also
  provides per-stream `log_prob_rollout` (keyed like `log_prob_old`).
- Each training micro-batch must contain a single shape because Qwen-Image
  uses the first sample's grid for the whole batch. Choose `--micro-batch-size`
  (or `--micro-batch-size-sample` for tiled schedules) so it divides a prompt
  group's pairs/samples on each DP rank. DMD2 trains one pair per sample, so with
  `--n-samples-per-prompt 1` that means `--micro-batch-size 1` (H3 takes one sample
  per micro-batch anyway).
- A video's tokens, and so memory and step time, grow with its length.

**Metrics**

- `rollout/resolution/<HxW>_reward_mean` and `rollout/num_frames/<F>_reward_mean`
  report mean reward at each sampled size and length.
- `train/log_prob_mean_abs_diff_res_<HxW>` / `_frames_<F>` (Flow-GRPO) and
  `train/x0_mean_abs_diff_res_<HxW>` / `_frames_<F>` (DMD2) report how far the training
  forward is from the rollout's log-probability or x0 at each size and length listed in
  the buckets.

***

## Reward

Built-in scorers (`--rm-type pickscore` / `hps` / `ocr` / `custom_api` / `openai_api`) are documented in
[Rewards](rewards.md). `--custom-rm-path` replaces that dispatch entirely; `--custom-reward-post-process-path`
replaces the normalization that runs after scoring.

With `--use-output-store`, the rollout process does not read a training rollout's output. There,
`sample.generated_output` (and `sample.generated_audio`, when the engine returns audio) is a `StoredTensor`, and the
actors of a reward pool read it when they score it. A
`--custom-rm-path` function therefore scores through a pool, a built-in `*_rm` or its own `AsyncRewardActorPool`, and
does not read the tensor itself. Once a sample is scored its output is `None`; the first `--wandb-log-num-images`
scored samples of a rollout that logs media keep it as a tensor, so a rollout whose first groups a filter drops logs
fewer. Every hook that runs after scoring sees that.

### `--custom-rm-path`

```python
async def custom_rm(args, samples: list[Sample], **kwargs) -> list[float | dict[str, float]]:
    ...
```

Wired only through `batched_async_rm` — implement per-sample routing inside your
batched function if needed. Once set, `--rm-type` and `metadata.rm_type` are ignored: the
custom function is the whole dispatch (returning scalar floats, a dict selected by
`--reward-key`, or a dict containing `<stream_view_name>` entries on multi-view runs).

```bash
--custom-rm-path my_project.rewards.aesthetic_rm
```

`--custom-rm-args` is an opaque string passed through as `args.custom_rm_args` for the
custom RM to parse (requires `--custom-rm-path`).

Shipped custom RMs:

| Path | What |
|---|---|
| `miles.rollout.rm_hub.weighted_mixture_rm.weighted_mixture_rm` | Weighted sum of built-in rewards (`hps`, `pickscore`, `ocr`, `custom_api`, `openai_api`), weights from `--custom-rm-args "hps=0.7,pickscore=0.3"`; returns a dict per sample, train on it with `--reward-key weighted`. See [Rewards](rewards.md) § Combining rewards. |

HTTP / remote scoring: `--rm-type openai_api` / `custom_api` (configured by
`--openai-api-rm-config` / `--custom-api-rm-config`) call an external service; otherwise
implement a batched custom RM and read `args.rm_url` (or your own flags). Encode images
from `sample.generated_output` (see `generated_output_to_rgb_hwc_uint8_frames` in
`miles/utils/processing_utils.py`):

```python
import aiohttp
from miles.utils.types import Sample

async def api_rm(args, samples: list[Sample], **kwargs) -> list[float]:
    async with aiohttp.ClientSession() as session:
        rewards = []
        for sample in samples:
            payload = {"prompt": sample.prompt, "image_b64": "<your encoding>"}
            async with session.post(args.rm_url, json=payload) as resp:
                rewards.append((await resp.json())["score"])
        return rewards
```

```bash
--custom-rm-path my_project.rewards.api_rm \
--rm-url http://localhost:8000/score
```

With `--use-output-store` this function cannot read the output. Send it through `--custom-api-rm-config`, whose
`ApiRewardActor` reads it in the actor, or through your own `AsyncRewardActorPool(args=args, ...)`, whose actor class
declares `required_media` and implements `score_batch(outputs: list[GeneratedMedia], prompts)` (see
[Rewards](rewards.md) § 3).

### `--custom-reward-post-process-path`

Replace GRPO advantage normalization in
`RolloutManager._post_process_rewards`.

```python
def post_process(args, samples) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    # Returns (raw_rewards_by_stream_view, rewards_by_stream_view)
    ...
```

Default behavior: reshape to `(-1, n_samples_per_prompt)`, subtract mean
(`--globalize-reward-mean` for batch-level), optionally divide by std
(on by default — `--disable-grpo-std-normalization` turns it off; `--globalize-reward-std`
switches per-group std to batch-wide).

***

## Filtering

### `--dynamic-sampling-filter-path`

Per-group filter after scoring (DAPO-style). Stock:
`miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std`.

```python
def filter_function(args, samples: list[Sample], **kwargs):
    # return DynamicFilterOutput(keep=..., reason=...) or a bool
    ...
```

### `--buffer-filter-path`

Select samples when dequeuing from the rollout buffer. Default is `pop_first`
in `miles/rollout/data_source.py`. The stock diffusion rollout never calls
`add_samples`, so this only fires when a custom rollout refills the buffer.

```python
def buffer_filter(
    args, rollout_id: int | None, buffer: list[list[Sample]], num_samples: int
) -> list[list[Sample]]:
    ...
```

***

## Training

`--loss-type` picks the default expand path and selects each trainer group's hooks from the loss hub,
`miles.backends.fsdp_utils.loss_hub.LOSS_HOOKS`, keyed by `(loss_type, role)`. A group's hooks are
its prepare, its loss formula (the function `--custom-loss-function-path` names under `custom_loss`),
and optionally a train-input and a train-output hook:

| `--loss-type` | Expand pairs | Prepare | Loss formula | Train-input / train-output |
|---|---|---|---|---|
| `policy_loss` (default) | Flow-GRPO built-in | `prepare_flow_grpo_batch` | `flow_grpo_loss_formula` | – |
| `nft` | `data_conversion_hub.nft.expand_samples_to_train_pairs` | `loss_hub.nft.prepare_nft_batch` | `nft_loss_formula` | – |
| `sft_loss` | none; convert `sft_rollout.convert_samples_to_train_data` | `loss_hub.sft.prepare_sft_batch` | `sft_loss_formula` | – |
| `custom_loss` | your expand (or convert) | your prepare | your formula | yours |
| `dmd2`, actor | `data_conversion_hub.dmd2.expand_samples_to_train_pairs` | `loss_hub.dmd2.prepare_generator_batch` | `dmd2_loss_formula` | `select_scored_pairs` / – |
| `dmd2`, critic | (the actor's pairs) | `loss_hub.dmd2.prepare_critic_batch` | `critic_loss_formula` | – / `score_last_step_samples` |
| `art` | Flow-GRPO built-in | `prepare_flow_grpo_batch` | `art_loss_formula` | `attach_reward_guidance` / – |

`sft_loss` requires the convert and rollout-log paths, plus `--train-only` and a rollout function
that runs no engines (e.g. `miles.rollout.sft_rollout.generate_rollout`; see
`scripts/run_diffusion_sft_wan22.py`). `custom_loss` is the only loss type that reads the four hook
flags (`--custom-prepare-train-batch-path`, `--custom-loss-function-path`,
`--custom-train-input-postprocess-path`, `--custom-train-output-function-path`): any hook left unset
falls back to the Flow-GRPO built-in. `dmd2` also trains
a `critic` group before the actor on each rollout: it starts from `--critic-load` (default
`--teacher-load`), learns the student's samples with the SFT loss at `--critic-lr` (default `--lr`).
On its last step its prepare hook also asks for the teacher at the same noisy inputs, and its loss
formula keeps the critic's x0 from that step's forward, before the update, next to the teacher's; after
training its train-output hook hands them to the actor as `ctx.external_data["critic"]`. The actor trains on those samples only (its train-input hook):
it recomputes the student's x0 at the rollout's step and moves it along their difference.
Under `--dmd2-critic-scoring original` the last step is plain SFT and its prepare hook also returns the
scoring batch, at its own draw, as the teacher's stage and as the critic's actor-forward stage
(`PreparedBatches.teacher` / `.actor_forward`); the formula keeps the x0 of those two forwards instead.

`art` is DiffusionART ([arXiv:2610.12572](https://arxiv.org/abs/2610.12572), code `vanzll/DiffusionART`) on
Flow-GRPO's pairs. Its train-input hook gives each pair its prompt's reward guidance, the unit-RMS covariance
of the prompt's rewards and final x0, and deals the rank's samples round-robin to the optimizer steps. The
formula regresses the velocity toward `v_old` minus that guidance, weighted by sigma, and leaves out a pair
that has moved from `v_old` by `--diffusion-art-mask-threshold` while the update would push it further out. It
reads the raw rewards, so the advantage flags and `--diffusion-clip-range` do not apply; a rollout whose prompts
all have equal rewards (`train/art_guided_frac` 0) still takes its optimizer steps with a zero loss (momentum and
weight decay still act), where the reference skips it. `v_old` is the trainer's prediction before the rollout's first optimizer step (the
reference caches the rollout's own): its hooks ask (`LossHooks.recompute_old`) for the no-grad pass over the later
steps' pairs that `--diffusion-recompute-old-log-prob` runs for Flow-GRPO, and the formula stores it there. It
needs an `ode` rollout from the actor's weights with every step trained through `sde_window`, no KL term,
plain `--micro-batch-size` without a shape strategy, at most 2 optimizer steps per rollout, at least 2
samples per prompt split evenly over those steps, and the contiguous DP split with whole prompts per rank; it
does not run under `train_diffusion_async.py`. `--diffusion-art-reference-mse-beta` with `--ref-mode lora_base`
or `ref` adds the MSE to the reference model's velocity to every pair's loss, a masked pair's too, as the
reference's `reference_mse_beta` does. On multi-stream audio-video families (`ltx_av`, `h3` `t2va`), pass
`--stream-mode separate` to compute an independent `G_s(c)`, guidance check, and trust-region mask per supervised
stream (logged under `art_*_<stream>`), or `--stream-mode flatten` to concatenate supervised streams into one `joint`
view sharing a single scalar reward, a single `has_guidance` flag, and a single joint trust-region `masked` boolean
(so non-zero guidance on one modality trains the concatenated vector, and exceeding `--diffusion-art-mask-threshold`
masks both streams together).

DiT forward always stays in the FSDP actor; the loss hook only computes the
objective.

### `--custom-expand-samples-to-train-pairs-path`

```python
def expand_samples_to_train_pairs(args, samples, rewards, raw_rewards) -> dict:
    ...
```

Default for Flow-GRPO lives under `miles/ray/data_conversion_hub/flow_grpo.py`.

### `--custom-convert-samples-to-train-data-path`

Replace the entire `RolloutManager._convert_samples_to_train_data` (including
reward post-process + expand). Prefer the narrower expand hook unless you need
full control.

```python
def convert_samples_to_train_data(args, samples) -> dict:
    ...
```

### `--custom-prepare-train-batch-path`

```python
def prepare(ctx, batch, *, microbatch_id, optim_step_idx, pad_to_len=None) -> PreparedBatches:
    ...
```

Read only under `--loss-type custom_loss`; the other loss types take their prepare from the loss hub's table
above. Builds the micro-batch's stages from train pairs: `PreparedBatches(actor=...)` for the training forward alone,
plus `teacher=` and `actor_forward=` when the loss wants those forwards too. `microbatch_id` numbers the micro-batch within the rollout (training
counts from 0; the old-log-prob recompute of windows 1.. passes their training forwards' numbers) and
`optim_step_idx` is its optimizer step; the built-in hooks seed their noise from `microbatch_id`.
Each stage is a `PreparedBatch`; its `latents`, `timesteps` and `timesteps_for_model` are keyed by latent stream
name: `"visual"`, plus e.g. `"audio"` for joint audio-video models.

| stage | model | grad | the formula receives |
|---|---|---|---|
| `actor` | the actor (the EMA and reference forwards take this batch too) | yes | `prepared` (positional), `new_pred`, `old_pred`, `ref_pred` |
| `teacher` | the frozen teacher of `--teacher-load`, by `component_name`; its own CFG fields and `neg_cond` / `joint_cond` | no | `teacher_batch`, `teacher_pred` |
| `actor_forward` | the actor's model, a second no-grad forward | no | `actor_forward_batch`, `actor_forward_pred` |

The teacher and actor-forward stages run before the training forward. As the actor sends a stage to its model it
casts that batch's latents, `timesteps_for_model` and conds to the family's boundary dtypes (`input_dtype_policy`,
resolved once per run); the batch's own fields stay as rollout handed them, which is what the formulas read.

### `--custom-loss-function-path`

```python
def loss_formula(
    ctx, batch, prepared, *, new_pred, old_pred, ref_pred, teacher_pred, teacher_batch, actor_forward_pred,
    actor_forward_batch, metrics, optim_step_idx, train_output_inputs, **kwargs
):
    ...
```

Read only under `--loss-type custom_loss`. `optim_step_idx` is the micro-batch's optimizer step within the rollout;
`train_output_inputs` is the list the formula may fill for the train-output hook, empty at the start of each train
call. `new_pred`, `old_pred` and `ref_pred` are keyed by the same stream
names as `prepared.latents`. `old_pred` (the EMA forward) is `None` for a custom formula, since the trunk runs it
only under `--loss-type nft`; `ref_pred` is `None` with `--ref-mode none`. `teacher_pred` is the frozen teacher's
no-grad prediction on `teacher_batch`, the stage the prepare hook returned as `PreparedBatches.teacher`, run before
the training forward; `actor_forward_pred` is the actor's no-grad prediction on `actor_forward_batch`
(`PreparedBatches.actor_forward`). A stage the hook did not return arrives as `None` for both its pred and its batch.

### `--custom-train-input-postprocess-path`

```python
def train_input(ctx, train_pairs) -> list:
    ...
```

Read only under `--loss-type custom_loss`. Preprocesses this rank's train pairs, the rollout output after
conversion, before they are split into
micro-batches and optimizer steps. It may filter, reorder or rewrite them, and returns the pairs to
train on. `ctx` is the context the prepare, loss and train-output hooks get, so earlier trainer
groups' outputs are already in `ctx.external_data`. The micro-batch schedule, the training forwards
and the train-output hook see the returned pairs.

### `--custom-train-output-function-path`

```python
def train_output(ctx, train_pairs, train_output_inputs) -> Any:
    ...
```

Read only under `--loss-type custom_loss`. Runs without grad after this trainer group's train steps on a
rollout, with the list the loss formula filled. Every trainer group that
trains later on the same rollout reads the return value of its paired rank (same rank, same
train pairs) as `ctx.external_data[<role>]`.

### `--sde-step-backend-path`

**Class** implementing `SdeStepBackend`. Auto-selected from
`--diffusion-sde-type` (`sde` → `FlowSdeStepBackend`, `cps` →
`CpsSdeStepBackend`; an `ode` stream gets none) unless overridden. One backend per scored latent stream, in
`ctx.sde_backends[stream_name]`. See
[SDE step backend](../advanced/sde-backend.md).

***

## Logging

```python
def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    ...

def log_eval_rollout_data(rollout_id, args, data, extra_metrics) -> bool:
    ...
```

Return a truthy value to skip the default logging; falsy layers on top.

***

## Model family

### `--hf-checkpoint` / `--diffusion-model-family` / `--diffusion-task` / `--train-pipeline-config-path`

`--hf-checkpoint` names the diffusers pipeline for train + rollout. Family is
resolved from the checkpoint name unless you pass `--diffusion-model-family`
(e.g. `sd3`). The longest matching name pattern wins, so `Qwen/Qwen-Image-2.1`
resolves to `qwen_image21`. `--diffusion-task` (e.g. `t2i`) must be one of the
`tasks` that family's `TrainPipelineConfig` declares. For an unregistered family, pass
`--train-pipeline-config-path` to a `TrainPipelineConfig` subclass instead.

### `--model-backend-path`

**Class** for loading components / FSDP. Default comes from the
family config (usually a `DiffusersModelBackend`).

`DiffusersModelBackend` lets every rank read its own shards of a component from the checkpoint's safetensors
files (`safetensors_files`). A subclass whose `load_component` loads other weights overrides `safetensors_files`
too, naming the files that hold what it loads or `None` for "rank 0 loads and broadcasts". A backend that names
files gives every tensor its final dtype when `load_component` builds without weights (`materialize_weights=False`):
the file values are cast into those dtypes, and no rank loads a model the others could copy them from. Files that
exist but do not hold the model's state dict, or that only some ranks see, are an error, not a fallback; a file may
hold tensors the model does not have.

***

## Worked example

Custom reward + post-process on top of the stock SD3 Flow-GRPO recipe:

```bash
python3 scripts/run_diffusion_grpo_sd3_ocr_sglang.py \
  --cuda-visible-devices 6,7 \
  --extra-args "--custom-rm-path my_project.rewards.api_rm --rm-url http://localhost:8000/score --custom-reward-post-process-path my_project.rewards.normalize"
```

(`--extra-args` is spliced verbatim into a `bash -c` command line, so keep it on one line; you can also splice the
flags into a forked recipe.)

***

## Pairs well with

- [Rewards](rewards.md) — built-in PickScore / HPS / OCR and prompt JSONL.
- [SDE step backend](../advanced/sde-backend.md) — step strategies and SDE kernels.
- [LoRA weight sync](../advanced/lora.md) — IPC merge path used by most recipes.
- [SD3 model guide](../models/sd3/sd3.md) — end-to-end recipe flags.
