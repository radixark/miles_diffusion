---
title: Rewards
description: Built-in reward models (PickScore, HPS, HPSv3, GenEval, OCR, CLAP, DOVER, API rewards), rm_hub dispatch, and prompt data format.
---
Miles-diffusion scores generated images (or video frames, or the soundtrack) after each rollout
microgroup. Reward computation lives in `miles/rollout/rm_hub/` and is invoked
from `sglang_diffusion_rollout.generate_and_rm_microgroup`.

For `--custom-rm-path`, `--custom-reward-post-process-path`, and other
`--*-path` hooks, see [Customization](customization.md).

## 1. At a glance

| Stage | Flag | Role |
|---|---|---|
| Reward type | `--rm-type` | Selects a built-in scorer (`pickscore`, `hps`, `hpsv3`, `geneval`, `ocr`, `clap`, `dover`, `audiobox`, `videoalign`, `desync`, `imagebind`, `openai_api`, `custom_api`), a real-weighted linear combination (`0.6*pickscore+0.4*clap`, `1.0*pickscore+0.0*hps`, `1.0*pickscore-0.2*ocr`), per-view mappings (`visual=pickscore,audio=clap`) under `--stream-mode separate`, or `none` for a constant 0 when no active scorer reads media (which skips decoding training rollouts); ignored when `--custom-rm-path` is set |
| API reward config | `--openai-api-rm-config`, `--custom-api-rm-config` | YAML file or inline `base64:<payload>` for the two API rewards |
| Per-sample override | `metadata.rm_type` in JSONL | Overrides `--rm-type` for that sample |
| Custom reward / norm | see [Customization](customization.md) | `--custom-rm-path`, `--custom-reward-post-process-path` |

## 2. Built-in reward models

### PickScore (`--rm-type pickscore`)

Implementation: `miles/rollout/rm_hub/pickscore.py`.

PickScore scores text–image alignment using a CLIP model pair:

- Processor: `--pickscore-processor-path` (e.g.
  `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`)
- Model: `--pickscore-model-path` (e.g. `yuvalkirstain/PickScore_v1`)

Scoring formula:

```
score = exp(logit_scale) * dot(text_emb, image_emb) / 26.0
```

The `/ 26.0` scaling maps raw PickScore logits (~0–26) to roughly 0–1.

PickScore runs as a **Ray actor pool** (`PickScoreRewardActor`) with round-robin
batching. For video outputs, frames are uniformly sampled
(`--pickscore-num-frames`) and scores are averaged.

| Flag | Default | Description |
|---|---|---|
| `--pickscore-num-workers` | 1 | Ray actor count |
| `--pickscore-num-gpus-per-worker` | 1.0 | GPU per worker (non-colocate) |
| `--pickscore-batch-size` | 8 | Batch size per actor |
| `--pickscore-processor-path` | — | Required for pickscore |
| `--pickscore-model-path` | — | Required for pickscore |
| `--pickscore-num-frames` | None | Evenly spaced video frames scored per sample (None = every frame) |
| `--pickscore-reward-colocate` | False | Seat the `--pickscore-num-workers` actors on rollout GPUs, one per placement-group bundle (requires `--colocate`) |

Example from `scripts/run_diffusion_nft_sd3_pickscore.py`:

```bash
--rm-type pickscore \
--pickscore-num-workers 1 \
--pickscore-num-gpus-per-worker 1.0 \
--pickscore-batch-size 8 \
--pickscore-processor-path laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
--pickscore-model-path yuvalkirstain/PickScore_v1
```

### HPS (`--rm-type hps`)

Implementation: `miles/rollout/rm_hub/hps.py`.

HPSv2 scores text–image alignment using a preference-tuned CLIP model:

- Model: `ViT-H-14`
- Version: `--hps-version` (`v2.0` or `v2.1`)
- Checkpoint: `--hps-checkpoint-path` (optional; defaults to `xswu/HPSv2`)

Scoring formula:

```
score = diagonal(image_features @ text_features.T)
```

The diagonal pairs each image with its corresponding prompt in the batch.

HPS runs as a **Ray actor pool** (`HPSRewardActor`) with round-robin batching.
It currently accepts image outputs only (`generated_output` with one frame).
Use a custom RM when defining video frame aggregation semantics.

| Flag | Default | Description |
|---|---|---|
| `--hps-num-workers` | 1 | Ray actor count |
| `--hps-num-gpus-per-worker` | 1.0 | GPU per worker (non-colocate) |
| `--hps-batch-size` | 8 | Batch size per actor |
| `--hps-version` | `v2.1` | `v2.0` or `v2.1` checkpoint |
| `--hps-checkpoint-path` | None | Local checkpoint; unset downloads from `xswu/HPSv2` |
| `--hps-reward-colocate` | False | Seat the `--hps-num-workers` actors on rollout GPUs, one per placement-group bundle (requires `--colocate`) |

Example from `scripts/run_diffusion_grpo_sd3_hps_sglang.py`:

```bash
--rm-type hps \
--hps-num-workers 1 \
--hps-batch-size 8 \
--hps-version v2.1 \
--hps-reward-colocate
```

### HPSv3 (`--rm-type hpsv3`)

Implementation: `miles/rollout/rm_hub/hpsv3.py`.

[HPSv3](https://github.com/MizzenAI/HPSv3) scores human preference with a fine-tuned Qwen2-VL:

- Model: Qwen2-VL-7B-Instruct plus an MLP head on the hidden state of a `<|Reward|>` token that ends a fixed rubric prompt
- Checkpoint: `--hpsv3-checkpoint-path` (optional; defaults to `HPSv3.safetensors` from `MizzenAI/HPSv3`)
- Config, tokenizer and processor: `Qwen/Qwen2-VL-7B-Instruct` (its weights are not loaded)

Scoring formula:

```
(mu, sigma) = rm_head(hidden_state[<|Reward|>]);  score = mu
```

μ is unbounded, roughly −10 to +16 on SD3.5-medium rollouts. Images are resized to ~256 visual
tokens. `tests/fast-gpu/test_hpsv3_alignment.py` checks the scores against the official package.
For video outputs, frames are uniformly sampled (`--hpsv3-num-frames`) and aggregated per clip by
`--hpsv3-score-type` (`mean` by default, or `art-paper-style` to cap at 15.0 and average the top 30% frames).

| Flag | Default | Description |
|---|---|---|
| `--hpsv3-num-workers` | 1 | Ray actor count |
| `--hpsv3-num-gpus-per-worker` | 1.0 | GPU per worker (non-colocate) |
| `--hpsv3-batch-size` | 8 | Batch size per actor call |
| `--hpsv3-checkpoint-path` | None | Local `HPSv3.safetensors`; unset downloads from `MizzenAI/HPSv3` |
| `--hpsv3-num-frames` | None | Evenly spaced video frames scored per sample (None = every frame) |
| `--hpsv3-score-type` | mean | `mean` (average all scored frames) or `art-paper-style` (cap at 15.0, then average top 30% frames) |
| `--hpsv3-prompt-metadata-key` | None | Optional key in each sample's metadata dict holding the visual prompt for HPSv3; unset uses `sample.prompt` |
| `--hpsv3-reward-colocate` | False | Seat the `--hpsv3-num-workers` actors on rollout GPUs, one per placement-group bundle (requires `--colocate`) |

Example from `scripts/run_diffusion_grpo_sd3_hpsv3_sglang.py`:

```bash
--rm-type hpsv3 \
--hpsv3-num-workers 1 \
--hpsv3-batch-size 8 \
--hpsv3-reward-colocate
```

### GenEval (`--rm-type geneval`)

Implementation: `miles/rollout/rm_hub/geneval.py`.

[GenEval](https://github.com/djghosh13/geneval) checks the objects, counts, colours and positions a prompt asks for:

- Detector: Mask2Former (Swin-S, COCO instances). The official mmdet checkpoint is loaded into transformers' Mask2Former,
  so neither mmdet nor mmcv is needed
- Colours: `openai/clip-vit-large-patch14` zero-shot over ten colours, on each object cut out on a grey background

The expected objects come from the prompt row's metadata, in the format of GenEval's own prompt files; the prompt text is
not read:

```json
{"input": "a photo of a pink dining table", "metadata": {"tag": "colors", "include": [{"class": "dining table", "count": 1, "color": "pink"}]}}
{"input": "a photo of a bus below a cat", "metadata": {"tag": "position", "include": [{"class": "cat", "count": 1}, {"class": "bus", "count": 1, "position": ["below", 0]}]}}
```

`class` is one of GenEval's 80 names (COCO's, with `computer mouse`, `tv remote` and `computer keyboard`), and
`position` gives the relation (`left of`, `right of`, `above`, `below`) and the index of the clause it is measured
from. The tag `counting` raises the detection threshold from 0.3 to 0.9. A row without `tag` and `include`, or with a
clause GenEval cannot check, is an error; `exclude` clauses are ignored, as in Flow-GRPO's reward.

The reward is the partial score Flow-GRPO trains on: the mean over the asked counts, colours and positions, where a
count or colour scores `1 − |expected − found| / expected`. It is 1 when everything matches; a count of more than twice
the asked number scores below 0. `tests/fast-gpu/test_geneval_alignment.py` checks detections and rewards against the
official code.

Three things follow GenEval's own evaluation rather than Flow-GRPO's client and
[reward server](https://github.com/yifan123/reward-server), so an image's reward can differ from theirs: the detector
gets its channels in the order it was trained with, CLIP runs its own QuickGELU activation, and images are not
compressed to JPEG first. JPEG alone changed the reward of 11 of 100 SD3.5 images, and their mean by less than 0.01.

GenEval says nothing about how an image looks: trained on it alone, a model can drift to plain objects on flat
backgrounds. Combine it with a quality reward (see [Combining rewards](#combining-rewards)).

| Flag | Default | Description |
|---|---|---|
| `--geneval-num-workers` | 1 | Ray actor count |
| `--geneval-num-gpus-per-worker` | 1.0 | GPU per worker (non-colocate) |
| `--geneval-batch-size` | 8 | Batch size per actor call |
| `--geneval-checkpoint-path` | None | Local copy of the mmdet `.pth`; unset downloads it from `download.openmmlab.com` |
| `--geneval-reward-colocate` | False | Seat the `--geneval-num-workers` actors on rollout GPUs, one per placement-group bundle (requires `--colocate`) |

Example from `scripts/run_diffusion_grpo_sd3_geneval_pickscore_sglang.py`:

```bash
--custom-rm-path miles.rollout.rm_hub.weighted_mixture_rm.weighted_mixture_rm \
--custom-rm-args geneval=1,pickscore=20 --reward-key weighted \
--geneval-num-workers 1 \
--geneval-batch-size 8 \
--geneval-reward-colocate
```

### CLAP (`--rm-type clap`)

Implementation: `miles/rollout/rm_hub/clap.py`.

[CLAP](https://github.com/LAION-AI/CLAP) scores how well a rollout's **soundtrack** matches its prompt, for
models that return a waveform with the video (LTX audio-video, MiniMax H3 t2va). The other built-in rewards
only see frames; mixed with one of them (see [Combining rewards](#combining-rewards)) it gives the audio
stream a reward of its own.

- Model: `--clap-model-path`, a transformers `ClapModel` checkpoint (default `laion/larger_clap_general`)

Scoring formula:

```
score = cos(text_emb, audio_emb)        # in [-1, 1]
```

The waveform is averaged to mono and resampled to the model's 48 kHz. A clip longer than the model's 10 s
window is scored on evenly spaced windows that cover it, averaged; CLAP's own handling of a long clip is a
random crop, which would make a sample's reward change from call to call. The prompt is cut at 77 tokens,
the length CLAP's text tower was trained with. A sample without a waveform is an error (its pool requires `audio`), so the reward
cannot be used with a model that returns no audio. `tests/fast-gpu/test_clap_scorer.py` runs the real checkpoints.

| Flag | Default | Description |
|---|---|---|
| `--clap-num-workers` | 1 | Ray actor count |
| `--clap-num-gpus-per-worker` | 1.0 | GPU per worker (non-colocate) |
| `--clap-batch-size` | 8 | Batch size per actor call |
| `--clap-model-path` | `laion/larger_clap_general` | Hugging Face repo or local path of the CLAP checkpoint |
| `--clap-prompt-metadata-key` | None | Optional key in each sample's metadata dict holding the audio prompt for CLAP; unset uses `sample.prompt` |
| `--clap-reward-colocate` | False | Seat the `--clap-num-workers` actors on rollout GPUs, one per placement-group bundle (requires `--colocate`) |

Example, PickScore on the frames plus CLAP on the soundtrack:

```bash
--custom-rm-path miles.rollout.rm_hub.weighted_mixture_rm.weighted_mixture_rm \
--custom-rm-args "pickscore=1.0,clap=1.0" --reward-key weighted
```

### AudioBox Aesthetics (`--rm-type audiobox`)

Implementation: `miles/rollout/rm_hub/audiobox.py`, with the model vendored under
`miles/rollout/rm_hub/_audiobox/`.

[Meta's Audiobox-Aesthetics](https://arxiv.org/abs/2502.05139) scores the **audio track** of a joint
audio-video generation (LTX-2.3 `ltx_av`, MiniMax H3 `t2va`) on four perceptual axes:

- `pq` Production Quality — acoustic fidelity / clarity
- `pc` Production Complexity — how involved the content is
- `ce` Content Enjoyment — how pleasant the content is
- `cu` Content Usefulness — how useful the content is

- Checkpoint: `--audiobox-checkpoint-path` (optional; defaults to `facebook/audiobox-aesthetics`)
- Model: a WavLM encoder plus one 5-layer MLP head per axis, running in fp32

Scoring: the predictor resamples the `[C, L]` waveform to 16 kHz mono, windows it into 10 s chunks
(a short clip is one chunk), averages the per-chunk scores, and de-normalises each head with the mean/std
shipped in the checkpoint. The raw scores land near the 1–10 human scale.

It returns one float per sample: `--audiobox-score-type` selects a single axis (`pq` by default) or
`art-paper-style` (`(CE + CU + PQ - PC) / 40`) that GRPO trains on, and the same score is logged as
`rollout/reward/raw_mean` and, on eval, `eval/<dataset>`.

AudioBox is **no-reference**: it scores the audio itself, not its alignment to the prompt. Its actor pool
requires `audio`, so it only works for recipes whose rollout returns the soundtrack (LTX-2.3 `ltx_av`,
H3 `t2va`); a silent rollout is an error.

| Flag | Default | Description |
|---|---|---|
| `--audiobox-num-workers` | 1 | Ray actor count |
| `--audiobox-num-gpus-per-worker` | 1.0 | GPU per worker (non-colocate) |
| `--audiobox-batch-size` | 8 | Samples scored per actor call |
| `--audiobox-checkpoint-path` | None | `facebook/audiobox-aesthetics` repo id or local dir |
| `--audiobox-reward-colocate` | False | Seat the `--audiobox-num-workers` actors on rollout GPUs, one per placement-group bundle (requires `--colocate`) |
| `--audiobox-score-type` | pq | `pq` / `pc` / `ce` / `cu` / `art-paper-style` (`(CE + CU + PQ - PC) / 40`) |

Example from `scripts/run_diffusion_grpo_ltx23_av_audiobox_8gpu.py` (LTX-2.3 AV, trained on PQ):

```bash
--rm-type audiobox --audiobox-score-type pq \
--audiobox-checkpoint-path /path/to/audiobox-aesthetics \
--audiobox-batch-size 8 --audiobox-reward-colocate
```

### DeSync (`--rm-type desync`)

Implementation: `miles/rollout/rm_hub/desync.py`, with the model vendored under
`miles/rollout/rm_hub/_synchformer/`.

DeSync is the audio-video synchronization metric of [av-benchmark](https://github.com/hkchengrex/av-benchmark):
[Synchformer](https://github.com/v-iashin/Synchformer) classifies the offset between the soundtrack and the
picture of a joint audio-video generation (LTX-2.3 `ltx_av`, MiniMax H3 `t2va`) on a grid from −2 s to +2 s in
0.2 s steps, and DeSync is the mean |offset| in seconds.

- Checkpoint: `--desync-checkpoint-path` (optional; defaults to `ext_weights/synchformer_state_dict.pth` from
  `hkchengrex/MMAudio`). The weights and the vendored Motionformer files are CC BY-NC 4.0 (non-commercial); see
  `_synchformer/NOTICE`.
- Model: Synchformer (AudioSet), running in fp32

Scoring: the video is resampled to 25 fps as ffmpeg's `fps=25` filter does, resized to 224 and center-cropped;
the waveform is resampled to 16 kHz mono and turned into log-mel segments. Both streams are cut into 0.32 s
segments, and Synchformer reads 14 of them (4.8 s) at a time. The clip is covered by evenly spaced 4.8 s windows
and their |offset| is averaged; up to 9.6 s these are av-benchmark's first and last 4.8 s, so the score equals its
DeSync. The reward is controlled by `--desync-score-type`: `neg-offset` (default, −DeSync in [−2, 0]) or `art-paper-style`
(`1 / (1 + DeSync)` in (0, 1]), higher is better.

DeSync needs `visual`, `audio`, the video's frame rate (the family's, or `--video-fps`) and a clip of
at least 4.8 s, i.e. at least 116 frames at 24 fps. The LTX-2.3 recipe (57 frames, 2.4 s) and the H3 GRPO recipe
(107 rendered frames, 4.46 s) are too short for it; a shorter clip is an error. It does not read the prompt.

| Flag | Default | Description |
|---|---|---|
| `--desync-num-workers` | 1 | Ray actor count |
| `--desync-num-gpus-per-worker` | 1.0 | GPU per worker (non-colocate) |
| `--desync-batch-size` | 8 | Samples scored per actor call |
| `--desync-checkpoint-path` | None | Local `synchformer_state_dict.pth` |
| `--desync-score-type` | neg-offset | `neg-offset` (`-DeSync`) or `art-paper-style` (`1 / (1 + DeSync)`) |
| `--desync-reward-colocate` | False | Seat the `--desync-num-workers` actors on rollout GPUs, one per placement-group bundle (requires `--colocate`) |

### ImageBind (`--rm-type imagebind`)

Implementation: `miles/rollout/rm_hub/imagebind.py`, on the `imagebind` package from the fork av-benchmark uses
(`hkchengrex/ImageBind`), which the Docker image installs.

The reward is the cosine similarity between [ImageBind](https://github.com/facebookresearch/ImageBind)'s embedding
of the video and its embedding of the audio of a joint audio-video generation (LTX-2.3 `ltx_av`, MiniMax H3 `t2va`).
It uses ImageBind's own preprocessing, so it is not [av-benchmark](https://github.com/hkchengrex/av-benchmark)'s
IB-score, which samples the video at 0.5 fps and needs at least 4 s; this one scores any length.

- Checkpoint: `--imagebind-checkpoint-path` (optional; defaults to the official `imagebind_huge.pth`).
  ImageBind's code and weights are licensed CC BY-NC-SA 4.0 (non-commercial).
- Model: ImageBind-Huge, running in fp32

Scoring follows the official ImageBind loaders, with the rollout's tensors in place of decoded files: the video is
cut into five evenly spaced 2 s clips, two frames each, scaled to a 224 short side and taken as three spatial crops;
the waveform is resampled to 16 kHz and cut into three 2 s clips of 128-bin log-mel filterbanks. Each embedding is
the mean over its clips. The reward is the cosine, in [−1, 1].

ImageBind needs `visual`, `audio` and the video's frame rate (the family's, or `--video-fps`). It
does not read the prompt.

| Flag | Default | Description |
|---|---|---|
| `--imagebind-num-workers` | 1 | Ray actor count |
| `--imagebind-num-gpus-per-worker` | 1.0 | GPU per worker (non-colocate) |
| `--imagebind-batch-size` | 8 | Samples embedded per actor call |
| `--imagebind-checkpoint-path` | None | Local `imagebind_huge.pth` |
| `--imagebind-reward-colocate` | False | Seat the `--imagebind-num-workers` actors on rollout GPUs, one per placement-group bundle (requires `--colocate`) |

### DOVER (`--rm-type dover`)

Implementation: `miles/rollout/rm_hub/dover.py`.

[DOVER](https://github.com/VQAssessment/DOVER) scores video quality through technical
and aesthetic branches, independently of the generation prompt:

- Model: DOVER (original checkpoint)
- Score: `--dover-score-type` (`overall`, `aesthetic`, or `technical`)
- Checkpoint: `--dover-checkpoint-path` (optional; defaults to `teowu/DOVER/DOVER.pth`; DOVER++ loads the same way)

Scoring formula:

```
t = (technical_raw - 0.1107) / 0.07355
a = (aesthetic_raw + 0.08285) / 0.03774
score = sigmoid(0.6104 * t + 0.3896 * a)
```

This is the official overall calibration. The individual scores are `sigmoid(t)`
and `sigmoid(a)`; all scores are in [0, 1], with higher values indicating better quality.

DOVER runs as a **Ray actor pool** (`DOVERRewardActor`) with round-robin batching.
Each video produces three 32-frame technical clips and one 32-frame aesthetic clip.
Sampling restarts from `--seed` for each video, independently of batch order.
The Docker image includes DOVER; for an existing environment, use the pinned install
command in `docker/Dockerfile` after updating `requirements.txt`.
DOVER's code is under the S-Lab License 1.0 (non-commercial; commercial use needs the
authors' permission), while the `teowu/DOVER` weights' model card says MIT. Whoever uses
this reward is responsible for complying with both.

| Flag | Default | Description |
|---|---|---|
| `--dover-num-workers` | 1 | Ray actor count |
| `--dover-num-gpus-per-worker` | 1.0 | GPU per worker (non-colocate) |
| `--dover-batch-size` | 1 | Videos per actor batch |
| `--dover-score-type` | `overall` | `overall`, `aesthetic`, or `technical` score |
| `--dover-checkpoint-path` | None | Local DOVER or DOVER++ checkpoint; unset downloads `teowu/DOVER/DOVER.pth` |
| `--dover-reward-colocate` | False | One worker per rollout GPU (requires `--colocate`) |

Example:

```bash
--rm-type dover \
--dover-num-workers 1 \
--dover-batch-size 1 \
--dover-score-type overall \
--dover-reward-colocate
```

### VideoAlign (`--rm-type videoalign`)

Implementation: `miles/rollout/rm_hub/videoalign.py`.

[VideoAlign](https://github.com/KwaiVGI/VideoAlign) (VideoReward) scores a generated video against its prompt with
Qwen2-VL-2B-Instruct fine-tuned as a preference model, on three heads:

- `vq` Visual Quality — static quality of the frames
- `mq` Motion Quality — stability and naturalness of the motion
- `ta` Text Alignment — how well the video matches the prompt

- Checkpoint: `--videoalign-checkpoint-path` (optional; defaults to `KwaiVGI/VideoReward`'s `model.pth`)
- Model: Qwen2-VL-2B-Instruct (`--videoalign-model-path`) plus a linear head read at three reward tokens, in bf16

Scoring follows the official inference: frames at 2 fps of the video (at least 4), each resized to at most 200704
pixels, a fixed rubric containing the prompt, and each head normalized with the checkpoint's mean and std. The 2 fps
are counted on the fps the model renders at: the family's (LTX 24, Wan2.2 16, H3 24) unless `--video-fps` overrides it. It returns
one float per sample: `--videoalign-score-type` selects a head, `overall` (their sum, the default), or
`art-paper-style` (`0.5 * VQ + 0.5 * TA`), which GRPO trains on.

| Flag | Default | Description |
|---|---|---|
| `--videoalign-num-workers` | 1 | Ray actor count |
| `--videoalign-num-gpus-per-worker` | 1.0 | GPU per worker (non-colocate) |
| `--videoalign-batch-size` | 4 | Videos scored per actor call |
| `--videoalign-checkpoint-path` | None | Local VideoReward `model.pth` |
| `--videoalign-model-path` | `Qwen/Qwen2-VL-2B-Instruct` | Base model config and processor, repo id or local dir |
| `--videoalign-reward-colocate` | False | Seat the `--videoalign-num-workers` actors on rollout GPUs, one per placement-group bundle (requires `--colocate`) |
| `--videoalign-score-type` | overall | `overall` / `vq` / `mq` / `ta` / `art-paper-style` (`0.5 * VQ + 0.5 * TA`) |
| `--videoalign-prompt-metadata-key` | None | Optional key in each sample's metadata dict holding the visual prompt for VideoAlign; unset uses `sample.prompt` |

Example (MiniMax H3 t2va, trained on text alignment):

```bash
--rm-type videoalign --videoalign-score-type ta --videoalign-reward-colocate
```

### Reward placement

Every GPU reward pool is placed one of two ways:

- `--<rm>-reward-colocate`: every worker takes one **slot** on a rollout placement-group bundle,
  sharing that GPU with the train actor and the rollout engine. Colocated pools share one slot ledger, so `hps` and `pickscore` can both colocate without
  overlapping; more workers than bundles is rejected at parse time. Requires `--colocate`.
- Otherwise the pool is **standalone**: default-scheduled at `--<rm>-num-gpus-per-worker`,
  which only lands on GPUs outside every placement group (placement groups reserve their
  GPUs, so Ray never packs these onto rollout GPUs).

`RolloutManager` seats the colocated pools before the first rollout; standalone pools are
built on first use.

### Combining rewards

`--custom-rm-path` receives `(args, samples)` and can call the built-in scorers
directly; `--custom-rm-args` is an opaque string the framework hands to that function
through `args`, so the function owns its own config grammar. The shipped example
`miles/rollout/rm_hub/weighted_mixture_rm.py` reads `name=weight,name=weight`, with names
from `hps`, `hpsv3`, `geneval`, `pickscore`, `ocr`, `clap`, `dover`, `audiobox`, `videoalign`, `desync`, `imagebind`, `custom_api`, `openai_api`:

```bash
--custom-rm-path miles.rollout.rm_hub.weighted_mixture_rm.weighted_mixture_rm \
--custom-rm-args "hps=0.7,pickscore=0.3" --reward-key weighted \
--pickscore-processor-path laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
--pickscore-model-path yuvalkirstain/PickScore_v1 \
--hps-reward-colocate --pickscore-reward-colocate   # each reward keeps its own placement flags
```

The example returns a dict per sample (`{"hps": ..., "pickscore": ..., "weighted": ...}`).
`--reward-key` picks the entry GRPO trains on, and every entry of a dict reward gets its own
`rollout/reward/<name>_mean` panel, so the components stay visible while the sum is optimized.

Weights apply to raw scores (HPSv2.1 ≈ 0.25–0.35, HPSv3 μ unbounded and roughly −10 to +16,
PickScore/26 ≈ 0.8–0.9, GenEval ≤ 1 and below 0 for many extra objects, OCR and DOVER ∈ [0, 1], CLAP cosine ∈ [−1, 1], AudioBox Aesthetics on the human 1–10 scale, VideoAlign normalized heads around 0 (overall their sum), DeSync ∈ [−2, 0], ImageBind cosine ∈ [−1, 1],
default OpenAI API rubric ∈ [0, 4]), so pick them with the
scales in mind. A zero weight keeps a reward as a monitor only, e.g.
`--custom-rm-args "hpsv3=1.0,hps=0,pickscore=0" --reward-key hpsv3` trains on HPSv3 and plots the
other two to catch reward hacking. Colocated pools share one slot ledger, so several rewards
can colocate without overlapping. Rewards receive each sample's `GeneratedMedia` (see § 3), and every reward actor
quantises its `visual` to uint8 on its own terms; CLAP and AudioBox score its `audio` instead, and DeSync and ImageBind score both.

A shipped recipe uses it: `scripts/run_diffusion_grpo_sd3_ocr_pickscore_sglang.py` trains SD3.5 on
0.8 OCR + 0.2 PickScore with `--rollout-shuffle`; see [SD3](../models/sd3/sd3.md) § 5.4 for the
recipe and numbers and § 9 for the curves. `scripts/run_diffusion_grpo_sd3_geneval_pickscore_sglang.py` trains on
GenEval + 20 × PickScore. Shuffling matters more than usual there: with 8 prompts per rollout one hard
batch moves the per-rollout mean visibly.

### OCR (`--rm-type ocr`)

Implementation: `miles/rollout/rm_hub/ocr.py`.

OCR reward compares PaddleOCR output against target text embedded in the
prompt. The target is the string between the first pair of double quotes.
Simplified scoring:

```python
target = prompt.split('"')[1]
reward = 1 - levenshtein_distance(recognized, target) / len(target)
```

The implementation also lowercases both sides, strips spaces, treats a
substring hit as perfect (`dist=0`), and caps `dist` at `len(target)` — see
`miles/rollout/rm_hub/ocr.py`.

OCR runs on **CPU** Ray actors (`--ocr-num-workers`, default 4). Used by the
SD3 Flow-GRPO OCR and OCR & PickScore recipes, the three Krea-2 DiffusionNFT recipes, and the
smoke mode of the SD3 DiffusionNFT recipe.

### API rewards (`--rm-type openai_api` / `custom_api`)

Implementation: `miles/rollout/rm_hub/openai_api.py` and `miles/rollout/rm_hub/api.py`.

Each sample is one HTTP request, sent by a single zero-GPU Ray actor that runs up to
`max_concurrency` (default 8) requests at once. The config is a YAML file or inline
`base64:<payload>` with `actor_class`, `actor_kwargs`, and `max_concurrency`; a flat mapping is
taken as the `actor_kwargs` of the default actor.

| `--rm-type` | Config flag | Actor |
|---|---|---|
| `openai_api` | `--openai-api-rm-config` | `OpenAIImageRewardActor` (or a subclass) |
| `custom_api` | `--custom-api-rm-config` | Any `ApiRewardActor` subclass implementing `build_request` / `send_request` / `parse_response`; defaults to `OpenAIImageRewardActor` |

`OpenAIImageRewardActor` sends the generation prompt and the image (PNG data URL) to an
OpenAI-compatible Chat Completions endpoint, with the config `prompt` as the system rubric, and asks
for a JSON `score`. Its kwargs are `model` and `api_key_env` (required), `base_url`, `prompt` or
`prompt_path` (resolved relative to the config file, not allowed in an inline `base64:` config; with neither, a
built-in 0–4 rubric is used), `score_min` / `score_max` (default 0 / 4), and `timeout_s`; scores outside that range
raise. It accepts image outputs only (one frame).

An `ApiRewardActor` subclass declares `required_media`, the `GeneratedMedia` fields its requests use
(`OpenAIImageRewardActor`: `frozenset({"visual"})`), and its `build_request(output, prompt)` receives only those; a pool
rejects a subclass that declares none.

### Remote RM (`--rm-type remote_rm`)

The CLI exposes `--rm-url` for a remote reward service, but **`rm_hub` does not
implement `remote_rm` today** — selecting it raises `NotImplementedError`.
To call an external service, use the API rewards above or a `--custom-rm-path`
function that reads `args.rm_url`.

## 3. Call chain

```
generate_and_rm_microgroup()
  → batched_async_rm(args, microgroup)          # rm_hub/__init__.py
    → custom_rm_path?   user batched function -> float or dict[str, float]
    → built-in union    score unique RMs needed across samples once via asyncio.gather,
                        record raw RM entries + per-view weighted sums -> dict[str, float]
  → sample.reward = score

# after the rollout, in the RolloutManager Ray actor:
RolloutManager._convert_samples_to_train_data()
  → _post_process_rewards()                     # GRPO advantage normalization per stream view
```

Every built-in reward hands its pool one `GeneratedMedia` per sample (`miles/utils/types.py`): `visual` is
`generated_output` (`[C, F, H, W]`), `audio` is `generated_audio` (`[C, L]`) with its `audio_sample_rate`. The scorer
class declares `required_media`, e.g. `frozenset({"visual"})` for the image rewards and
`frozenset({"audio"})` for CLAP; the pool rejects a sample that
lacks one of them and sends no other tensor field, so an image reward never moves or reads a waveform. With
`--use-output-store` the fields are `StoredTensor`s, which the reward actor reads.

After rollout, `RolloutManager._post_process_rewards` subtracts the mean and
optionally divides by std to produce normalized advantages for training.
Override that path with `--custom-reward-post-process-path` — see
[Customization](customization.md) § Reward.

## 4. Prompt data

### JSONL format

Training prompts are loaded from `.jsonl` files via `miles/utils/diffusion_data.py` and read in
file order; `--rollout-shuffle` permutes them once per epoch (seeded by `--rollout-seed`):

```json
{"input": "A photo of a cat wearing sunglasses"}
{"input": "A logo saying \"Miles\"", "metadata": {"rm_type": "ocr"}}
```

| Field | CLI mapping | Notes |
|---|---|---|
| Prompt text | `--input-key input` | Non-empty string; rows without one are skipped |
| Per-sample metadata | `--metadata-key metadata` | Optional dict; supports `rm_type` override; `--rm-type geneval` requires `tag` and `include`; `--{clap,hpsv3,videoalign}-prompt-metadata-key` read modality-specific reward prompts from the named keys |

### Dataset subsets

Dataset repo: [`rockdu/miles-diffusion-datasets`](https://huggingface.co/datasets/rockdu/miles-diffusion-datasets)

| Subset | Used by |
|---|---|
| `hpdv2/` | SD3 HPS Flow-GRPO |
| `flowgrpo_pickscore/` | PickScore recipes (SD3 NFT, Qwen-Image, Wan2.2, LTX, Cosmos3, Krea-2, MiniMax H3) |
| `flowgrpo_ocr/` | SD3 OCR and OCR & PickScore Flow-GRPO, Krea-2 OCR NFT, NFT smoke test |

### Per-sample rm_type override

JSONL `metadata.rm_type` overrides a plain scalar `--rm-type` for that sample:

```python
# rm_hub/__init__.py
metadata.get("rm_type") or args.rm_type
```

Samples within a microgroup are grouped by resolved `rm_type` so each unique
scorer runs batched once. Combining `metadata.rm_type` with a linear-combination
or per-view `--rm-type` expression raises `ValueError` instead of silently
ignoring either side.
