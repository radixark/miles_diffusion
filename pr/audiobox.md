feat(rm): AudioBox-Aesthetics reward on LTX-2.3 ltx_av (joint audio/video GRPO, PQ objective)

Validation of the AudioBox-Aesthetics reward on **LTX-2.3 `ltx_av`**, the joint audio-video family in
`/fsx/uranus/kaixiangxu/code/audiobox/miles_diffusion`, where both streams enter the GRPO loss. 8x H100,
1000-step Flow-GRPO run; the first 100 steps are complete and their test-reward curve is below.

The training recipe is derived from `scripts/run_diffusion_grpo_ltx23_sglang.py --audio` (LTX-2.3
`ltx_av`): 8 GPUs colocated, `--diffusion-model-family ltx_av --fsdp-supervised-streams visual,audio`,
CPS-SDE on both streams. The only piece reused from the older tree is the model-agnostic AudioBox-Aesthetics
reward implementation (the vendored WavLM scorer), adapted to the newer reward-pool API.

## What

- Port the AudioBox-Aesthetics scorer (`facebook/audiobox-aesthetics`; WavLM encoder + one 5-layer MLP head
  per axis, scoring `pq` / `pc` / `ce` / `cu`) into the current tree, adapted to the
  `GeneratedMedia` / `required_media` reward-pool API and dict-reward support
  (`miles/rollout/rm_hub/audiobox.py`, vendored `_audiobox/` unchanged).
- Add `--rm-type audiobox`, `--audiobox-*` CLI flags and validation, batched/per-sample dispatch, colocated
  actor pool, and dict passthrough in `AsyncRewardActorPool.score`.
- Add an LTX-2.3 `ltx_av` recipe (`scripts/run_diffusion_grpo_ltx23_av_audiobox_8gpu.py`) with
  `--rm-type audiobox --reward-key pq`, eval every 10 steps, and metrics teed to disk via
  `MILES_METRICS_JSONL`.
- Add `miles/rollout/ltx23_eval_guidance.py`: eval requests (`rollout=False`) take LTX-2.3's official
  guided stage-1 path, which needs negative prompt embeds; training stays unguided
  (`--diffusion-guidance-scale 1.0`).
- Add `scripts/collect_audiobox_eval_rewards.py` to turn `metrics.jsonl` into `eval_rewards.csv`/`jsonl`.
- Add `tests/fast/rollout/test_audiobox_reward.py` (7 passed), CLI/rewards docs, and ruff exclusion for the
  vendored `_audiobox` package.

## Why

LTX-2.3 `ltx_av` rolls out and trains **both** the video and audio streams, and returns the decoded
soundtrack. AudioBox-Aesthetics is no-reference, so it grades acoustic/perceptual quality of that audio
track without prompt alignment. The built-in video rewards only see frames; this gives the audio stream a
reward of its own while both streams are in the loss.

## The loss is pq-driven, but it is not a PQ loss

`audiobox_rm` returns a dict `{pq, pc, ce, cu, overall}`; `--reward-key pq` makes
`Sample.get_reward_value` pick `pq`, which becomes the scalar `raw_reward`, then the GRPO advantage
(`--globalize-reward-std`). The training loss is the standard Flow-GRPO PPO-clip loss
(`loss_hub/flow_grpo.py`): `-advantage * clamp/exp(log_prob_new - log_prob_old)`, where the log-prob is the
weighted sum of **both scored streams'** CPS log-probs (`visual` and `audio`). So:

- The gradient signal comes entirely from PQ (KL is off, `--diffusion-kl-beta 0.0`).
- The parameters updated are the joint DiT's LoRA covering both video and audio streams — a PQ advantage
  also steers the video branch.
- pc / ce / cu / overall are logged only (`rollout/reward/<axis>_mean`, `eval/audiobox_val/<axis>`), with
  no gradient; `--audiobox-{pq,pc,ce,cu}-weight` only changes the unused `overall` entry.
- Hence the ce/cu/pc gains below are generalization from optimizing PQ, not direct supervision; and with
  no video/text reward term, nothing guards the picture.

## Training protocol

- Hardware: 8x H100 80 GB, train + 8 rollout engines + AudioBox actor colocated.
- Model/algorithm: `Lightricks/LTX-2.3`, `ltx_av` family, Flow-GRPO, CPS-SDE on both streams,
  `--fsdp-supervised-streams visual,audio`, LoRA 64/128, lr 2e-4, 24 denoising steps, 57 frames @ 24 fps,
  512x768, `--diffusion-guidance-scale 1.0` (LTX trains unguided).
- Test reward: eval every 10 steps (`--eval-interval 10`) on 16 held-out prompts (`audiobox_val`), 1 sample
  each; results in `audiobox_log/diffusion_grpo_ltx23_av_audiobox_8gpu_261209-025129-385/{metrics.jsonl,eval_rewards.csv}`.
  Eval uses guidance 3.0 via `ltx23_eval_guidance.py` while training stays unguided; without that hook the
  engine's stage-1 guider has no negative prompt embeds and returns 500.

## Results (first 100 steps)

| eval/step | pq | pc | ce | cu | overall |
|---:|---:|---:|---:|---:|---:|
| 0 (base) | 6.8597 | 3.0637 | 5.1770 | 6.4938 | 21.5943 |
| 9 | 6.7155 | 2.9832 | 5.1472 | 6.3719 | 21.2177 |
| 19 | 6.9282 | 3.0668 | 5.4972 | 6.8310 | 22.3232 |
| 29 | 7.0092 | 3.5793 | 5.9468 | 6.8594 | 23.3947 |
| 39 | 7.0277 | 3.4046 | 5.3001 | 6.8389 | 22.5713 |
| 49 | 7.8673 | 4.1444 | 6.3497 | 7.8083 | 26.1697 |
| 59 | 8.0387 | 4.1331 | 6.7698 | 7.8913 | 26.8330 |
| 69 | 8.0658 | 3.5657 | 6.9596 | 7.8683 | 26.4593 |
| 79 | 8.0963 | 3.5374 | 6.9934 | 7.9751 | 26.6022 |
| 89 | 8.1495 | 3.2405 | 6.9215 | 7.9755 | 26.2869 |
| 109 (post-resume) | 8.3304 | 3.7208 | 7.1128 | 8.3081 | 27.4720 |

Base → step 89 (the last eval inside the first 100 steps):

| metric | base | step 89 | delta |
|---|---:|---:|---:|
| pq (trained) | 6.8597 | 8.1495 | **+1.2897 (+18.8%)** |
| overall | 21.5943 | 26.2869 | +4.6926 |
| ce | 5.1770 | 6.9215 | +1.7445 |
| cu | 6.4938 | 7.9755 | +1.4817 |
| pc | 3.0637 | 3.2405 | +0.1768 (peak 4.1444 at 49) |

### PQ reward curve

![AudioBox PQ reward curve](audiobox_pq_curve.png)

Blue: eval PQ (test reward, 16 held-out prompts every 10 steps); gray: train PQ (`rollout/reward/raw_mean`
per rollout); dashed: base 6.8597. The eval curve dips at step 9 (6.7155), climbs steeply around step
49 (7.8673), then plateaus into a steady rise — 8.1495 at step 89 and 8.3304 at 109 after the resume.
The noisier train PQ tracks it (6.4763 → 8.1167 by step 99), so the test-reward gain is real optimization,
not an eval-sampling artifact. Regenerate with
`python3 scripts/plot_audiobox_eval_rewards.py <metrics.jsonl> audiobox_pq_curve.png` in
`/fsx/uranus/kaixiangxu/code/audiobox/miles_diffusion` (also writes `pq_reward_curve.png` into the run dir
by default).

### Conclusions

- **The AudioBox test reward is trainable on `ltx_av`.** PQ rose monotonically after a brief dip at step 9,
  from 6.8597 to 8.1495 by step 89, and to 8.3304 after the resume (+1.4706 vs base). Train-side PQ matches
  it: `rollout/reward/raw_mean` 6.4763 (step 0) → 8.1167 (step 99), so the eval curve is not a measurement
  artifact of the eval-vs-train sampling difference.
- **All four axes improved, not just the trained one.** CE +1.74, CU +1.48, PC +0.18 by step 89 (PC peaked
  at 4.1444 around step 49-59, then settled), so PQ optimization generalizes across the perceptual heads.
- **Alignment stayed healthy.** `train/log_prob_mean_abs_diff` stayed ~1e-6..1e-5 across the 100 steps,
  indicating train/rollout forward parity with both streams scored.
- **Caveat — reward diversity collapsed.** `rollout/reward/raw_std` fell from 0.857 (step 0) to ~0.10-0.14
  (step 89-99): the policy concentrates on high-PQ audio. With no video/text reward in this objective,
  nothing guards the picture; visual reward hacking is unmeasured here. A combined objective is the natural
  next run.
- **Test set is small**: 16 prompts x 1 sample per eval, so single-step noise is visible (e.g. step 39 CE
  and step 69 PC dips); read the trend, not individual points.
- **Operational**: step 99 hit a CUDA OOM in weight sync — a 2 GiB `--update-weight-buffer-size` bucket
  needed 1.89 GiB while only 938 MiB was free (engine 67.78 GiB + trainer 8.98 GiB resident). Reduced to the
  512 MiB default and resumed from `ckpt/iter_0000100` (model + optimizer + LR scheduler), so no steps were
  lost; steady-state ~330 s/step before, ~375 s/step after (smaller buckets mean more sync calls).
  `perf/step_time` implies the full 1000-step run takes days; it is still in progress.

Reproduce: `scripts/submit_audiobox_ltx23_av_8gpu.sh` (recipe
`scripts/run_diffusion_grpo_ltx23_av_audiobox_8gpu.py`, results extractor
`scripts/collect_audiobox_eval_rewards.py`), in
`/fsx/uranus/kaixiangxu/code/audiobox/miles_diffusion`.

## Integration notes

- `miles/rollout/ltx23_eval_guidance.py` restores LTX-2.3's official guidance scale (3.0) for eval renders
  only, so the engine's stage-1 guider gets its negative prompt embeds; training rollouts keep
  `rollout=True` and the unguided scale.
- `--update-weight-buffer-size` is 512 MiB: the 2 GiB buckets inherited from the base LTX recipe OOM during
  weight sync when the engine and trainer overlap.
- The vendored WavLM (`_audiobox/`) is a byte-for-byte copy of `facebookresearch/audiobox-aesthetics`
  (MIT for the Microsoft WavLM encoder, CC-BY 4.0 for the Meta wrapper/heads); it is excluded from lint.
