<h1 align="center">miles-diffusion</h1>

<p align="center">
  <a href="https://github.com/radixark/miles_diffusion"><img src="https://img.shields.io/badge/github-radixark%2Fmiles__diffusion-black?logo=github" alt="GitHub Repo"></a>
  <a href="https://miles.radixark.com/docs/diffusion"><img src="https://img.shields.io/badge/docs-miles.radixark.com-d55816" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/radixark/miles_diffusion" alt="License"></a>
</p>

<p align="center">
  <a href="#news"><strong>News</strong></a> |
  <a href="#quick-start"><strong>Quick Start</strong></a> |
  <a href="#key-features"><strong>Key Features</strong></a> |
  <a href="https://miles.radixark.com/docs/diffusion"><strong>Documentation</strong></a>
</p>

---

## News

- **[2026/12]** 🔥 **MAGI-2 Day-0 Support**: SGLang-diffusion and miles-diffusion add day-0 support for MAGI-2, a ~480B mixture-of-experts audio-video model: MoE training with expert parallelism, expert-parallel weight sync, native LoRA, and an 8-GPU Ref2VA DiffusionART recipe. [[Blog]](https://www.lmsys.org/blog/2026-12-29-magi-2-day0-support) [[PR]](https://github.com/radixark/miles_diffusion/pull/537) [[PR]](https://github.com/radixark/miles_diffusion/pull/498)
- **[2026/12]** **DiffusionART**: a new built-in loss (`--loss-type art`), with ART-Flash and multi-stream ART. [[PR]](https://github.com/radixark/miles_diffusion/pull/482)
- **[2026/11]** **Mooncake & Data Plane**: generated outputs move from engines to rewards and trainers through a Mooncake-backed store (`--use-output-store`). [[PR]](https://github.com/radixark/miles_diffusion/pull/359)
- **[2026/10]** **DMD2 Distillation**: distill MiniMax H3 into a 4-step student against a fake-score critic. [[PR]](https://github.com/radixark/miles_diffusion/pull/329)
- **[2026/10]** **FLUX 3 Image Klein**: DiffusionNFT (LoRA) and Flow-GRPO (full finetune) recipes. [[Docs]](https://miles.radixark.com/docs/diffusion/models/flux3/flux3-image) [[PR]](https://github.com/radixark/miles_diffusion/pull/316)
- **[2026/10]** **Ref2VA**: reference-to-video-and-audio SFT on MiniMax H3, followed by Ref2VA Flow-GRPO scored by DOVER++. [[Docs]](https://miles.radixark.com/docs/diffusion/models/h3/h3) [[PR]](https://github.com/radixark/miles_diffusion/pull/292)
- **[2026/09]** **Qwen-Image 2.1**: Flow-GRPO + PickScore (1 GPU) and DiffusionART + PickScore (5 GPUs) recipes. [[Docs]](https://miles.radixark.com/docs/diffusion/models/qwen-image/qwen-image-21) [[PR]](https://github.com/radixark/miles_diffusion/pull/256)
- **[2026/09]** **Async DiffusionNFT**: rollout and training run on separate GPUs, with NCCL weight sync. [[PR]](https://github.com/radixark/miles_diffusion/pull/232)
- **[2026/09]** **Multimodal Post-Training Blog**: post-training with Miles to understand and generate the multimodal world. [[Blog]](https://miles.radixark.com/blogs/post-training-with-miles-to-understand-and-generate-the-multimodal-world)
- **[2026/08]** **Krea-2**: DiffusionNFT training on the Krea 2 family. [[Docs]](https://miles.radixark.com/docs/diffusion/models/krea/krea2) [[PR]](https://github.com/radixark/miles_diffusion/pull/214)
- **[2026/08]** 🎉 **miles-diffusion Release**: RL post-training for diffusion models is here — Flow-GRPO, DiffusionNFT, and SFT under one trainer, with end-to-end validated recipes for SD3.5, Qwen-Image, Wan2.2-T2V-A14B, LTX-2.3, and the Cosmos3 MoT omni family. [[Docs]](https://miles.radixark.com/docs/diffusion)
- **[2026/08]** **MiniMax H3**: text-to-video-and-audio Flow-GRPO and LoRA SFT. [[Docs]](https://miles.radixark.com/docs/diffusion/models/h3/h3) [[PR]](https://github.com/radixark/miles_diffusion/pull/154)

## About

**miles-diffusion** is currently a standalone repository built on [Miles](https://github.com/radixark/miles)' design philosophy, focused on RL post-training for image and video diffusion models. [SGLang-diffusion](https://github.com/sgl-project/sglang/tree/main/python/sglang/multimodal_gen) serves the rollout, and the DiT trains under **FSDP2** on a backend that co-evolves with Miles' own. Models load from a diffusers pipeline, or from a native package when a family brings its own modeling. Shipped recipes carry explicit [verification levels](https://miles.radixark.com/docs/diffusion/user-guide/recipe-verification). Custom rewards, losses, and rollout functions plug in through flags.

---

## Key Features

- **Verified recipes for the latest diffusion models.** Launchers for Wan2.2-T2V-A14B, Qwen-Image, LTX-2.3, Cosmos3-Nano, SD3.5, Krea-2, FLUX 3 Image Klein, MiniMax H3, and MAGI-2. `TrainPipelineConfig` allows for easy model support.
- **Quality control on three fronts.** Deterministic mode supports bit-for-bit comparisons for recipes covered by committed E2E standards; SGLang-side monkey patches reduce train/rollout mismatches; and an FSDP2 param-dtype patch provides per-parameter fp32 control under the mixed-precision policy. See [Deterministic Training](https://miles.radixark.com/docs/diffusion/advanced/deterministic) and [Dtype Control](https://miles.radixark.com/docs/diffusion/advanced/dtype-control).
- **SFT, Flow-GRPO, DiffusionNFT, DiffusionART, and DMD2 distillation under one trainer.** The loss type, training-batch preparation, rollout function, and reward function are all **replaceable components**, so integrating a new algorithm — or swapping in your own customized component — is easy.
- **SGLang-diffusion native.** Rollout runs **on the inference engine itself** — the SGLang-diffusion serving stack — with RL support and optimizations living engine-side. An optional curated set of monkey patches aligns selected engine operations with the training-side forward.
- **Multiple parallelisms.** The rollout engines scale with **tensor and sequence parallelism**, and one engine can span nodes, to support large models and very long contexts; training scales with **USP (Ulysses × Ring)**, built from each family's diffusers `_cp_plan` — or a self-written one — for agile model integration, and MoE DiTs train with **expert parallelism** (`--expert-parallel-size`).
- **Sync and async training.** `train_diffusion.py` colocates rollout and training; `train_diffusion_async.py` runs them on separate GPUs and overlaps the next rollout with the current train step, syncing weights over NCCL. Rollout outputs can move to rewards and trainers through a Mooncake-backed output store (`--use-output-store`).
- **LoRA training support.** With `--lora-ipc-weight-sync`, PEFT LoRA on the FSDP2 actor ships only `lora_A`/`lora_B` pairs to colocated rollout engines over CUDA IPC and merges them engine-side. See [LoRA Training and Weight Sync](https://miles.radixark.com/docs/diffusion/advanced/lora).

## Supported Models

Each model links to its recipe page; every documented recipe is labeled with a [recipe verification level](https://miles.radixark.com/docs/diffusion/user-guide/recipe-verification).


| Model                                                                                                | Task | Canonical Recipes                                                                                                       |
| ---------------------------------------------------------------------------------------------------- | ---- | ----------------------------------------------------------------------------------------------------------------------- |
| **[Stable Diffusion 3.5](https://miles.radixark.com/docs/diffusion/models/sd3/sd3)**                 | T2I  | Flow-GRPO + OCR, Flow-GRPO + HPSv2.1, Flow-GRPO + HPSv3, Flow-GRPO + OCR & PickScore, Flow-GRPO + GenEval & PickScore, DiffusionNFT + PickScore |
| **[Qwen-Image](https://miles.radixark.com/docs/diffusion/models/qwen-image/qwen-image)**             | T2I  | Flow-GRPO + PickScore (flow_grpo-aligned), Flow-GRPO + HPSv2.1 (mixed resolution)                                       |
| **[Qwen-Image 2.1](https://miles.radixark.com/docs/diffusion/models/qwen-image/qwen-image-21)**      | T2I  | Flow-GRPO + PickScore, DiffusionART + PickScore                                                                         |
| **[Wan2.2-T2V-A14B](https://miles.radixark.com/docs/diffusion/models/wan/wan2-2)**                   | T2V  | Flow-GRPO + PickScore (LoRA, and multi-node full finetune), LoRA SFT                                                    |
| **[LTX-2.3](https://miles.radixark.com/docs/diffusion/models/ltx/ltx2)**                             | T2V, T2VA | Flow-GRPO + PickScore, audio-video Flow-GRPO + AudioBox-Aesthetics                                                 |
| **[Cosmos3-Nano](https://miles.radixark.com/docs/diffusion/models/cosmos/cosmos3)**                  | T2I  | Flow-GRPO + PickScore                                                                                                   |
| **[Krea-2](https://miles.radixark.com/docs/diffusion/models/krea/krea2)**                            | T2I  | DiffusionNFT + OCR (sync and async), async Flow-GRPO + OCR with score centering (experimental)                          |
| **[FLUX 3 Image Klein](https://miles.radixark.com/docs/diffusion/models/flux3/flux3-image)**         | T2I  | DiffusionNFT + PickScore (LoRA), Flow-GRPO + HPSv2.1 (full finetune)                                                    |
| **[MiniMax H3](https://miles.radixark.com/docs/diffusion/models/h3/h3)**                             | T2VA, Ref2VA | Flow-GRPO + PickScore, LoRA SFT, DMD2 4-step distillation, Ref2VA SFT, Ref2VA Flow-GRPO + DOVER++               |
| **[MAGI-2](docs/models/magi2/magi2.md)**                         | Ref2VA | DiffusionART-Flash + DOVER++ (LoRA)                                                                                    |


---

## Quick Start

- [Installation](https://miles.radixark.com/docs/diffusion/getting-started/installation)
- [Launch Training](https://miles.radixark.com/docs/diffusion/getting-started/quick-start#3-launch-training)

---

## Acknowledgements

miles-diffusion stands on the shoulders of giants and thanks the following repositories for their outstanding work: [Miles](https://github.com/radixark/miles) · [slime](https://github.com/THUDM/slime) · [SGLang](https://github.com/sgl-project/sglang) · [diffusers](https://github.com/huggingface/diffusers) · [VeOmni](https://github.com/ByteDance-Seed/VeOmni) · [Flow-GRPO](https://github.com/yifan123/flow_grpo) · [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT) · [Flow-Factory](https://github.com/X-GenGroup/Flow-Factory)

---

## Links

- **GitHub**: [https://github.com/radixark/miles_diffusion](https://github.com/radixark/miles_diffusion)
- **Miles (LLM RL)**: [https://github.com/radixark/miles](https://github.com/radixark/miles)
- **Documentation**: [https://miles.radixark.com/docs/diffusion](https://miles.radixark.com/docs/diffusion)

*From noise, a world takes shape — one step at a time.*

