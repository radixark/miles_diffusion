---
title: Installation
description: Get a working miles-diffusion environment — Docker (recommended) or from source.
---
miles-diffusion trains a diffusion DiT with FSDP2 while
[sglang-diffusion](https://github.com/sgl-project/sglang/tree/main/python/sglang/multimodal_gen) serves the rollout.
The two halves must agree numerically, so the pinned versions matter more than usual: the rollout engine tracks
sglang's **`sglang-miles`** branch, not a release tag, and the training side pins **torch 2.11.0**. The FSDP monkey patch is version-gated and also
supports torch 2.14, so a future update can upgrade the training stack.

Use Docker unless you have a reason not to.

## Method 1: Docker (recommended)

```bash
docker pull radixark/miles_diffusion:latest
```

`latest` carries the `sglang-miles` tip as of its last build, and is rebuilt when `docker/Dockerfile`,
`docker/build.py` or `requirements.txt` changes on main (or on a manual dispatch); dated tags
(`dev-cu129-sglang-main-YYYYMMDD`) pin a specific build. Versioned tags (`v<version>`, e.g.
`v0.2.0`) are built from a git tag of the same name with the sglang commit and the base image
pinned in that tag's `release-lock.json`, and never move. These are the CUDA 12.9 amd64 image that
CI runs in. `latest-cu13` (dated `dev-cu130-sglang-main-YYYYMMDD`) is the same stack on CUDA 13 with
amd64 and arm64 (GB200 / GB300) in one manifest; it is rebuilt alongside `latest`, has no versioned
tags, and no CI suite runs in it yet. Both images run torch 2.11.

### Build it yourself

```bash
git clone https://github.com/radixark/miles_diffusion.git
cd miles_diffusion
docker build -f docker/Dockerfile -t miles-diffusion:$(cat docker/version.txt) .
```

This builds the cu129 image (amd64). The cu13 image is built and pushed with
`python docker/build.py --variant cu13 --image-repo <your-repo>` (a multi-arch build must push);
`docker/build.py` holds each variant's build args. The default `docker` buildx driver cannot build two
platforms: select a `docker-container` builder first (`docker buildx create --use`), and on an x86 host
register QEMU for arm64 (`docker run --privileged --rm tonistiigi/binfmt --install arm64`).

Useful build args:

| Arg | Default | What it does |
|---|---|---|
| `SGLANG_IMAGE_TAG` | `v0.5.12-cu129` | Base `lmsysorg/sglang` image. |
| `SGLANG_DIFFUSION_BRANCH` | `sglang-miles` | sglang branch the rollout engine is built from; carries upstream `main` plus the diffusion rollouts this repo needs ahead of it. |
| `SGLANG_DIFFUSION_COMMIT` | `none` | Pin a sglang sha; `none` follows the branch tip. |
| `FA3_WHEELS_TAG` / `FA3_WHEELS_TAG_ARM64` | `cu129-x86_64` / empty | Which prebuilt FlashAttention-3 wheels release to pull on amd64 / arm64. |
| `CUDA_TAG` | `cu129` | CUDA flavor of the `sglang-kernel` wheel. |
| `MOONCAKE_PACKAGE` | `mooncake-transfer-engine` | Mooncake build; CUDA 13 bases need `mooncake-transfer-engine-cuda13`. |
| `MILES_DIFFUSION_COMMIT` | `main` | Ref of miles_diffusion baked into the image. |

### Run

```bash
docker run --rm \
  --gpus all --ipc=host --shm-size=32g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --network=host \
  -v /your/datasets:/root/datasets \
  -e HF_TOKEN=$HF_TOKEN \
  -it radixark/miles_diffusion:latest /bin/bash
```

The image ships with:

- PyTorch 2.11.0 and the sglang base image's CUDA stack
- sglang built from the `sglang-miles` branch (`/sgl-workspace/sglang`, editable) with `sglang.multimodal_gen`
- FlashAttention-3 (`flash_attn_interface`, Hopper), FlashAttention-4 (`flash-attn-4==4.0.0b15`, Hopper and
  Blackwell), `sglang-kernel==0.4.5`, `torch_memory_saver==0.0.9.post1`
- `sgl_fa3`, a one-line module that re-exports `sglang-kernel`'s FlashAttention-3 kernels: sglang loads them
  under that name, and the `sgl-fa3` wheel itself needs torch 2.14
- `diffusers`, `peft`, `transformers`, `ray`, `wandb`, and `ltx-core` from `requirements.txt`
- miles_diffusion installed editable at `/root/miles_diffusion`
- PaddleOCR's English det/rec/cls weights pre-downloaded (the OCR reward would otherwise
  race-download them at runtime)
- `nccl-tests` binaries on `PATH` for link diagnostics

To run your own working tree instead of the baked copy, bind-mount it and reinstall:

```bash
docker run ... -v $PWD:/root/miles_diffusion -it radixark/miles_diffusion:latest /bin/bash
cd /root/miles_diffusion && pip install -e . --no-deps
```

## Method 2: Update an existing container

If you already run the image and want the latest code:

```bash
cd /root/miles_diffusion
git pull --rebase
pip install -e . --no-deps
```

No Ray restart is needed — the launch scripts stop and restart the cluster themselves.

## Method 3: Bare metal, from source

<Warning>

**Strongly discouraged unless the image genuinely cannot run on your machine.** Unlike
Docker, this mutates the host: it installs apt packages and replays the image's pinned
package set into the **system** Python with `--no-deps`, overwriting whatever versions are
already there. Do not run it on a machine you use for anything else.

</Warning>

```bash
apt-get update && apt-get install -y --no-install-recommends git ca-certificates
git clone https://github.com/radixark/miles_diffusion.git
cd miles_diffusion
bash .claude/skills/install-miles-diffusion/install.sh
```

Written against a CUDA 12.9 / Ubuntu 24.04 host, to match the image. Nothing enforces that,
but the apt versions are unpinned, so another release hands out different versions of the
apt-sourced dists, which the verify step counts under `expected-absent` instead of flagging.

The installer has six idempotent steps, and `--from STEP` resumes a failed run. The last step diffs every installed
package against the snapshot of one image tag (`OFFICIAL_IMAGE` in `snapshot/pins.env`, refreshed by hand with
`refresh.sh`, so it can lag `latest`) — a clean run reports `mismatched 0   missing 0` and ends with
`environment matches the official image`; the `matched` and `expected-absent` counts depend on the snapshot
and on which apt-sourced dists the host provides.

To check an existing machine against the image without installing anything:
`python3 .claude/skills/install-miles-diffusion/verify_env.py`.

Plain `pip install -r requirements.txt && pip install -e . --no-deps` is not enough on its own:
`requirements.txt` has no sglang, and `miles.utils.arguments` imports `sglang.multimodal_gen` at load. Adding
sglang the way CI's CPU job does (`sglang-miles` installed `--no-deps`, plus `tests/ci/requirements-ci-cpu.txt`
and the CPU stubs) leaves a **trainer-only** environment: CPU tests run, but RL does not, and neither does MiniMax H3 SFT, whose
encoder calls sglang's FA3 kernel — the engine's GPU kernels and FlashAttention-3 are not part of that install. Resolving the full set through
pip is not possible (it is only consistent under `--no-deps` replay), which is what the
installer handles.

## Verify

```bash
# package imports
python -c "import miles; print('miles-diffusion import OK')"

# rollout engine is present
python -c "from sglang.multimodal_gen.runtime.server_args import ServerArgs; print('sglang-d OK')"

# GPUs visible
nvidia-smi

# arguments parse
python3 train_diffusion.py --help | head
```

Then run the CPU test suite — seconds, and it catches most environment breakage:

```bash
pytest tests/fast -x -q
```

On a machine with no sglang GPU kernels installed, install the CPU stubs first, the way CI does:
`uv pip install tests/ci/cpu_stubs`.

## Hardware

| | |
|---|---|
| Validated GPUs | H200 — what the CI runners are, and what every shipped recipe was tuned on. |
| Minimum for a real run | 2 GPUs — SD3.5-medium LoRA GRPO colocated (`scripts/run_diffusion_grpo_sd3_ocr_sglang.py`) |
| Typical | 4 train GPUs + 1 dedicated reward GPU (the Qwen-Image / Wan2.2 / LTX recipes) |

Under `--colocate` the training actor and the rollout engines time-share the same GPUs,
so the floor is set by whichever of the two needs more memory, not by their sum.

## Environment variables

| Variable | When you need it |
|---|---|
| `HF_TOKEN` | Gated checkpoints (SD3.5): required to download them. Keep it set on cached runs too — the engine re-fetches `model_index.json` from the Hub at startup and, without access, falls back to the cached copy with a warning that it may be out of date. |
| `WANDB_API_KEY` | Without it the launch scripts drop all wandb flags (`--use-wandb` included) and only print a one-line notice. |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | Set by most RL launch scripts (the Wan2.2 and Cosmos3 recipes set `expandable_segments:False`; the SFT scripts leave it unset); reduces fragmentation OOMs. On GB200 / GB300, colocated runs must turn it off with `--extra-env-vars '{"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}'`: there torch 2.11 shares expandable segments as fabric handles, which a receiving process that has not allocated reads as a file descriptor (`pidfd_getfd: Bad file descriptor`, pytorch/pytorch#179220) and which the sharing process fails to free (`std::get: wrong index for variant`, pytorch/pytorch#190860, fixed in torch 2.14). |
| `MILES_DIFFUSION_MODEL_FAMILY` | Escape hatch when `--diffusion-model-family` is unset. It overrides checkpoint-name auto-detection, but an explicit CLI family takes precedence. |

## Next

- [Launch Scripts](../user-guide/launch-script.md) — what a launch script does and how to override a
  recipe.
- [CLI Reference](../user-guide/cli-reference.md) — every flag.
