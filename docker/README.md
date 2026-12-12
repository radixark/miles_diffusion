# Miles-Diffusion Docker

> ⚠️ This image is still **experimental**. A stable version is on the way — stay tuned.

## Build locally (no push)

```bash
docker build -f docker/Dockerfile -t radixark/miles_diffusion:local .
```

Builds the cu129 image (amd64) locally without pushing, from the repo root (needs BuildKit, Docker's default
builder since 23.0).

## Images

CI publishes through `docker/build.py`, whose `VARIANTS` define both images. Both run torch 2.11; a torch bump moves
them together.

| Variant | Platforms | Tags | Built by |
|---|---|---|---|
| `cu129` | linux/amd64 | `latest`, `dev-cu129-sglang-main-<YYYYMMDD>`, `v<version>` | `docker-build.yml`, `release-docker.yml` |
| `cu13` | linux/amd64 + linux/arm64 (one manifest) | `latest-cu13`, `dev-cu130-sglang-main-<YYYYMMDD>` | `docker-build-cu13.yml` |

`cu129` is the image every GPU suite runs in and the only one released. On Blackwell the installed flash kernel is
FlashAttention-4 (`--fsdp-attention-backend _flash_4`, for the models it supports): the FA3 wheel is Hopper-only.
GB200 / GB300 runs also need expandable segments off (see `PYTORCH_CUDA_ALLOC_CONF` in
[Installation](../docs/getting-started/installation.md#environment-variables)). On arm64, paddle is the OpenBLAS
build, so OCR rewards are not bit-comparable to the e2e standards recorded on x86.

## PR build check (in `pr-test.yml`)

A PR touching `docker/Dockerfile`, `docker/build.py` or `requirements.txt` builds and pushes
`radixark/miles_diffusion:pr-<num>` (`docker-paths` then `docker-build`), and every GPU
suite then runs inside it instead of `latest`; a failed build stops the matrix. The same PR
also builds `pr-<num>-cu13` (`docker-build-cu13`) as its own check, which no suite waits on.
The fresh build outranks a `ci-image-tag:` PR-body directive.
`docker-pr-tag-cleanup.yml` deletes both tags when the PR closes. Fork PRs skip the
build and stay on `latest`.

## Release rule

Versioned images are published only by `release-docker.yml`, from an annotated `v<version>`
tag that `release-tag.yml` created after release CI passed on that exact commit:

- `radixark/miles_diffusion:v<version>` (`v0.2.0`, `v0.2.0rc1`, `v0.2.0.post1`): built from the
  tagged commit with `release-lock.json`'s inputs — the `sglang-miles` commit as
  `SGLANG_DIFFUSION_COMMIT`, the base image as `SGLANG_IMAGE_TAG=<tag>@<digest>`, the tagged
  commit as `MILES_DIFFUSION_COMMIT`. Never moves, never rebuilt in place; a shipped bug gets a
  new `.postN` tag.
- `radixark/miles_diffusion:release-v<X.Y.Z>-ci`: the dated dev image `release-branch-cut.yml`
  froze (by digest) for that release branch's CI. Release CI always runs inside it.
- `latest`, `dev-cu129-sglang-main-<YYYYMMDD>` and the cu13 tags are rolling and are not touched by a release.

A fix that changes `docker/Dockerfile`, `docker/build.py` or `requirements.txt` cannot be hotfixed onto a release
branch (`bot-cherry-pick.yml` refuses it): it needs a new base version and a fresh cut. The
maintainer procedure is in [Release a Version](../docs/developer/release.md).
