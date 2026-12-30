ARG SGLANG_IMAGE_TAG=v0.5.12-cu129
FROM lmsysorg/sglang:${SGLANG_IMAGE_TAG} AS sglang

# ======================================== Setup =============================================

WORKDIR /root/

# ======================================== Apt dependencies =============================================

RUN apt update
RUN apt install -y nvtop rsync dnsutils ethtool
# Runtime shared libraries for OpenCV/PaddleOCR.
RUN apt install -y libglib2.0-0 libgl1

# nccl-tests for diagnostics
RUN git clone https://github.com/NVIDIA/nccl-tests.git /tmp/nccl-tests && \
    cd /tmp/nccl-tests && \
    git checkout ae98985f5599617be94042f4aa3637d10014ce89 && \
    make -j$(nproc) CUDA_HOME=/usr/local/cuda && \
    cp /tmp/nccl-tests/build/*_perf /usr/local/bin/ && \
    rm -rf /tmp/nccl-tests

# ====================================== Python dependencies ============================================

# Install Miles' prebuilt Hopper FA3 wheel, including the upstream ``flash_attn_interface`` module.
# The defaults build the cu129 amd64 image; docker/build.py's VARIANTS hold the cu13 values (amd64 + arm64).
ARG TARGETARCH
ARG MILES_WHEELS_REPO=yueming-yuan/miles-wheels
ARG FA3_WHEELS_TAG=cu129-x86_64
ARG FA3_WHEELS_TAG_ARM64=
# github_token (docker/build.py's BUILD_GITHUB_TOKEN) authenticates the API lookup; builds without it go anonymous.
RUN --mount=type=secret,id=github_token \
    case "${TARGETARCH}" in \
      amd64) FA3_TAG="${FA3_WHEELS_TAG}" ;; \
      arm64) FA3_TAG="${FA3_WHEELS_TAG_ARM64}" ;; \
    esac && \
    if [ -s /run/secrets/github_token ]; then set -- -H "Authorization: Bearer $(cat /run/secrets/github_token)"; \
    else set --; fi && \
    mkdir -p /tmp/fa3-wheel && \
    curl -fsSL "$@" "https://api.github.com/repos/${MILES_WHEELS_REPO}/releases/tags/${FA3_TAG}" \
    | python3 -c "import json,os,subprocess,sys; assets=[a for a in json.load(sys.stdin).get('assets',[]) if a['name'].startswith('flash_attn_3-') and a['name'].endswith('.whl')]; assert len(assets) == 1, f'expected one FA3 wheel, found {len(assets)}'; a=assets[0]; subprocess.run(['curl','-fSL','-o',os.path.join('/tmp/fa3-wheel',a['name']),a['browser_download_url']],check=True)" && \
    pip install --no-deps /tmp/fa3-wheel/flash_attn_3-*.whl && \
    python -c "import flash_attn_interface" && \
    rm -rf /tmp/fa3-wheel

# sglang-diffusion is merged upstream, but the diffusion RL rollouts this repo drives land on the
# sglang-miles integration branch before upstream main, so build the engine from there.
# SGLANG_DIFFUSION_COMMIT=<sha> pins, "none" follows the branch tip.
ARG SGLANG_DIFFUSION_REPO=https://github.com/sgl-project/sglang.git
ARG SGLANG_DIFFUSION_BRANCH=sglang-miles
ARG SGLANG_DIFFUSION_COMMIT=none
# SGLANG_BUILD_RUST_EXTS=none skips the gRPC Rust extension: unused here and the base image has no Rust toolchain.
RUN cd /sgl-workspace/sglang && \
    if [ "${SGLANG_DIFFUSION_COMMIT}" = "none" ]; then \
        git fetch --depth=1 "${SGLANG_DIFFUSION_REPO}" "${SGLANG_DIFFUSION_BRANCH}"; \
    else \
        git fetch --depth=1 "${SGLANG_DIFFUSION_REPO}" "${SGLANG_DIFFUSION_COMMIT}"; \
    fi && \
    git checkout --detach FETCH_HEAD && \
    SGLANG_BUILD_RUST_EXTS=none pip install -e python --no-deps && \
    pip install -e radix_transfer_plugins --no-deps && \
    python3 -c "import radix_transfer_plugins.stashes.token_output"
# sgl main's FA3 wrappers need sglang-kernel 0.4.5 (only_qv kwarg); the base image ships 0.4.2.
ARG CUDA_TAG=cu129
RUN pip install --no-deps "sglang-kernel==0.4.5+${CUDA_TAG}" --extra-index-url https://docs.sglang.io/whl/${CUDA_TAG}
# FlashAttention-4 backs --fsdp-attention-backend _flash_4. The base ships 4.0.0b13, whose arch check rejects SM 10.3
# (B300 / GB300); 4.0.0b15 accepts the whole SM 10.x family.
RUN pip install --no-deps flash-attn-4==4.0.0b15
# sglang 1.0 loads FlashAttention-3 from the sgl-fa3 wheel, published for torch 2.14.1 and 2.15.0 only. This image is on
# torch 2.11, where the sglang-kernel pinned above carries the same kernels: expose them under that name. Drop this
# with the move to torch 2.14 and install sgl-fa3 instead.
RUN python3 -c "import pathlib, sysconfig; pathlib.Path(sysconfig.get_paths()['purelib'], 'sgl_fa3.py').write_text('from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache  # noqa: F401\\n')"
# Bake the kernels lockfile like upstream so the FA3 hub loader never resolves a stale snapshot.
RUN cd /sgl-workspace/sglang && \
    kernels lock python && \
    mkdir -p /root/.cache/sglang && \
    mv python/kernels.lock /root/.cache/sglang/
# torch_memory_saver backs release/resume_memory_occupation. 0.0.9.post1 is what the sglang base requires; it ships
# the CUDA 12 and CUDA 13 hook libraries (0.0.9 links only libcudart.so.12) and has aarch64 wheels.
RUN pip install torch_memory_saver==0.0.9.post1
# The output store's read-only clients mount no segment (size 0), which Mooncake accepts from 0.3.12;
# the base image ships an older one that rejects it. CUDA 13 bases need the -cuda13 build of the same release.
ARG MOONCAKE_PACKAGE=mooncake-transfer-engine
RUN pip install "${MOONCAKE_PACKAGE}==0.3.13.post1"

COPY requirements.txt /tmp/requirements.txt
# Pre-seed a pip-managed PyJWT so requirements upgrades don't trip on the
# debian-installed copy that has no RECORD file (uninstall-no-record-file).
RUN pip install --ignore-installed PyJWT
RUN pip install -r /tmp/requirements.txt

# Official HPSv2 reference for the alignment test; its protobuf<4 pin conflicts with wandb.
# Pinned to git: the PyPI 1.2.0 wheel omits the BPE vocab, so `import hpsv2.src.open_clip` fails.
RUN pip install --no-deps args==0.1.0 clint==0.5.1 "hpsv2 @ git+https://github.com/tgxs002/HPSv2@866735ecaae9" && \
    python3 -c "import hpsv2.src.open_clip"

# PyPI's dover is unrelated; the official VQA package pins torch~=1.13.
RUN pip install --no-deps "dover @ git+https://github.com/VQAssessment/DOVER@f1ddc96215bc7fbcf8f315c65d47905f339c3419" && \
    python3 -c "import dover"

# ImageBind for --rm-type imagebind, from the fork av-benchmark uses (runs on torch 2); upstream pins
# a pytorchvideo that breaks on current torchvision, and its own deps pull cartopy and matplotlib. av and
# regex, which it also imports, come with the sglang base image.
RUN pip install --no-deps \
        "imagebind @ git+https://github.com/hkchengrex/ImageBind.git@9989650c87d393d7e8c144194182cbf124cd03a0" \
        "pytorchvideo @ git+https://github.com/facebookresearch/pytorchvideo.git@ae9cfc6e62ca49eb9721a7a56e1e13e348ad21dc" && \
    pip install ftfy==6.3.1 iopath==0.1.10 && \
    python3 -c "import imagebind.data, imagebind.models.imagebind_model"

# ====================================== Install main package ============================================

# Install miles_diffusion from a pinned ref (like radixark/miles does for miles),
# not from the local build context. Defaults to main for official releases;
# override with --build-arg MILES_DIFFUSION_COMMIT=<branch|sha>. CI does not rely
# on this baked copy (it re-installs the checked-out PR source), so building from
# a clean ref keeps the image reproducible instead of baking the local tree.
ARG MILES_DIFFUSION_COMMIT=main
RUN git clone https://github.com/radixark/miles_diffusion.git /root/miles_diffusion && \
    cd /root/miles_diffusion && \
    git checkout ${MILES_DIFFUSION_COMMIT} && \
    pip install -e . --no-deps

# =========================================== Pre-download ===============================================

# Pre-download PaddleOCR (en) det+rec+cls models so the OCR-reward actors don't
# race-download them from bcebos at runtime. 
RUN python -c "from paddleocr import PaddleOCR; PaddleOCR(use_angle_cls=False, lang='en', use_gpu=False, show_log=False)"
