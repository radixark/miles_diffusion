#!/usr/bin/env python3
"""Build and push the miles_diffusion images (ported from radixark/miles docker/build.py).

Usage:
    python docker/build.py --variant cu129 --latest           # radixark/miles_diffusion:dev-cu129-sglang-main-<date> + latest
    python docker/build.py --variant cu13 --tag pr-123-cu13   # amd64 + arm64 in one manifest
    python docker/build.py --variant cu129 --dry-run
"""

import argparse
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Every image runs the same torch: a torch bump moves all variants together.
VARIANTS = {
    "cu129": {
        "platforms": ["linux/amd64"],
        "dev_tag_prefix": "dev-cu129-sglang-main-",
        "latest_tag": "latest",
        "build_args": {},
    },
    "cu13": {
        "platforms": ["linux/amd64", "linux/arm64"],
        "dev_tag_prefix": "dev-cu130-sglang-main-",
        "latest_tag": "latest-cu13",
        "build_args": {
            "SGLANG_IMAGE_TAG": "v0.5.12-cu130",
            "CUDA_TAG": "cu130",
            "FA3_WHEELS_TAG": "cu130-x86_64",
            "FA3_WHEELS_TAG_ARM64": "cu130-aarch64",
            "MOONCAKE_PACKAGE": "mooncake-transfer-engine-cuda13",
        },
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--tag", help="Image tag; defaults to the variant's dated dev tag.")
    parser.add_argument("--latest", action="store_true", help="Also push the variant's latest tag.")
    parser.add_argument("--image-repo", default="radixark/miles_diffusion")
    parser.add_argument(
        "--build-arg", action="append", default=[], help="Extra KEY=VALUE build-arg; overrides the variant's."
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the build command without running it.")
    args = parser.parse_args()

    variant = VARIANTS[args.variant]
    tags = [args.tag or variant["dev_tag_prefix"] + datetime.now(timezone.utc).strftime("%Y%m%d")]
    if args.latest:
        tags.append(variant["latest_tag"])

    # --no-cache --pull: the Dockerfile fetches branch tips, so cached layers would pin stale sources.
    cmd = ["docker", "buildx", "build", "--no-cache", "--pull", "--push"]
    cmd += ["--platform", ",".join(variant["platforms"]), "-f", str(REPO_ROOT / "docker/Dockerfile")]
    # Authenticates the Dockerfile's GitHub API lookups: a shared builder IP exhausts the anonymous limit (a 403).
    if os.environ.get("BUILD_GITHUB_TOKEN"):
        cmd += ["--secret", "id=github_token,env=BUILD_GITHUB_TOKEN"]
    build_args = [f"{key}={value}" for key, value in variant["build_args"].items()] + args.build_arg
    for build_arg in build_args:
        cmd += ["--build-arg", build_arg]
    for tag in tags:
        cmd += ["-t", f"{args.image_repo}:{tag}"]
    cmd.append(str(REPO_ROOT))

    print("+ " + " ".join(cmd), flush=True)
    if not args.dry_run:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
