"""Download the pinned VidProM extended prompt list and split it deterministically for DMD2 recipes.

    python3 scripts/prepare_vidprom.py /root/datasets

Outputs under ``<data_dir>/vidprom-extended/prompts/``:
``train.jsonl``, ``test.jsonl``, and ``eval_media.jsonl`` (16 test + 10 audio-visual demos).
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

PROMPT_REPO = "gdhe17/Self-Forcing"
PROMPT_FILE = "vidprom_filtered_extended.txt"
PROMPT_REVISION = "2f8b779212da279d212c22a509b66ad6552f350e"
PROMPT_SHA256 = "7896742f468bc8aef9e4547424d1ce0a951acdb2a82233790155401a99bf5aa5"
PROMPT_SPLIT_SEED = 1234
NUM_TEST_PROMPTS = 1000
NUM_EVAL_TEST_PROMPTS = 16
# FastGen-DMD scripts/inference/prompts/flux3_t2va_demo.txt: short prompts that also describe sound.
DEMO_PROMPTS = [
    "a small red boat bobbing on gentle ocean waves at sunset, seagulls calling in the distance",
    "a golden retriever running through autumn leaves in a park, leaves crunching underfoot",
    "close-up of rain falling on a city street at night, neon reflections, soft rain sounds",
    "a steam locomotive pulling into a rural station, whistle blowing, steam hissing",
    "a campfire crackling on a beach under a starry sky, waves breaking softly",
    "a busy street market in Marrakech, vendors calling out, colorful fabrics swaying",
    "time-lapse of clouds rolling over snowy mountain peaks, wind howling",
    "a jazz drummer playing a fast solo in a smoky club, cymbals shimmering",
    "children playing soccer on a sunny field, laughter and a whistle",
    "a waterfall cascading into a jungle pool, birds singing, water roaring",
]
NUM_EVAL_MEDIA_PROMPTS = NUM_EVAL_TEST_PROMPTS + len(DEMO_PROMPTS)
SPLIT_SHA256 = {
    "train.jsonl": "ec9ecd057ec5d3aa4b383224bc9071edfb73cf4a77b6594a5c9708068c39bc71",
    "test.jsonl": "be22ea8ecdbe6d909099cd943fcd20cb4e5b0870160212b3483ad085e9f0684c",
    "eval_media.jsonl": "9a9faf270a94fe98adbe28dfcb059a6acbc6d5f3d5f8da7a3e9a51c57e18fe60",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, prompts: list[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for prompt in prompts:
            f.write(json.dumps({"input": prompt}, ensure_ascii=False) + "\n")


def prepare_vidprom(data_dir: str | Path) -> Path:
    """Download the pinned VidProM prompt list and write verified train/test/eval_media splits."""
    from huggingface_hub import hf_hub_download

    root = Path(data_dir) / "vidprom-extended"
    prompt_dir = root / "prompts"
    if all((prompt_dir / name).exists() and _sha256(prompt_dir / name) == h for name, h in SPLIT_SHA256.items()):
        return prompt_dir

    raw = Path(hf_hub_download(PROMPT_REPO, PROMPT_FILE, revision=PROMPT_REVISION, local_dir=root / "raw"))
    if _sha256(raw) != PROMPT_SHA256:
        raise RuntimeError(f"{raw} does not match the pinned sha256 {PROMPT_SHA256}")
    prompts = list(dict.fromkeys(line.strip() for line in raw.read_text(encoding="utf-8").splitlines()))
    prompts = [prompt for prompt in prompts if prompt]
    order = list(range(len(prompts)))
    random.Random(PROMPT_SPLIT_SEED).shuffle(order)
    shuffled = [prompts[i] for i in order]
    test = shuffled[:NUM_TEST_PROMPTS]
    splits = {
        "train.jsonl": shuffled[NUM_TEST_PROMPTS:],
        "test.jsonl": test,
        "eval_media.jsonl": test[:NUM_EVAL_TEST_PROMPTS] + DEMO_PROMPTS,
    }
    prompt_dir.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        _write_jsonl(prompt_dir / name, split)
        if _sha256(prompt_dir / name) != SPLIT_SHA256[name]:
            raise RuntimeError(f"{prompt_dir / name} does not match the pinned split sha256")
    return prompt_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare pinned VidProM splits for DMD2 recipes.")
    parser.add_argument("data_dir", help="Dataset root directory (writes <data_dir>/vidprom-extended/prompts/).")
    args = parser.parse_args()
    prepare_vidprom(args.data_dir)


if __name__ == "__main__":
    main()
