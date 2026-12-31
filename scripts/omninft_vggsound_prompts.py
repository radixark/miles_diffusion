"""Pinned OmniNFT VGGSound 20K audio-video prompt splits for T2VA RL recipes.

Downloads the pinned ``zghhui/OmniNFT`` VGGSound manifests (the exact splits used by DiffusionART's H3
post-training recipes) and converts each ``(prompt_av, prompt_v, prompt_a)`` triple into Miles' JSONL format:
  - ``input``: ``prompt_av`` (full audio-visual prompt fed to the generator)
  - ``metadata.video_prompt``: ``prompt_v`` (visual-only reward text)
  - ``metadata.audio_prompt``: ``prompt_a`` (concise audio-only reward text for CLAP's 77-token text tower)

Builds four files under ``<data_dir>/omninft-vggsound/prompts/``:
  - ``train.jsonl``: 19,487 rows (``train_metadata_20k.jsonl``)
  - ``test.jsonl``: 16 rows (``test_metadata.jsonl``)
  - ``arena.jsonl``: 18 rows (``test_metadata_arena.jsonl``, VerseBench bilingual AV eval)
  - ``eval_media.jsonl``: 34 rows (``test.jsonl`` + ``arena.jsonl``)
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

OMNINFT_REVISION = "fb9237f6e74edf0d0f2a683f4d975b79fde588fe"
OMNINFT_BASE_URL = f"https://raw.githubusercontent.com/zghhui/OmniNFT/{OMNINFT_REVISION}/dataset/vggsound"

RAW_SPLITS: dict[str, tuple[str, str, int]] = {
    "train": (
        "train_metadata_20k.jsonl",
        "e2b3629e4aa729bb91b780c5933f49e2044e603f38ea3c730e5ee99313d3db66",
        19487,
    ),
    "test": (
        "test_metadata.jsonl",
        "4c5c47856856e8896c90ea0edb3656cee051f9e93f0f78867350a2bba1d63fb8",
        16,
    ),
    "arena": (
        "test_metadata_arena.jsonl",
        "15e9acd3ca9ff861a98a4963b6027d978278b40572a51ba5f75138c057457eb8",
        18,
    ),
}
NUM_EVAL_PROMPTS = 34


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_if_missing(url: str, dest: Path, expected_sha256: str) -> None:
    if dest.exists() and _sha256(dest) == expected_sha256:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    actual = _sha256(tmp)
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name} sha256 mismatch: expected {expected_sha256}, got {actual}")
    tmp.replace(dest)


def _convert_rows(raw_path: Path, split: str, expected_count: int) -> list[dict]:
    rows: list[dict] = []
    with open(raw_path, encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            for key in ("prompt_av", "prompt_v", "prompt_a"):
                value = item.get(key)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{raw_path}:{line_idx + 1} missing non-empty {key!r}")
            rows.append(
                {
                    "input": item["prompt_av"],
                    "metadata": {
                        "index": item.get("idx", line_idx),
                        "category": item.get("category") or item.get("set") or split,
                        "video_prompt": item["prompt_v"],
                        "audio_prompt": item["prompt_a"],
                    },
                }
            )
    if len(rows) != expected_count:
        raise RuntimeError(f"{raw_path} expected {expected_count} rows, got {len(rows)}")
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def prepare_omninft_vggsound_prompts(data_dir: str) -> str:
    """Download the pinned OmniNFT VGGSound splits and convert them; returns the prompts directory."""
    root = Path(data_dir) / "omninft-vggsound"
    raw_dir = root / "raw"
    prompt_dir = root / "prompts"
    expected_outputs = ("train.jsonl", "test.jsonl", "arena.jsonl", "eval_media.jsonl")

    for filename, sha, _ in RAW_SPLITS.values():
        _download_if_missing(f"{OMNINFT_BASE_URL}/{filename}", raw_dir / filename, sha)

    if all((prompt_dir / name).is_file() for name in expected_outputs):
        return str(prompt_dir)

    prompt_dir.mkdir(parents=True, exist_ok=True)
    converted: dict[str, list[dict]] = {}
    for split, (filename, _, count) in RAW_SPLITS.items():
        converted[split] = _convert_rows(raw_dir / filename, split, count)
        _write_jsonl(prompt_dir / f"{split}.jsonl", converted[split])
    _write_jsonl(prompt_dir / "eval_media.jsonl", converted["test"] + converted["arena"])
    return str(prompt_dir)
