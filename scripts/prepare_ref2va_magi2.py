"""Convert a REF2VA-DATASET ``conditions.jsonl`` file into MAGI-2 Ref2VA rollout rows.

Rewrites H3-style reference tags (``<Picture N>``, ``<Video N>``, ``<Audio N>``) in each prompt to
MAGI-2's sequential reference slots (``ref_1``, ``ref_2``, ...) in declaration order. A ``video_audio``
reference carries a video and its paired soundtrack in a single MAGI-2 slot, so both its ``tag`` and
``audio_tag`` map to the same ``ref_N``. Media URIs are stored relative to the output JSONL directory.

Usage:
    python3 scripts/prepare_ref2va_magi2.py <conditions.jsonl> <output_train.jsonl>
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

_METADATA_KEYS = ("id", "category", "prompt_mode", "aspect_ratio")
_SUPPORTED_REFERENCE_TYPES = frozenset({"image", "video", "audio", "video_audio"})
_REFERENCE_TAG_PATTERN = re.compile(r"<(?:Picture|Video|Audio) \d+>")


def _convert_record(
    record: dict[str, object],
    *,
    source_dir: Path,
    output_dir: Path,
    line_number: int,
    source_path: Path,
) -> dict[str, object]:
    prompt = record.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Line {line_number} in {source_path} has no non-empty 'prompt'")

    references = record.get("references")
    if not isinstance(references, list) or not references:
        raise ValueError(f"Line {line_number} in {source_path} has no non-empty 'references'")

    slot_by_tag: dict[str, str] = {}
    conditions: list[dict[str, str]] = []
    for ordinal, reference in enumerate(references, start=1):
        if not isinstance(reference, dict):
            raise ValueError(f"Line {line_number} in {source_path} has non-object reference at index {ordinal - 1}")
        ref_type = reference.get("type")
        if ref_type not in _SUPPORTED_REFERENCE_TYPES:
            raise ValueError(
                f"Line {line_number} in {source_path} has unsupported reference type {ref_type!r}; "
                f"expected one of {sorted(_SUPPORTED_REFERENCE_TYPES)}"
            )
        rel_path = reference.get("path")
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise ValueError(f"Line {line_number} in {source_path} reference {ordinal} has no 'path'")
        media_path = (source_dir / rel_path).resolve()
        if not media_path.is_file():
            raise FileNotFoundError(
                f"Line {line_number} in {source_path} references missing media file: {media_path}"
            )

        slot_label = f"ref_{ordinal}"
        tag = reference.get("tag")
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError(f"Line {line_number} in {source_path} reference {ordinal} has no 'tag'")
        if tag in slot_by_tag:
            raise ValueError(f"Line {line_number} in {source_path} declares duplicate reference tag {tag!r}")
        slot_by_tag[tag] = slot_label

        audio_tag = reference.get("audio_tag")
        if audio_tag is not None:
            if not isinstance(audio_tag, str) or not audio_tag.strip():
                raise ValueError(f"Line {line_number} in {source_path} reference {ordinal} has invalid 'audio_tag'")
            if audio_tag in slot_by_tag:
                raise ValueError(
                    f"Line {line_number} in {source_path} declares duplicate reference tag {audio_tag!r}"
                )
            slot_by_tag[audio_tag] = slot_label

        relative_uri = os.path.relpath(media_path, output_dir)
        conditions.append({"type": ref_type, "uri": relative_uri, "role": "reference"})

    def _replace_tag(match: re.Match[str]) -> str:
        matched_tag = match.group(0)
        slot_label = slot_by_tag.get(matched_tag)
        if slot_label is None:
            raise ValueError(
                f"Line {line_number} in {source_path} cites undeclared reference tag {matched_tag!r}; "
                f"declared tags: {sorted(slot_by_tag)}"
            )
        return slot_label

    rewritten_prompt = _REFERENCE_TAG_PATTERN.sub(_replace_tag, prompt)
    row: dict[str, object] = {"prompt": rewritten_prompt, "conditions": conditions}
    metadata = {key: record[key] for key in _METADATA_KEYS if key in record}
    if metadata:
        row["metadata"] = metadata
    return row


def convert_ref2va_dataset(conditions_jsonl: Path, output_jsonl: Path) -> int:
    """Convert ``conditions_jsonl`` into MAGI-2 Ref2VA rows and write ``output_jsonl`` atomically."""
    resolved_source = conditions_jsonl.resolve()
    if not resolved_source.is_file():
        raise FileNotFoundError(f"Input conditions.jsonl not found: {conditions_jsonl}")
    resolved_output = output_jsonl.resolve()
    source_dir = resolved_source.parent
    output_dir = resolved_output.parent

    serialized_rows: list[str] = []
    with resolved_source.open(encoding="utf-8") as source_file:
        for line_number, raw_line in enumerate(source_file, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            row = _convert_record(
                record,
                source_dir=source_dir,
                output_dir=output_dir,
                line_number=line_number,
                source_path=conditions_jsonl,
            )
            serialized_rows.append(json.dumps(row, ensure_ascii=False) + "\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    staging_path = resolved_output.with_suffix(resolved_output.suffix + ".staging")
    staging_path.write_text("".join(serialized_rows), encoding="utf-8")
    staging_path.replace(resolved_output)
    return len(serialized_rows)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <conditions.jsonl> <output_train.jsonl>")
    count = convert_ref2va_dataset(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Wrote {count} MAGI-2 Ref2VA rows to {sys.argv[2]}")


if __name__ == "__main__":
    main()
