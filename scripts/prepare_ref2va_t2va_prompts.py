"""Extract text-only T2VA prompts from a REF2VA-DATASET ``conditions.jsonl`` file.

Drops ``references`` and ``conditions`` so each output JSONL row holds only ``{"prompt": ..., "metadata": ...}``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_METADATA_KEYS = ("id", "category", "prompt_mode", "aspect_ratio")


def extract_t2va_prompts(conditions_jsonl: Path, output_jsonl: Path) -> int:
    """Write text-only T2VA prompt rows from ``conditions_jsonl`` into ``output_jsonl`` atomically."""
    if not conditions_jsonl.is_file():
        raise FileNotFoundError(f"Input conditions.jsonl not found: {conditions_jsonl}")
    serialized_rows: list[str] = []
    with conditions_jsonl.open(encoding="utf-8") as source_file:
        for line_number, raw_line in enumerate(source_file, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            prompt = record.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Line {line_number} in {conditions_jsonl} has no non-empty 'prompt'")
            row: dict[str, object] = {"prompt": prompt}
            metadata = {key: record[key] for key in _METADATA_KEYS if key in record}
            if metadata:
                row["metadata"] = metadata
            serialized_rows.append(json.dumps(row, ensure_ascii=False) + "\n")
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    staging_path = output_jsonl.with_suffix(output_jsonl.suffix + ".tmp")
    staging_path.write_text("".join(serialized_rows), encoding="utf-8")
    staging_path.replace(output_jsonl)
    return len(serialized_rows)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <conditions.jsonl> <output_train.jsonl>")
    count = extract_t2va_prompts(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Wrote {count} T2VA prompt rows to {sys.argv[2]}")


if __name__ == "__main__":
    main()
