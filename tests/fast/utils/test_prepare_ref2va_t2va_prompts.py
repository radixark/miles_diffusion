"""REF2VA T2VA prompt extraction strips references and rejects rows without a prompt."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "prepare_ref2va_t2va_prompts.py"
spec = importlib.util.spec_from_file_location(SCRIPT.stem, SCRIPT)
prepare_ref2va_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_ref2va_mod)


def test_extract_t2va_prompts_drops_references_and_keeps_metadata(tmp_path):
    """Extracted rows carry only text prompts and selected metadata without reference media."""
    src = tmp_path / "conditions.jsonl"
    dst = tmp_path / "t2va" / "train.jsonl"
    src.write_text(
        json.dumps(
            {
                "id": "sample_0",
                "prompt": "A quiet street at sunrise.",
                "category": "cinematic",
                "prompt_mode": "detailed",
                "aspect_ratio": "16:9",
                "references": [{"type": "image", "uri": "/ref/img.png"}],
                "conditions": [{"role": "reference", "uri": "/ref/img.png"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert prepare_ref2va_mod.extract_t2va_prompts(src, dst) == 1
    (row,) = [json.loads(line) for line in dst.read_text(encoding="utf-8").splitlines()]
    assert row == {
        "prompt": "A quiet street at sunrise.",
        "metadata": {
            "id": "sample_0",
            "category": "cinematic",
            "prompt_mode": "detailed",
            "aspect_ratio": "16:9",
        },
    }


def test_extract_t2va_prompts_rejects_missing_prompt(tmp_path):
    """A malformed row without a non-empty prompt fails loudly instead of writing an empty sample."""
    src = tmp_path / "conditions.jsonl"
    src.write_text(json.dumps({"id": "bad", "prompt": "   "}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Line 1"):
        prepare_ref2va_mod.extract_t2va_prompts(src, tmp_path / "train.jsonl")
