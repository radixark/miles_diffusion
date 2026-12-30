"""REF2VA-DATASET conversion to MAGI-2 Ref2VA rows rewrites slot tags and validates media paths."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "prepare_ref2va_magi2.py"
spec = importlib.util.spec_from_file_location(SCRIPT.stem, SCRIPT)
prepare_ref2va_magi2_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_ref2va_magi2_mod)


def _touch_media(root: Path, relative_path: str) -> str:
    target = root / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"stub")
    return relative_path


def test_convert_ref2va_dataset_rewrites_all_modalities_and_paired_video_audio(tmp_path):
    """Image, video, standalone audio, and paired video_audio map to sequential ref_N slots with relative URIs."""
    img_path = _touch_media(tmp_path, "media/s1/ref_0.png")
    aud_path = _touch_media(tmp_path, "media/s1/ref_1.wav")
    vid_path = _touch_media(tmp_path, "media/s2/ref_0.mp4")
    vid_aud_path = _touch_media(tmp_path, "media/s3/ref_0.mp4")

    conditions_jsonl = tmp_path / "conditions.jsonl"
    output_jsonl = tmp_path / "magi2_ref2va" / "train.jsonl"
    records = [
        {
            "id": "s1",
            "category": "C7",
            "prompt_mode": "six_section",
            "aspect_ratio": "16:9",
            "prompt": "<Subject 1> from <Picture 1> speaks with <Audio 1>.",
            "references": [
                {"tag": "<Picture 1>", "type": "image", "path": img_path, "role": "subject"},
                {"tag": "<Audio 1>", "type": "audio", "path": aud_path, "role": "voice"},
            ],
        },
        {
            "id": "s2",
            "prompt": "Follow the camera motion of <Video 1>.",
            "references": [{"tag": "<Video 1>", "type": "video", "path": vid_path, "role": "action"}],
        },
        {
            "id": "s3",
            "prompt": "Continue <Video 1> keeping the soundtrack of <Audio 1>.",
            "references": [
                {
                    "tag": "<Video 1>",
                    "audio_tag": "<Audio 1>",
                    "type": "video_audio",
                    "path": vid_aud_path,
                    "role": "preceding_shot",
                }
            ],
        },
    ]
    conditions_jsonl.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")

    assert prepare_ref2va_magi2_mod.convert_ref2va_dataset(conditions_jsonl, output_jsonl) == 3
    rows = [json.loads(line) for line in output_jsonl.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {
            "prompt": "<Subject 1> from ref_1 speaks with ref_2.",
            "conditions": [
                {"type": "image", "uri": "../media/s1/ref_0.png", "role": "reference"},
                {"type": "audio", "uri": "../media/s1/ref_1.wav", "role": "reference"},
            ],
            "metadata": {
                "id": "s1",
                "category": "C7",
                "prompt_mode": "six_section",
                "aspect_ratio": "16:9",
            },
        },
        {
            "prompt": "Follow the camera motion of ref_1.",
            "conditions": [{"type": "video", "uri": "../media/s2/ref_0.mp4", "role": "reference"}],
            "metadata": {"id": "s2"},
        },
        {
            "prompt": "Continue ref_1 keeping the soundtrack of ref_1.",
            "conditions": [{"type": "video_audio", "uri": "../media/s3/ref_0.mp4", "role": "reference"}],
            "metadata": {"id": "s3"},
        },
    ]


def test_convert_ref2va_dataset_rejects_missing_files_undeclared_tags_and_empty_refs(tmp_path):
    """Malformed Ref2VA records fail loudly rather than writing invalid rows."""
    img_path = _touch_media(tmp_path, "media/ok/ref_0.png")
    conditions_jsonl = tmp_path / "conditions.jsonl"
    output_jsonl = tmp_path / "magi2_ref2va" / "train.jsonl"

    conditions_jsonl.write_text(
        json.dumps({"id": "empty", "prompt": "plain text", "references": []}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no non-empty 'references'"):
        prepare_ref2va_magi2_mod.convert_ref2va_dataset(conditions_jsonl, output_jsonl)

    conditions_jsonl.write_text(
        json.dumps(
            {
                "id": "missing_file",
                "prompt": "See <Picture 1>.",
                "references": [{"tag": "<Picture 1>", "type": "image", "path": "media/missing.png"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="missing media file"):
        prepare_ref2va_magi2_mod.convert_ref2va_dataset(conditions_jsonl, output_jsonl)

    conditions_jsonl.write_text(
        json.dumps(
            {
                "id": "bad_tag",
                "prompt": "See <Picture 1> and <Video 1>.",
                "references": [{"tag": "<Picture 1>", "type": "image", "path": img_path}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="undeclared reference tag '<Video 1>'"):
        prepare_ref2va_magi2_mod.convert_ref2va_dataset(conditions_jsonl, output_jsonl)

    conditions_jsonl.write_text(
        json.dumps(
            {
                "id": "bad_type",
                "prompt": "See <Picture 1>.",
                "references": [{"tag": "<Picture 1>", "type": "mesh", "path": img_path}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported reference type 'mesh'"):
        prepare_ref2va_magi2_mod.convert_ref2va_dataset(conditions_jsonl, output_jsonl)
