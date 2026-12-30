"""Shared VidProM prompt preparation skips already-verified splits and rejects corrupted downloads."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import hashlib
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "prepare_vidprom.py"
spec = importlib.util.spec_from_file_location(SCRIPT.stem, SCRIPT)
prepare_vidprom_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_vidprom_mod)


def test_prepare_vidprom_reuses_verified_splits_without_downloading(tmp_path, monkeypatch):
    """When all split files already match their pinned hashes, no Hub download runs."""
    prompt_dir = tmp_path / "vidprom-extended" / "prompts"
    prompt_dir.mkdir(parents=True)
    hashes = {}
    for name in prepare_vidprom_mod.SPLIT_SHA256:
        content = f"{name}\n".encode()
        (prompt_dir / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(prepare_vidprom_mod, "SPLIT_SHA256", hashes)

    def _must_not_download(*args, **kwargs):
        raise AssertionError("hf_hub_download must not run when splits match pinned hashes")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _must_not_download)
    assert prepare_vidprom_mod.prepare_vidprom(tmp_path) == prompt_dir


def test_prepare_vidprom_rejects_corrupted_raw_download(tmp_path, monkeypatch):
    """A raw prompt file whose sha256 disagrees with the pinned hash must fail before splitting."""
    raw = tmp_path / "corrupt.txt"
    raw.write_text("not the pinned file\n", encoding="utf-8")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: str(raw))
    with pytest.raises(RuntimeError, match="pinned sha256"):
        prepare_vidprom_mod.prepare_vidprom(tmp_path)
