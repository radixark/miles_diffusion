"""VideoAlign on the real checkpoint: inputs and bf16 scores match the commit-pinned official VideoReward.

The official code needs transformers 4.45, so it runs in a subprocess with its pins in a directory of their own, on
miles' torch and CUDA; checkpoint, base model and upstream repo are downloaded at pinned revisions. Frames go in as
lists on both sides (frame selection by time is checked on CPU against upstream's smart_nframes).

Covered: input ids, video grid and pixel values equal the official batch (1); each head's normalized score equals
the official raw score normalized (2); the overall score of a right-padded mixed-resolution batch equals the
official batch's (3).
"""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=600,
    suite="stage-b-3-gpu-h200",
    labels=[],
)

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch
from huggingface_hub import snapshot_download

from miles.rollout.rm_hub.videoalign import (
    _BASE_MODEL_REPO,
    _BASE_MODEL_REVISION,
    _CHECKPOINT_FILENAME,
    _CHECKPOINT_REPO,
    _CHECKPOINT_REVISION,
    _MEAN_STD_BY_SCORE_TYPE,
    VideoAlignScorer,
)

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
_OFFICIAL_SCRIPT = _FIXTURES / "videoalign_official_scores.py"
_spec = importlib.util.spec_from_file_location("videoalign_official_scores", _OFFICIAL_SCRIPT)
_official = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_official)

OFFICIAL_PINS = [
    "transformers==4.45.2",
    "tokenizers==0.20.3",
    "huggingface_hub==0.25.2",
    "trl==0.12.2",
    "peft==0.10.0",
]
# tokenizers ships a compiled extension, so the directory is per interpreter and machine as well as per pins
_OVERLAY_KEY = hashlib.sha256(
    " ".join([*OFFICIAL_PINS, sys.implementation.cache_tag, platform.machine()]).encode()
).hexdigest()[:12]
_CACHE = Path.home() / ".cache" / "miles"


def _install_atomically(target: Path, fill) -> Path:
    """Build ``target`` in a staging directory and rename it into place, so an interrupted run leaves nothing."""
    if target.is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=target.name + "_", dir=target.parent))
    fill(staging)
    try:
        staging.rename(target)
    except OSError:  # a concurrent run finished first
        shutil.rmtree(staging, ignore_errors=True)
    return target


def _pip_install_pins(directory: Path) -> None:
    pip = [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(directory)]
    subprocess.run(pip + OFFICIAL_PINS, check=True)


def _clone_official_repo(directory: Path) -> None:
    subprocess.run(
        ["git", "clone", "--quiet", "https://github.com/KwaiVGI/VideoAlign.git", str(directory)], check=True
    )
    subprocess.run(["git", "-C", str(directory), "checkout", "--quiet", _official.OFFICIAL_REVISION], check=True)


@pytest.fixture(scope="module")
def paths():
    return {
        "checkpoint_dir": snapshot_download(_CHECKPOINT_REPO, revision=_CHECKPOINT_REVISION),
        "model": snapshot_download(_BASE_MODEL_REPO, revision=_BASE_MODEL_REVISION),
        "repo": str(
            _install_atomically(_CACHE / f"videoalign_repo_{_official.OFFICIAL_REVISION[:12]}", _clone_official_repo)
        ),
        "overlay": str(_install_atomically(_CACHE / f"videoalign_official_{_OVERLAY_KEY}", _pip_install_pins)),
    }


@pytest.fixture(scope="module")
def official_scores(paths, tmp_path_factory):
    out = tmp_path_factory.mktemp("videoalign_official") / "scores.json"
    pythonpath = os.pathsep.join(filter(None, [paths["overlay"], os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [
            sys.executable,
            str(_OFFICIAL_SCRIPT),
            "--repo-dir",
            paths["repo"],
            "--checkpoint-dir",
            paths["checkpoint_dir"],
            "--model-path",
            paths["model"],
            "--output",
            str(out),
        ],
        env={**os.environ, "PYTHONPATH": pythonpath},
        check=True,
    )
    scores = json.loads(out.read_text())
    assert scores["versions"]["transformers"] == "4.45.2"
    return scores


def _frames(sample):
    return _official.make_video(sample["width"], sample["height"], sample["frames"], sample["offset"])


@pytest.fixture(scope="module")
def scorer(paths, official_scores):
    # built after the official subprocess has exited, so the two models never share the GPU
    return VideoAlignScorer(
        device="cuda",
        model_path=paths["model"],
        checkpoint_path=str(Path(paths["checkpoint_dir"]) / _CHECKPOINT_FILENAME),
        score_type="overall",
    )


def _normalized(raw: list[float], score_type: str) -> float:
    mean, std = _MEAN_STD_BY_SCORE_TYPE[score_type]
    # float32 tensors on both sides, as the scorer normalizes
    return float((torch.tensor(raw) - torch.tensor([mean])) / torch.tensor([std]))


def _scores(scorer, score_type, prompts, videos) -> list[float]:
    scorer.score_type = score_type
    try:
        return scorer(prompts, videos)
    finally:
        scorer.score_type = "overall"


def test_inputs_match_official(official_scores, scorer):
    """A changed rubric byte, token id, resize or temporal repack changes what the model sees."""
    for sample in official_scores["samples"]:
        inputs = scorer.build_inputs([sample["prompt"]], [_frames(sample)])
        assert inputs["input_ids"][0].tolist() == sample["input_ids"]
        assert inputs["video_grid_thw"][0].tolist() == sample["video_grid_thw"]
        assert list(inputs["pixel_values_videos"].shape) == sample["pixel_values_videos_shape"]
        assert _official._sha256(inputs["pixel_values_videos"]) == sample["pixel_values_videos_sha256"]


@pytest.mark.parametrize("score_type, official_key", [("vq", "VQ"), ("mq", "MQ"), ("ta", "TA")])
def test_each_head_matches_official(official_scores, scorer, score_type, official_key):
    """Reading the wrong reward token, or normalizing with another head's mean and std, moves the score."""
    for sample in official_scores["samples"]:
        (score,) = _scores(scorer, score_type, [sample["prompt"]], [_frames(sample)])
        assert score == _normalized([sample[official_key]], score_type)


def test_padded_batch_overall_matches_official(official_scores, scorer):
    """Right padding and mixed resolutions in one batch must not change any sample's score."""
    samples = official_scores["samples"]
    overall = scorer([s["prompt"] for s in samples], [_frames(s) for s in samples])
    for score, raw in zip(overall, official_scores["batch_scores"], strict=True):
        means, stds = zip(*(_MEAN_STD_BY_SCORE_TYPE[k] for k in ("vq", "mq", "ta")), strict=True)
        assert score == float(((torch.tensor(raw) - torch.tensor(means)) / torch.tensor(stds)).sum())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
