"""GenEval on the real checkpoints: the detector loaded into transformers and the rewards match the official code.

The reference is tests/fixtures/geneval_reference.json, recorded with the official mmdet 2 code by
tests/fixtures/gen_geneval_reference.py on COCO val2017 photos, which this test downloads.

Covered: the same objects at the same boxes, best score first (1); the same rewards for every kind of check, met and
unmet, with the images scored one by one and as one batch of mixed sizes (2).
"""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=180, suite="stage-b-3-gpu-h200", labels=[])

import hashlib
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from miles.rollout.rm_hub.geneval import GenEvalScorer

_REFERENCE = Path(__file__).resolve().parents[1] / "fixtures" / "geneval_reference.json"
_IMAGE_URL = "http://images.cocodataset.org/val2017/{}.jpg"
# The official detector's boxes move by a pixel between devices.
_BOX_ATOL = 2.0


@pytest.fixture(scope="module")
def scorer():
    return GenEvalScorer(device="cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def reference():
    return json.loads(_REFERENCE.read_text())


@pytest.fixture(scope="module")
def images(reference):
    images = []
    for sample in reference:
        content = urllib.request.urlopen(_IMAGE_URL.format(sample["image"]), timeout=60).read()
        assert hashlib.sha256(content).hexdigest() == sample["sha256"]
        images.append(np.asarray(Image.open(io.BytesIO(content)).convert("RGB")))
    return images


def test_detections_match_official(scorer, reference, images):
    for sample, image in zip(reference, images, strict=True):
        detected = scorer.detect([image], [sample["spec"]])[0]
        for class_name, official in sample["boxes"].items():
            boxes = [obj.box for obj in detected.get(class_name, [])]
            assert len(boxes) == len(official), (sample["image"], class_name)
            np.testing.assert_allclose(boxes, np.array(official)[:, :4], rtol=0, atol=_BOX_ATOL)


def test_rewards_match_official(scorer, reference, images):
    specs = [sample["spec"] for sample in reference]
    official = [sample["reward"] for sample in reference]
    assert [scorer([image], [spec])[0] for image, spec in zip(images, specs, strict=True)] == pytest.approx(official)
    assert scorer(images, specs) == pytest.approx(official)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
