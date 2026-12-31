from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import numpy as np
import pytest

from miles.rollout.rm_hub.ocr import OcrScorer


class _StubPaddleOCR:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def ocr(self, img, cls=False):
        idx = self.calls
        self.calls += 1
        return self.responses[idx]


def _make_scorer(responses):
    scorer = OcrScorer.__new__(OcrScorer)
    scorer.ocr = _StubPaddleOCR(responses)
    return scorer


@pytest.mark.parametrize(
    "prompt",
    [
        "draw a cat",
        'a sign that says "unclosed',
        'a sign that says ""',
        'a sign that says "   "',
    ],
)
def test_ocr_scorer_invalid_prompt_returns_zero_without_calling_ocr(prompt):
    scorer = _make_scorer([])
    img = np.zeros((4, 4, 3), dtype=np.uint8)

    rewards = scorer([img], [prompt])

    assert rewards == [0.0]
    assert scorer.ocr.calls == 0


def test_ocr_scorer_scores_valid_prompts_alongside_malformed_ones():
    scorer = _make_scorer(
        [
            [[(None, ("HELLO", 0.99))]],
            [[(None, ("HELO", 0.99))]],
        ]
    )
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    prompts = [
        "no quotes at all",
        'sign reading "hello"',
        'empty target ""',
        'sign reading "hello"',
    ]

    rewards = scorer([img] * 4, prompts)

    assert rewards == pytest.approx([0.0, 1.0, 0.0, 0.8])
    assert scorer.ocr.calls == 2


def test_ocr_scorer_handles_empty_ocr_result_and_length_mismatch():
    scorer = _make_scorer([[]])
    img = np.zeros((4, 4, 3), dtype=np.uint8)

    assert scorer([img], ['sign reading "ok"']) == [0.0]

    with pytest.raises(AssertionError, match="must have the same length"):
        scorer([img], ['sign reading "a"', 'sign reading "b"'])
