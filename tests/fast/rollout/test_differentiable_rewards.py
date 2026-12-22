"""PickScore and HPS on float image tensors against the rollout scorers on the same pictures.

    uint8 image --PIL--> scorer.forward -------------------------> float   (rollout reward)
    uint8 / 255 --tensor, requires_grad--> Differentiable*.forward --> tensor --> d score / d image

Both classes share their model and scoring code, so what is compared is the image path: resize, crop or pad, normalize.
HPS shares that path too; PickScore's is the CLIP processor's, rewritten on tensors, so its pixels are compared as well.
The CLIP models are tiny and randomly initialized.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])

import copy

import numpy as np
import pytest
import torch
from open_clip.model import CLIP
from PIL import Image
from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel

from miles.rollout.rm_hub.hps import DifferentiableHPS, HPSScorer, _HPSImageTransform
from miles.rollout.rm_hub.pickscore import DifferentiablePickScore, PickScoreScorer

PROMPTS = ["a dog", "a cat"]
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def _token_ids(prompts):
    # Any fixed prompt-dependent ids do; 63 is the end token CLIP pools at.
    return torch.tensor([[1, len(prompt), ord(prompt[2]) % 50, 63] for prompt in prompts])


class _Processor:
    def __init__(self):
        self.image_processor = CLIPImageProcessor(
            size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}, image_mean=MEAN, image_std=STD
        )

    def __call__(self, text=None, images=None, **kwargs):
        if images is not None:
            return self.image_processor(images=images, return_tensors="pt")
        ids = _token_ids(text)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def _pickscore():
    torch.manual_seed(0)
    layer = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2)
    config = CLIPConfig(
        text_config=dict(vocab_size=64, max_position_embeddings=77, eos_token_id=63, bos_token_id=1, **layer),
        vision_config=dict(image_size=32, patch_size=8, **layer),
        projection_dim=16,
    )
    scorer = PickScoreScorer.__new__(PickScoreScorer)
    torch.nn.Module.__init__(scorer)
    scorer.device = torch.device("cpu")
    scorer.processor = _Processor()
    scorer.model = CLIPModel(config).eval()
    return scorer, DifferentiablePickScore


def _hps():
    torch.manual_seed(0)
    scorer = HPSScorer.__new__(HPSScorer)
    torch.nn.Module.__init__(scorer)
    scorer.device = torch.device("cpu")
    scorer.model = CLIP(
        embed_dim=16,
        vision_cfg=dict(image_size=32, patch_size=8, width=32, layers=2, head_width=16),
        text_cfg=dict(vocab_size=64, context_length=4, width=32, heads=2, layers=2),
        output_dict=True,
    ).eval()
    scorer.preprocess = _HPSImageTransform((32, 32), MEAN, STD)
    scorer.tokenizer = _token_ids
    return scorer, DifferentiableHPS


def _pictures(height, width):
    """Smooth pictures: the processor's rounding to uint8 after the resize barely moves their score."""
    y, x = np.mgrid[0:height, 0:width] / 64
    pictures = []
    for phase in (0.0, 1.0):
        channels = [np.sin(3 * x + phase + c) * np.cos(2 * y - c) for c in range(3)]
        pictures.append(((np.stack(channels, axis=-1) + 1) * 127.5).round().astype(np.uint8))
    return pictures


@pytest.mark.parametrize("make", [_pickscore, _hps])
@pytest.mark.parametrize(("height", "width"), [(64, 64), (64, 96), (96, 64)])
def test_the_score_is_the_rollout_scorers(make, height, width):
    scorer, differentiable_cls = make()
    differentiable = copy.copy(scorer)
    differentiable.__class__ = differentiable_cls
    pictures = _pictures(height, width)
    images = torch.stack([torch.from_numpy(p).permute(2, 0, 1) for p in pictures]).float() / 255
    images.requires_grad_()

    scores = differentiable(PROMPTS, images)

    expected = torch.tensor(scorer(PROMPTS, [Image.fromarray(picture) for picture in pictures]))
    assert scores.shape == (2,) and scores.dtype == torch.float32
    torch.testing.assert_close(scores.detach(), expected, atol=2e-3, rtol=0)
    # the two pictures score further apart than the tolerance, so the comparison can fail
    assert (expected[0] - expected[1]).abs() > 5e-3

    # each score's gradient reaches its own image only
    gradient = torch.autograd.grad(scores[0], images)[0]
    assert gradient[0].abs().sum() > 0
    assert gradient[1].abs().sum() == 0


@pytest.mark.parametrize(("height", "width"), [(64, 64), (64, 96), (96, 64), (64, 94), (94, 64)])
def test_pickscore_pixels_are_the_clip_processors(monkeypatch, height, width):
    """On noise, another resize filter, no antialiasing or a shifted crop moves pixels far beyond the rounding.

    94 resizes to 47: the odd margin of 15 is where a crop that rounds its offset differs from the processor's.
    """
    scorer, _ = _pickscore()
    seen = {}
    monkeypatch.setattr(DifferentiablePickScore, "_score", lambda self, prompts, inputs: seen.update(inputs))
    picture = np.random.default_rng(0).integers(64, 192, (height, width, 3), dtype=np.uint8)

    differentiable = copy.copy(scorer)
    differentiable.__class__ = DifferentiablePickScore
    differentiable(["a dog"], torch.from_numpy(picture).permute(2, 0, 1)[None].float() / 255)

    expected = scorer.processor(images=[Image.fromarray(picture)])["pixel_values"]
    # one uint8 step is 0.015 after the normalization
    torch.testing.assert_close(seen["pixel_values"], expected, atol=0.03, rtol=0)
