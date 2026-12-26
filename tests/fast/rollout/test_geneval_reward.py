"""GenEval reward plumbing and scoring rule, without the detector and CLIP weights; parity with the official
detections and rewards is tests/fast-gpu/test_geneval_alignment.py.

Mental model (one image sample):

    sample.generated_media.visual (float CFHW, F == 1), sample.metadata {"tag", "include"}
        -> GenEvalRewardActor.score_batch : round -> uint8 RGB
        -> GenEvalScorer.detect           : resize as mmdet -> Mask2Former -> {class: [(box, mask), ...]}
        -> partial_score                  : one term per asked count, colour and position -> mean

Covered: every mmdet parameter lands on a transformers one, with fused projections split and patch merging reordered
(1); detect undoes the resize, scores a mask as mmdet does, and keeps the asked classes above the tag's threshold (2);
images of different sizes score as they do alone, and one without any object scores 0 (3); the reward follows
Flow-GRPO's rule, its quirks included (4); relative_position's margin (5); the colour crop greys out the background
(6); the actor rounds and refuses videos (7); geneval_rm sends each sample's spec to its pool and rejects a row without
one (8); batched_async_rm and weighted_mixture_rm accept geneval (9).
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch

import miles.rollout.rm_hub.geneval as geneval_module
from miles.rollout.rm_hub import batched_async_rm
from miles.rollout.rm_hub.geneval import (
    DetectedObject,
    GenEvalRewardActor,
    GenEvalScorer,
    convert_mmdet_state_dict,
    partial_score,
    relative_position,
)
from miles.rollout.rm_hub.weighted_mixture_rm import parse_weights
from miles.utils.types import GeneratedMedia, Sample

# one pixel row [0, 0.5, 1] per channel; rounding gives 128 in the middle, truncation 127
_ROW = torch.tensor([0.0, 0.5, 1.0]).reshape(1, 1, 1, 3).repeat(3, 1, 1, 1)
_SPEC = {"tag": "single_object", "include": [{"class": "cat", "count": 1}]}


def _obj(xmin: int, ymin: int, xmax: int, ymax: int) -> DetectedObject:
    return DetectedObject((xmin, ymin, xmax, ymax), torch.ones(1, 1, dtype=torch.bool))


_LEFT, _RIGHT = _obj(0, 0, 10, 10), _obj(50, 0, 60, 10)


def _mmdet_state_dict() -> dict[str, torch.Tensor]:
    """mmdet's names for one layer of every kind the checkpoint holds, with small shapes."""
    names = {
        "backbone.patch_embed.projection.weight": 2,
        "backbone.patch_embed.norm.weight": 2,
        "backbone.stages.2.blocks.17.norm1.weight": 2,
        "backbone.stages.2.blocks.17.attn.w_msa.relative_position_bias_table": 2,
        "backbone.stages.2.blocks.17.attn.w_msa.relative_position_index": 2,
        "backbone.stages.2.blocks.17.attn.w_msa.qkv.weight": 6,
        "backbone.stages.2.blocks.17.attn.w_msa.proj.weight": 2,
        "backbone.stages.2.blocks.17.norm2.weight": 2,
        "backbone.stages.2.blocks.17.ffn.layers.0.0.weight": 2,
        "backbone.stages.2.blocks.17.ffn.layers.1.weight": 2,
        "backbone.stages.2.downsample.norm.weight": 8,
        "backbone.norm3.weight": 2,
        "panoptic_head.pixel_decoder.input_convs.1.conv.weight": 2,
        "panoptic_head.pixel_decoder.input_convs.1.gn.weight": 2,
        "panoptic_head.pixel_decoder.encoder.layers.5.attentions.0.sampling_offsets.weight": 2,
        "panoptic_head.pixel_decoder.encoder.layers.5.ffns.0.layers.0.0.weight": 2,
        "panoptic_head.pixel_decoder.encoder.layers.5.ffns.0.layers.1.weight": 2,
        "panoptic_head.pixel_decoder.encoder.layers.5.norms.0.weight": 2,
        "panoptic_head.pixel_decoder.encoder.layers.5.norms.1.weight": 2,
        "panoptic_head.pixel_decoder.level_encoding.weight": 2,
        "panoptic_head.pixel_decoder.lateral_convs.0.conv.weight": 2,
        "panoptic_head.pixel_decoder.lateral_convs.0.gn.weight": 2,
        "panoptic_head.pixel_decoder.output_convs.0.conv.weight": 2,
        "panoptic_head.pixel_decoder.output_convs.0.gn.weight": 2,
        "panoptic_head.pixel_decoder.mask_feature.weight": 2,
        "panoptic_head.transformer_decoder.layers.8.attentions.0.attn.in_proj_weight": 6,
        "panoptic_head.transformer_decoder.layers.8.attentions.0.attn.out_proj.weight": 2,
        "panoptic_head.transformer_decoder.layers.8.attentions.1.attn.in_proj_bias": 6,
        "panoptic_head.transformer_decoder.layers.8.attentions.1.attn.out_proj.weight": 2,
        "panoptic_head.transformer_decoder.layers.8.ffns.0.layers.0.0.weight": 2,
        "panoptic_head.transformer_decoder.layers.8.ffns.0.layers.1.weight": 2,
        "panoptic_head.transformer_decoder.layers.8.norms.0.weight": 2,
        "panoptic_head.transformer_decoder.layers.8.norms.1.weight": 2,
        "panoptic_head.transformer_decoder.layers.8.norms.2.weight": 2,
        "panoptic_head.transformer_decoder.post_norm.weight": 2,
        "panoptic_head.query_embed.weight": 2,
        "panoptic_head.query_feat.weight": 2,
        "panoptic_head.level_embed.weight": 2,
        "panoptic_head.cls_embed.weight": 2,
        "panoptic_head.mask_embed.0.weight": 2,
        "panoptic_head.mask_embed.2.weight": 2,
        "panoptic_head.mask_embed.4.weight": 2,
    }
    return {name: torch.arange(size, dtype=torch.float32) for name, size in names.items()}


def test_converted_mmdet_keys_exist_in_the_transformers_model():
    with torch.device("meta"):
        model = geneval_module._build_detector()
    converted = convert_mmdet_state_dict(_mmdet_state_dict())

    assert set(converted) <= set(model.state_dict())
    # the index buffer is dropped, two fused projections become three each; cross-attention stays fused in both
    assert len(converted) == len(_mmdet_state_dict()) - 1 + 2 * 2


def test_conversion_splits_projections_and_reorders_patch_merging():
    converted = convert_mmdet_state_dict(_mmdet_state_dict())

    attention = "model.pixel_level_module.encoder.swin.encoder.layers.2.blocks.17.attention"
    assert [converted[f"{attention}.{name}_proj.weight"].tolist() for name in "qkv"] == [[0, 1], [2, 3], [4, 5]]
    decoder_layer = "model.transformer_module.decoder.layers.8"
    assert converted[f"{decoder_layer}.self_attn.v_proj.bias"].tolist() == [4, 5]
    assert converted[f"{decoder_layer}.cross_attn.in_proj_weight"].tolist() == [0, 1, 2, 3, 4, 5]
    # mmdet: channel 0's patch (0,0), (0,1), (1,0), (1,1), then channel 1's; transformers: both channels of
    # (0,0), (1,0), (0,1), (1,1)
    merging = converted["model.pixel_level_module.encoder.swin.encoder.layers.2.downsample.norm.weight"]
    assert merging.tolist() == [0, 4, 2, 6, 1, 5, 3, 7]


def _scorer_with(detector) -> GenEvalScorer:
    scorer = GenEvalScorer.__new__(GenEvalScorer)
    torch.nn.Module.__init__(scorer)
    scorer.device = torch.device("cpu")
    scorer.detector = detector
    scorer.register_buffer("pixel_mean", torch.zeros(3, 1, 1))
    scorer.register_buffer("pixel_std", torch.ones(3, 1, 1))
    return scorer


def _fake_detector(objects: list[tuple[str, float, tuple[slice, slice]]], seen: list | None = None):
    """A detector that finds ``(class, class probability, mask region at 1/4 of its input)`` in every image."""

    def forward(pixel_values):
        if seen is not None:
            seen.append(pixel_values)
        batch, _, height, width = pixel_values.shape
        class_logits = torch.full((batch, 100, 81), -30.0)
        class_logits[..., 80] = 0.0
        mask_logits = torch.full((batch, 100, height // 4, width // 4), -30.0)
        for query, (name, prob, region) in enumerate(objects):
            class_logits[:, query, geneval_module._CLASS_INDEX[name]] = float(np.log(prob / (1 - prob)))
            mask_logits[:, query][(slice(None), *region)] = 30.0
        return SimpleNamespace(class_queries_logits=class_logits, masks_queries_logits=mask_logits)

    return forward


def test_detect_returns_the_asked_objects_in_image_pixels():
    seen = []
    # A 300 x 400 image is resized to 800 x 1067 and padded to 800 x 1088, so the masks are 200 x 272.
    left_half = (slice(None), slice(0, 100))
    scorer = _scorer_with(
        _fake_detector(
            [("cat", 0.5, left_half), ("cat", 0.8, left_half), ("cat", 0.2, left_half), ("dog", 0.9, left_half)], seen
        )
    )
    image = np.full((300, 400, 3), 7, dtype=np.uint8)

    (detected,) = scorer.detect([image], [_SPEC])

    (pixels,) = seen
    assert pixels.shape == (1, 3, 800, 1088)
    assert pixels[..., :1067].unique().tolist() == [7] and pixels[..., 1067:].unique().tolist() == [128]
    # the unasked dog and the cat below 0.3 are dropped
    assert set(detected) == {"cat"} and len(detected["cat"]) == 2
    for box, mask in detected["cat"]:
        assert mask.shape == (300, 400)
        # 400 of the 1067 resized columns are 150 image columns
        assert box == (0, 0, 150, 300)


def test_detect_applies_the_counting_threshold_and_the_object_limit():
    everywhere = (slice(None), slice(None))
    scorer = _scorer_with(_fake_detector([("cat", 0.95, everywhere)] * 20 + [("cat", 0.8, everywhere)] * 20))
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    counting, single = scorer.detect([image, image], [{**_SPEC, "tag": "counting"}, _SPEC])
    assert len(counting["cat"]) == len(single["cat"]) == 16

    scorer.detector = _fake_detector([("cat", 0.95, everywhere), ("cat", 0.8, everywhere)])
    counting, single = scorer.detect([image, image], [{**_SPEC, "tag": "counting"}, _SPEC])
    assert len(counting["cat"]) == 1 and len(single["cat"]) == 2


def test_a_mask_score_lowers_the_detection_score():
    """mmdet scores an instance by its class probability times the mean probability inside its mask."""

    def forward(pixel_values):
        out = _fake_detector([("cat", 0.5, (slice(None), slice(None)))])(pixel_values)
        out.masks_queries_logits[:, 0] = 0.1  # probability 0.525 everywhere: 0.5 * 0.525 < 0.3
        return out

    (detected,) = _scorer_with(forward).detect([np.zeros((64, 64, 3), dtype=np.uint8)], [_SPEC])

    assert detected == {}


def test_an_image_without_any_object_scores_zero():
    scorer = _scorer_with(_fake_detector([]))
    asks_color = {"tag": "colors", "include": [{"class": "cat", "count": 1, "color": "red"}]}

    assert scorer([np.zeros((64, 64, 3), dtype=np.uint8)], [asks_color]) == [0.0]


def test_mixed_sizes_are_scored_one_size_per_forward():
    seen = []
    scorer = _scorer_with(_fake_detector([("cat", 0.9, (slice(None), slice(None)))], seen))
    square, wide = np.zeros((64, 64, 3), dtype=np.uint8), np.zeros((64, 128, 3), dtype=np.uint8)
    two_cats = {"tag": "counting", "include": [{"class": "cat", "count": 2}]}

    scores = scorer([square, wide, square], [_SPEC, _SPEC, {**two_cats, "tag": "two_object"}])

    assert scores == [1.0, 1.0, 0.5]
    assert [tuple(pixels.shape) for pixels in seen] == [(2, 3, 800, 800), (1, 3, 672, 1344)]


@pytest.mark.parametrize(
    "include, detected, expected",
    [
        pytest.param([{"class": "cat", "count": 1}], {"cat": [_LEFT]}, 1.0, id="right count"),
        pytest.param([{"class": "cat", "count": 2}], {"cat": [_LEFT]}, 0.5, id="one of two"),
        pytest.param([{"class": "cat", "count": 1}], {"cat": [_LEFT] * 4}, -2.0, id="extra objects go below 0"),
        pytest.param([{"class": "cat", "count": 1, "color": "red"}], {"cat": [_LEFT]}, 1.0, id="right colour"),
        pytest.param([{"class": "cat", "count": 1, "color": "blue"}], {"cat": [_LEFT]}, 0.5, id="wrong colour"),
        pytest.param([{"class": "cat", "count": 1, "color": "red"}], {}, 0.0, id="no object to colour"),
        pytest.param(
            [{"class": "dog", "count": 1}, {"class": "cat", "count": 1, "position": ["left of", 0]}],
            {"cat": [_LEFT], "dog": [_RIGHT]},
            1.0,
            id="right position",
        ),
        pytest.param(
            [{"class": "dog", "count": 1}, {"class": "cat", "count": 1, "position": ["right of", 0]}],
            {"cat": [_LEFT], "dog": [_RIGHT]},
            0.75,
            id="wrong position adds 0 and 1",
        ),
        pytest.param(
            [{"class": "dog", "count": 1}, {"class": "cat", "count": 1, "position": ["left of", 0]}],
            {"cat": [_LEFT]},
            1 / 3,
            id="no target",
        ),
    ],
)
def test_partial_score_follows_the_flow_grpo_rule(include, detected, expected):
    assert partial_score(include, detected, lambda _name, objects: ["red"] * len(objects)) == pytest.approx(expected)


@pytest.mark.parametrize(
    "box, relations",
    [
        ((0, 0, 10, 10), {"left of"}),
        ((100, 0, 110, 10), {"right of"}),
        ((50, -40, 60, -30), {"above"}),
        ((100, 50, 110, 60), {"right of", "below"}),
        # 2 px apart: within 0.1 of the two widths
        ((52, 0, 62, 10), set()),
    ],
)
def test_relative_position(box, relations):
    assert relative_position(box, _RIGHT.box) == relations


def test_colour_crops_grey_out_the_background():
    crops = []
    scorer = _scorer_with(None)
    scorer.clip_transform = lambda crop: crops.append(np.asarray(crop)) or torch.zeros(1)
    # the second colour embedding matches the image feature
    scorer.clip = SimpleNamespace(
        get_image_features=lambda pixel_values: SimpleNamespace(pooler_output=torch.tensor([[0.0, 1.0]]))
    )
    scorer._color_embeddings = {"cat": torch.tensor([[1.0, 0.0], [0.0, 1.0]])}
    image = np.full((4, 4, 3), 200, dtype=np.uint8)
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[1, 1] = mask[2, 2] = True

    assert scorer.classify_colors(image, "cat", [DetectedObject((1, 1, 3, 3), mask)]) == ["orange"]
    assert crops[0][..., 0].tolist() == [[200, 153], [153, 200]]


def _actor_with(scorer) -> GenEvalRewardActor:
    actor = GenEvalRewardActor.__new__(GenEvalRewardActor)
    actor.scorer = scorer
    return actor


def test_actor_rounds_when_quantising_and_rejects_videos():
    actor = _actor_with(lambda images, specs: [float(image[0, 1, 0]) for image in images])

    assert actor.score_batch([GeneratedMedia(visual=_ROW)], [_SPEC]) == [128.0]
    with pytest.raises(ValueError, match="images only, got 2 frames"):
        actor.score_batch([GeneratedMedia(visual=torch.cat([_ROW, _ROW], dim=1))], [_SPEC])


@pytest.mark.asyncio
async def test_geneval_rm_sends_each_samples_spec(monkeypatch):
    pool = AsyncMock()
    pool.score.return_value = ([0.75], 3)
    monkeypatch.setattr(geneval_module, "AsyncGenEvalPool", lambda args: pool)
    sample = Sample(prompt="a photo of a cat", generated_output=_ROW, metadata={**_SPEC, "rm_type": "geneval"})

    assert await geneval_module.geneval_rm(Namespace(), [sample]) == [0.75]
    (outputs, specs), _ = pool.score.await_args
    assert torch.equal(outputs[0].visual, _ROW) and specs == [_SPEC]
    assert sample.reward_max_queue_depth == {"geneval": 3.0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata, message",
    [
        ({}, "expected objects from each prompt row's --metadata-key"),
        ('{"tag": "colors"}', "expected objects from each prompt row's --metadata-key"),
        *(
            ({"tag": "position", "include": [{"class": "dog", "count": 1}, clause]}, "not a GenEval clause")
            for clause in (
                {"class": "mouse", "count": 1},
                {"class": "cat"},
                {"class": "cat", "count": 0},
                {"class": "cat", "count": 1, "color": "gray"},
                {"class": "cat", "count": 1, "position": ["behind", 0]},
                {"class": "cat", "count": 1, "position": ["above", 1]},
            )
        ),
    ],
)
async def test_geneval_rm_rejects_a_row_it_cannot_score(monkeypatch, metadata, message):
    monkeypatch.setattr(geneval_module, "AsyncGenEvalPool", lambda args: AsyncMock())

    with pytest.raises(ValueError, match=message):
        await geneval_module.geneval_rm(Namespace(), [Sample(prompt="a photo of a cat", metadata=metadata)])


@pytest.mark.asyncio
async def test_batched_async_rm_uses_geneval_batch_fast_path(monkeypatch):
    geneval_rm = AsyncMock(return_value=[1.0, 0.5])
    monkeypatch.setattr(geneval_module, "geneval_rm", geneval_rm)
    args = Namespace(
        custom_rm_path=None, rm_type="geneval", reward_weights_by_stream_view={"visual": {"geneval": 1.0}}
    )
    samples = [Sample(index=3), Sample(index=1)]

    assert await batched_async_rm(args, samples) == [{"geneval": 1.0, "visual": 1.0}, {"geneval": 0.5, "visual": 0.5}]
    geneval_rm.assert_awaited_once_with(args, samples)


def test_weighted_mixture_accepts_geneval():
    assert parse_weights("geneval=0.5,pickscore=0.5") == [("geneval", 0.5), ("pickscore", 0.5)]
