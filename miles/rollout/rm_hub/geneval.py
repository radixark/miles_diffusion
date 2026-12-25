"""GenEval reward (djghosh13/geneval): the objects, counts, colours and positions a prompt names, checked in the image.

Mask2Former (Swin-S, COCO instances) finds the objects, CLIP ViT-L/14 names each one's colour, and the reward is the
partial score Flow-GRPO trains on (yifan123/reward-server ``gen_eval.py``, ``evaluate_reward``). The prompt text is
never read: the expected objects come from ``Sample.metadata``, a row of GenEval's own prompt files.

Where the reward server departs from GenEval's own evaluate_images.py, this follows GenEval: the detector gets its
channels in the order it was trained with, CLIP its own activation, and images are not compressed to JPEG first.

The official code runs the detector in mmdet 2 / mmcv 1, which cannot share miles' environment, so the official mmdet
checkpoint is loaded into transformers' Mask2Former and mmdet's resize and instance post-processing are reproduced.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import NamedTuple

import cv2
import numpy as np
import ray
import torch
import torch.nn.functional as F
from PIL import Image

from miles.utils.misc import SingletonMeta
from miles.utils.processing_utils import generated_output_to_rgb_hwc_uint8_frames
from miles.utils.types import GeneratedMedia, Sample

from .core import AsyncRewardActorPool, record_reward_queue_depth

_DETECTOR_URL = (
    "https://download.openmmlab.com/mmdetection/v2.0/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco/"
    "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth"
)
# transformers runs these weights with the QuickGELU they were trained with, as GenEval's pinned open_clip 2.20 does;
# the 2.31 that Flow-GRPO's reward server pins loads them with GELU, which names some colours differently.
_CLIP_MODEL = "openai/clip-vit-large-patch14"

# The detector's classes in checkpoint order, under GenEval's names (its object_names.txt).
_CLASSES = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,"
    "bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,"
    "skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,"
    "cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,"
    "potted plant,bed,dining table,toilet,tv,laptop,computer mouse,tv remote,computer keyboard,cell phone,microwave,"
    "oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush"
).split(",")
_CLASS_INDEX = {name: index for index, name in enumerate(_CLASSES)}
_COLORS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white")
_RELATIONS = ("left of", "right of", "above", "below")
_COLOR_TEMPLATES = (
    "a photo of a {color} {name}",
    "a photo of a {color}-colored {name}",
    "a photo of a {color} object",
)

# GenEval's defaults; an object's position is judged beyond a margin of this fraction of both objects' sizes.
_THRESHOLD = 0.3
_COUNTING_THRESHOLD = 0.9
_MAX_OBJECTS = 16
_POSITION_MARGIN = 0.1
_CROP_BACKGROUND = 0x99

# The detector's mmdet test pipeline and max_per_image.
_SHORT_SIDE, _LONG_SIDE = 800, 1333
_SIZE_DIVISOR = 32
_PAD_VALUE = 128.0
_PIXEL_MEAN = (123.675, 116.28, 103.53)
_PIXEL_STD = (58.395, 57.12, 57.375)
_MAX_CANDIDATES = 100

# mmdet parameter names -> transformers' Mask2FormerForUniversalSegmentation, applied in order.
_KEY_RULES = (
    (r"^backbone\.norm0\.", "model.pixel_level_module.encoder.hidden_states_norms.stage1."),
    (r"^backbone\.norm1\.", "model.pixel_level_module.encoder.hidden_states_norms.stage2."),
    (r"^backbone\.norm2\.", "model.pixel_level_module.encoder.hidden_states_norms.stage3."),
    (r"^backbone\.norm3\.", "model.pixel_level_module.encoder.hidden_states_norms.stage4."),
    (r"^backbone\.patch_embed\.projection\.", "backbone.embeddings.patch_embeddings.projection."),
    (r"^backbone\.patch_embed\.", "backbone.embeddings."),
    (r"^backbone\.stages\.", "backbone.encoder.layers."),
    (r"^backbone\.", "model.pixel_level_module.encoder.swin."),
    (r"\.norm1\.", ".layernorm_before."),
    (r"\.norm2\.", ".layernorm_after."),
    (
        r"\.attn\.w_msa\.relative_position_bias_table$",
        ".attention.relative_position_bias.relative_position_bias_table",
    ),
    (r"\.attn\.w_msa\.proj\.", ".attention.o_proj."),
    (r"\.attn\.w_msa\.qkv\.", ".attention.qkv."),
    (r"\.ffn\.layers\.0\.0\.", ".mlp.fc1."),
    (r"\.ffn\.layers\.1\.", ".mlp.fc2."),
    (r"^panoptic_head\.pixel_decoder\.", "model.pixel_level_module.decoder."),
    (r"\.input_convs\.(\d)\.conv\.", r".input_projections.\1.0."),
    (r"\.input_convs\.(\d)\.gn\.", r".input_projections.\1.1."),
    (r"\.lateral_convs\.0\.conv\.", ".adapter_1.0."),
    (r"\.lateral_convs\.0\.gn\.", ".adapter_1.1."),
    (r"\.output_convs\.0\.conv\.", ".layer_1.0."),
    (r"\.output_convs\.0\.gn\.", ".layer_1.1."),
    (r"\.mask_feature\.", ".mask_projection."),
    (r"\.level_encoding\.weight$", ".level_embed"),
    (r"(\.decoder\.encoder\.layers\.\d)\.attentions\.0\.", r"\1.self_attn."),
    (r"(\.decoder\.encoder\.layers\.\d)\.norms\.0\.", r"\1.self_attn_layer_norm."),
    (r"(\.decoder\.encoder\.layers\.\d)\.norms\.1\.", r"\1.final_layer_norm."),
    (r"^panoptic_head\.transformer_decoder\.", "model.transformer_module.decoder."),
    (r"\.decoder\.post_norm\.", ".decoder.layernorm."),
    (r"\.attentions\.0\.attn\.", ".cross_attn."),
    (r"\.attentions\.1\.attn\.", ".self_attn."),
    (r"\.norms\.0\.", ".cross_attn_layer_norm."),
    (r"\.norms\.1\.", ".self_attn_layer_norm."),
    (r"\.norms\.2\.", ".final_layer_norm."),
    (r"\.ffns\.0\.layers\.0\.0\.", ".fc1."),
    (r"\.ffns\.0\.layers\.1\.", ".fc2."),
    (r"^panoptic_head\.cls_embed\.", "class_predictor."),
    (r"^panoptic_head\.query_embed\.", "model.transformer_module.queries_embedder."),
    (r"^panoptic_head\.query_feat\.", "model.transformer_module.queries_features."),
    (r"^panoptic_head\.level_embed\.", "model.transformer_module.level_embed."),
    (r"^panoptic_head\.mask_embed\.0\.", "model.transformer_module.decoder.mask_predictor.mask_embedder.0.0."),
    (r"^panoptic_head\.mask_embed\.2\.", "model.transformer_module.decoder.mask_predictor.mask_embedder.1.0."),
    (r"^panoptic_head\.mask_embed\.4\.", "model.transformer_module.decoder.mask_predictor.mask_embedder.2.0."),
)
_UNUSED_DETECTOR_KEYS = {
    "model.pixel_level_module.encoder.swin.layernorm.weight",
    "model.pixel_level_module.encoder.swin.layernorm.bias",
    "criterion.empty_weight",
}


class DetectedObject(NamedTuple):
    # xmin, ymin, xmax, ymax in image pixels, the maxima exclusive
    box: tuple[int, int, int, int]
    # bool [H, W] at the image's size
    mask: torch.Tensor


def convert_mmdet_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename mmdet's Mask2Former parameters to transformers' and split its fused query/key/value projections."""
    converted = {}
    for key, value in state_dict.items():
        if key.endswith(".relative_position_index"):
            continue
        if ".downsample." in key:
            # Patch merging: mmdet's unfold lists each channel's 2x2 patch row by row, transformers concatenates the
            # patches column by column, each with all its channels.
            value = value.unflatten(-1, (-1, 4))[..., [0, 2, 1, 3]].transpose(-1, -2).flatten(-2)
        for pattern, replacement in _KEY_RULES:
            key = re.sub(pattern, replacement, key)
        fused = re.search(r"(\.qkv\.|(?<=\.self_attn)\.in_proj_)(weight|bias)$", key)
        if fused is None:
            converted[key] = value
            continue
        for projection, chunk in zip(("q_proj", "k_proj", "v_proj"), value.chunk(3), strict=True):
            converted[f"{key[:fused.start()]}.{projection}.{fused[2]}"] = chunk
    return converted


def _build_detector() -> torch.nn.Module:
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, SwinConfig

    swin_small = SwinConfig(
        embed_dim=96,
        depths=[2, 2, 18, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        out_features=["stage1", "stage2", "stage3", "stage4"],
    )
    return Mask2FormerForUniversalSegmentation(Mask2FormerConfig(backbone_config=swin_small, num_labels=len(_CLASSES)))


def _load_detector(checkpoint_path: str | None) -> torch.nn.Module:
    model = _build_detector()
    if checkpoint_path is None:
        checkpoint = torch.hub.load_state_dict_from_url(
            _DETECTOR_URL, map_location="cpu", check_hash=True, weights_only=True
        )
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(convert_mmdet_state_dict(checkpoint["state_dict"]), strict=False)
    if unexpected or set(missing) != _UNUSED_DETECTOR_KEYS:
        raise RuntimeError(f"the GenEval detector checkpoint does not fit: {missing=}, {unexpected=}")
    return model


def relative_position(box: Sequence[float], target: Sequence[float]) -> set[str]:
    """GenEval's ``relative_position``: where ``box`` lies from ``target``, by their centers."""
    boxes = np.array([box, target], dtype=np.float64).reshape(2, 2, 2)
    offset = boxes[0].mean(axis=0) - boxes[1].mean(axis=0)
    margin = _POSITION_MARGIN * (boxes[:, 1] - boxes[:, 0]).sum(axis=0)
    beyond_margin = np.maximum(np.abs(offset) - margin, 0) * np.sign(offset)
    if np.all(np.abs(beyond_margin) < 1e-3):
        return set()
    dx, dy = beyond_margin / np.linalg.norm(offset)
    relations = {"left of": dx < -0.5, "right of": dx > 0.5, "above": dy < -0.5, "below": dy > 0.5}
    return {relation for relation, holds in relations.items() if holds}


def partial_score(
    include: Sequence[dict],
    detected: dict[str, list[DetectedObject]],
    classify_colors: Callable[[str, list[DetectedObject]], list[str]],
) -> float:
    """Flow-GRPO's training reward: the mean over every count, colour and position the ``include`` clauses ask for.

    A count or colour scores ``1 - |expected - found| / expected``, so many extra objects push it below 0.
    """
    rewards = []
    matched_groups = []
    for clause in include:
        count = clause["count"]
        found = detected.get(clause["class"], [])
        rewards.append(1 - abs(count - len(found)) / count)
        matched = len(found) == count
        if not matched and ("color" in clause or "position" in clause):
            rewards.append(0.0)
        if matched and "color" in clause:
            num_right_color = classify_colors(clause["class"], found).count(clause["color"])
            rewards.append(1 - abs(count - num_right_color) / count)
            matched = num_right_color == count
        if matched and "position" in clause:
            relation, target_index = clause["position"]
            targets = matched_groups[target_index]
            if targets is None:
                matched = False
                rewards.append(0.0)
            else:
                matched = all(
                    relation in relative_position(obj.box, target.box) for obj in found for target in targets
                )
                # A wrong position adds a 0 and this 1, as in the official code: it scores 0.5, not 0.
                rewards.extend([1.0] if matched else [0.0, 1.0])
        matched_groups.append(found if matched else None)
    return sum(rewards) / len(rewards)


class GenEvalScorer(torch.nn.Module):
    """GenEval scorer for RGB uint8 HWC images and their specs (``{"tag": ..., "include": [...]}``)."""

    def __init__(self, *, device: str = "cuda", checkpoint_path: str | None = None) -> None:
        super().__init__()
        from torchvision import transforms
        from transformers import CLIPModel, CLIPTokenizer

        self.device = torch.device(device)
        self.detector = _load_detector(checkpoint_path)
        self.clip = CLIPModel.from_pretrained(_CLIP_MODEL, dtype=torch.float32)
        self.clip_tokenizer = CLIPTokenizer.from_pretrained(_CLIP_MODEL)
        # open_clip's PIL preprocessing, which the official code uses.
        self.clip_transform = transforms.Compose(
            [
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ]
        )
        self.register_buffer("pixel_mean", torch.tensor(_PIXEL_MEAN).view(3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor(_PIXEL_STD).view(3, 1, 1), persistent=False)
        self._color_embeddings: dict[str, torch.Tensor] = {}
        self.to(self.device).eval()

    @torch.no_grad()
    def detect(self, images: Sequence[np.ndarray], specs: Sequence[dict]) -> list[dict[str, list[DetectedObject]]]:
        """Each image's detected objects of the classes its spec names, best score first; the images share one size."""
        height, width = images[0].shape[:2]
        scale = min(_LONG_SIDE / max(height, width), _SHORT_SIDE / min(height, width))
        resized_height, resized_width = int(height * scale + 0.5), int(width * scale + 0.5)
        # cv2's fixed-point bilinear resize, as mmcv does it: torch's rounds differently.
        resized = np.stack(
            [cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR) for image in images]
        )
        pixels = torch.from_numpy(resized).to(self.device).permute(0, 3, 1, 2).float()
        padding = (0, -resized_width % _SIZE_DIVISOR, 0, -resized_height % _SIZE_DIVISOR)
        pixels = F.pad(pixels, padding, value=_PAD_VALUE)
        outputs = self.detector(pixel_values=(pixels - self.pixel_mean) / self.pixel_std)

        # The last class is "no object".
        probs = outputs.class_queries_logits.softmax(dim=-1)[..., :-1]
        class_scores, indices = probs.flatten(1).topk(_MAX_CANDIDATES)
        queries, labels = indices // len(_CLASSES), indices % len(_CLASSES)
        detected = []
        for i, spec in enumerate(specs):
            threshold = _COUNTING_THRESHOLD if spec["tag"] == "counting" else _THRESHOLD
            wanted = {_CLASS_INDEX[clause["class"]]: clause["class"] for clause in spec["include"]}
            # The mask score below is at most 1, so only these candidates can pass the threshold and be scored.
            is_candidate = class_scores[i] > threshold
            is_candidate &= torch.isin(labels[i], torch.tensor(list(wanted), device=self.device))
            logits = outputs.masks_queries_logits[i, queries[i, is_candidate]][:, None]
            logits = F.interpolate(logits, size=pixels.shape[-2:], mode="bilinear", align_corners=False)
            logits = logits[..., :resized_height, :resized_width]
            logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)[:, 0]
            masks = logits > 0
            mask_scores = (logits.sigmoid() * masks).flatten(1).sum(1) / (masks.flatten(1).sum(1) + 1e-6)
            scores = class_scores[i, is_candidate] * mask_scores
            detected.append(_objects_by_class(scores, labels[i, is_candidate], masks, threshold, wanted))
        return detected

    @torch.no_grad()
    def classify_colors(self, image: np.ndarray, class_name: str, objects: Sequence[DetectedObject]) -> list[str]:
        """Each object's colour: CLIP zero-shot on its box, everything outside its mask painted grey."""
        crops = []
        for (xmin, ymin, xmax, ymax), mask in objects:
            inside = mask[ymin:ymax, xmin:xmax, None].cpu().numpy()
            crop = np.where(inside, image[ymin:ymax, xmin:xmax], np.uint8(_CROP_BACKGROUND))
            crops.append(self.clip_transform(Image.fromarray(crop)))
        with self._clip_autocast():
            features = self.clip.get_image_features(pixel_values=torch.stack(crops).to(self.device)).pooler_output
        similarity = features.float() @ self._embed_colors(class_name).T
        return [_COLORS[index] for index in similarity.argmax(dim=-1).tolist()]

    def _embed_colors(self, class_name: str) -> torch.Tensor:
        """CLIP's zero-shot weights for the colours of one class, ``[colours, dim]``."""
        if class_name not in self._color_embeddings:
            texts = [
                template.format(color=color, name=class_name) for color in _COLORS for template in _COLOR_TEMPLATES
            ]
            tokens = self.clip_tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
            with self._clip_autocast():
                embeddings = self.clip.get_text_features(**tokens).pooler_output
            embeddings = F.normalize(embeddings.float(), dim=-1)
            embeddings = embeddings.unflatten(0, (len(_COLORS), len(_COLOR_TEMPLATES))).mean(dim=1)
            self._color_embeddings[class_name] = F.normalize(embeddings, dim=-1)
        return self._color_embeddings[class_name]

    def _clip_autocast(self) -> torch.autocast:
        # fp16 on the GPU, as clip_benchmark runs it for the official code.
        return torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda")

    def forward(self, images: Sequence[np.ndarray], specs: Sequence[dict]) -> list[float]:
        # mmdet pads a mixed batch to its largest image, which moves the scores; one forward per size does not.
        indices_by_size: dict[tuple[int, ...], list[int]] = {}
        for index, image in enumerate(images):
            indices_by_size.setdefault(image.shape, []).append(index)
        scores = [0.0] * len(images)
        for indices in indices_by_size.values():
            detected = self.detect([images[i] for i in indices], [specs[i] for i in indices])
            for i, objects in zip(indices, detected, strict=True):
                scores[i] = partial_score(
                    specs[i]["include"],
                    objects,
                    lambda class_name, found, image=images[i]: self.classify_colors(image, class_name, found),
                )
        return scores


def _objects_by_class(
    scores: torch.Tensor, labels: torch.Tensor, masks: torch.Tensor, threshold: float, class_names: dict[int, str]
) -> dict[str, list[DetectedObject]]:
    """The objects above ``threshold``, best first, at most ``_MAX_OBJECTS`` per class."""
    from torchvision.ops import masks_to_boxes

    order = scores.argsort(descending=True, stable=True)
    order = order[scores[order] > threshold]
    boxes = masks_to_boxes(masks[order]).long()
    boxes[:, 2:] += 1
    detected: dict[str, list[DetectedObject]] = {}
    for label, box, mask in zip(labels[order].tolist(), boxes.tolist(), masks[order], strict=True):
        objects = detected.setdefault(class_names[label], [])
        if len(objects) < _MAX_OBJECTS:
            objects.append(DetectedObject(tuple(box), mask))
    return detected


class GenEvalRewardActor:
    required_media = frozenset({"visual"})

    def __init__(self, **scorer_kwargs) -> None:
        use_cuda = bool(ray.get_gpu_ids()) and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(0)
        self.scorer = GenEvalScorer(device="cuda" if use_cuda else "cpu", **scorer_kwargs)

    def score_batch(self, outputs: list[GeneratedMedia], specs: list[dict]) -> list[float]:
        images = []
        for output in outputs:
            if output.visual.shape[1] != 1:
                raise ValueError(f"GenEval scores images only, got {output.visual.shape[1]} frames")
            images += generated_output_to_rgb_hwc_uint8_frames(output.visual, None, round_normalized=True)
        return self.scorer(images, specs)


class AsyncGenEvalPool(AsyncRewardActorPool, metaclass=SingletonMeta):
    """Ray actor pool for GenEval reward inference."""

    def __init__(self, args, placement_group=None, slots=None) -> None:
        super().__init__(
            args=args,
            actor_cls=GenEvalRewardActor,
            actor_kwargs={"checkpoint_path": args.geneval_checkpoint_path},
            num_workers=args.geneval_num_workers,
            batch_size=args.geneval_batch_size,
            num_gpus_per_worker=args.geneval_num_gpus_per_worker,
            colocate=args.geneval_reward_colocate,
            name="geneval",
            placement_group=placement_group,
            slots=slots,
        )


def _is_clause(clause: dict, index: int) -> bool:
    """Whether GenEval can check ``clause``, the ``index``-th of its spec."""
    if "position" in clause:
        relation, target_index = clause["position"]
        if relation not in _RELATIONS or not 0 <= target_index < index:
            return False
    return (
        clause.get("class") in _CLASS_INDEX
        and clause.get("count", 0) >= 1
        and ("color" not in clause or clause["color"] in _COLORS)
    )


def _spec(sample: Sample) -> dict:
    """The sample's ``tag`` and ``include``, checked here: a mistyped clause would otherwise just score 0."""
    metadata = sample.metadata
    if not isinstance(metadata, dict) or not metadata.get("tag") or not metadata.get("include"):
        raise ValueError(
            "the geneval reward reads the expected objects from each prompt row's --metadata-key dict, "
            f'{{"tag": ..., "include": [{{"class": ..., "count": ...}}, ...]}}; got {metadata} for {sample.prompt!r}'
        )
    for index, clause in enumerate(metadata["include"]):
        if not _is_clause(clause, index):
            raise ValueError(
                f"not a GenEval clause: {clause} for {sample.prompt!r}; it takes one of GenEval's 80 classes, a "
                f"positive count, a color of {_COLORS} and a position [one of {_RELATIONS}, index of an earlier clause]"
            )
    return {"tag": metadata["tag"], "include": metadata["include"]}


async def geneval_rm(args, samples: Sequence[Sample]) -> list[float]:
    pool = AsyncGenEvalPool(args)
    # The scorer reads the spec, not the prompt text, so it takes the prompts' place in the pool's call.
    scores, max_queue_depth = await pool.score([s.generated_media for s in samples], [_spec(s) for s in samples])
    record_reward_queue_depth(samples, "geneval", max_queue_depth)
    return scores
