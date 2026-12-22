"""Record the official GenEval detections and rewards that tests/fast-gpu/test_geneval_alignment.py compares against.

The official code needs mmdet 2 and mmcv 1, which cannot share miles' environment, so this ran once in an environment
of its own and the test reads the JSON it left. To record again, set up yifan123/reward-server (@8245af22) as the
GenEval part of its README says, with mmdetection's 2.x branch and the Mask2Former checkpoint, then:

    python tests/fixtures/gen_geneval_reference.py --reward-server <checkout> --mmdetection <checkout> \
        --checkpoint-dir <directory of the .pth>

Two things the reward server changed are put back to what GenEval's own evaluate_images.py does: mmdet gets BGR
images, and CLIP runs the QuickGELU its weights were trained with (open_clip 2.31 defaults to GELU for them).
"""

import argparse
import hashlib
import io
import json
import os
import sys
import urllib.request
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_URL = "http://images.cocodataset.org/val2017/{}.jpg"
OUTPUT = Path(__file__).with_name("geneval_reference.json")


def _spec(tag: str, *include: dict) -> dict:
    return {"tag": tag, "include": [{"count": 1, **clause} for clause in include]}


# COCO val2017 photos of different sizes, with a met and an unmet request for each kind of check.
SAMPLES = [
    ("000000000285", _spec("single_object", {"class": "bear"})),
    ("000000002261", _spec("two_object", {"class": "person"}, {"class": "surfboard"})),
    ("000000039769", _spec("counting", {"class": "cat", "count": 2})),
    ("000000039769", _spec("counting", {"class": "tv remote", "count": 3})),
    ("000000002006", _spec("colors", {"class": "bus", "color": "purple"})),
    ("000000007816", _spec("colors", {"class": "motorcycle", "color": "red"})),
    ("000000005477", _spec("colors", {"class": "airplane", "color": "yellow"})),
    ("000000001503", _spec("position", {"class": "laptop"}, {"class": "computer mouse", "position": ["right of", 0]})),
    ("000000001503", _spec("position", {"class": "laptop"}, {"class": "computer mouse", "position": ["above", 0]})),
    ("000000000632", _spec("color_attr", {"class": "bed", "color": "blue"}, {"class": "chair", "color": "red"})),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reward-server", type=Path, required=True)
    parser.add_argument("--mmdetection", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    # The official module reads its class names relative to the working directory.
    os.chdir(args.reward_server)
    sys.path.insert(0, str(args.reward_server))
    import open_clip
    from reward_server import gen_eval

    gen_eval.DEVICE = args.device
    config = "configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"
    gen_eval.MY_CONFIG_PATH = str(args.mmdetection.resolve() / config)
    gen_eval.MY_CKPT_PATH = str(args.checkpoint_dir.resolve())
    open_clip.create_model_and_transforms = partial(open_clip.create_model_and_transforms, force_quick_gelu=True)

    # Pillow 12 stopped taking the numpy boxes the official code crops with.
    crop = Image.Image.crop
    Image.Image.crop = lambda image, box=None: crop(image, None if box is None else tuple(float(x) for x in box))

    detections = []
    official_detector = gen_eval.inference_detector

    def detect_bgr(model, images):
        results = official_detector(model, [np.ascontiguousarray(image[..., ::-1]) for image in images])
        detections.extend(boxes for boxes, _ in results)
        return results

    gen_eval.inference_detector = detect_bgr
    compute_geneval = gen_eval.load_geneval()
    class_names = Path("reward_server/object_names.txt").read_text().splitlines()

    samples = []
    for image_id, spec in SAMPLES:
        content = urllib.request.urlopen(IMAGE_URL.format(image_id)).read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        scores, *_ = compute_geneval([image], [{**spec, "prompt": ""}], only_strict=True)
        threshold = 0.9 if spec["tag"] == "counting" else 0.3
        boxes = {}
        for clause in spec["include"]:
            found = detections[-1][class_names.index(clause["class"])]
            found = found[found[:, 4] > threshold]
            boxes[clause["class"]] = found[np.argsort(found[:, 4])[::-1]].tolist()
        samples.append(
            {
                "image": image_id,
                "sha256": hashlib.sha256(content).hexdigest(),
                "spec": spec,
                # xmin, ymin, xmax, ymax, score
                "boxes": boxes,
                "reward": scores[0],
            }
        )
    OUTPUT.write_text(json.dumps(samples, indent=1) + "\n")


if __name__ == "__main__":
    main()
