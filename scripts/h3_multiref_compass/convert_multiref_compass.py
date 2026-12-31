"""Convert MultiRef-Compass to MiniMax H3 Ref2VA rollout rows, or to MAGI-2's with a third argument ``magi2``.

Usage:
    hf download --repo-type dataset zxhhhhhh/MultiRef-Compass \\
        --revision fd20c0ce439399d8dd0e2fbd6fff9ab0cdda9b7d --local-dir /data/MultiRef-Compass
    python3 scripts/h3_multiref_compass/convert_multiref_compass.py \\
        /data/MultiRef-Compass /data/MultiRef-Compass/h3_ref2va

MultiRef-Compass (CC-BY-4.0) holds data/samples.jsonl, images/ and reference_videos/. This writes train.jsonl,
eval.jsonl and conversion_report.json, one row per converted sample in the format miles' Dataset reads with
--input-key input:

    {"input": prompt, "conditions": [{"type", "uri", "role": "reference"}, ...], "metadata": {...}}

A uri is the reference's path relative to the output folder, which miles' Dataset anchors at the jsonl's own folder.
With the output inside the dataset folder, as above, that folder can be copied or mounted anywhere. Each engine
opens the references of its requests itself, so a run on several nodes keeps the folder on storage that every node
mounts at the same path.

The benchmark cites a reference by its slot; H3 numbers references per type, in request order:

    boards 1-3   @Image1 @Image2 @Image3   ->  <Picture 1> <Picture 2> <Picture 3>
    board 4      @Video1                   ->  <Video 1>
                 @Image2 @Image3           ->  <Picture 1> <Picture 2>

MAGI-2 numbers all of a request's references in one row: ref_1, ref_2, ref_3, the images first.

A sample whose prompt cites a reference it does not carry is left out: at the pinned revision these are the 32
samples citing @Audio1, a voice reference the release has no files for.

A row whose prompt describes music or other non-speech sound carries it in metadata.audio_caption, the text
the clap reward scores the soundtrack against (its default --clap-text-key); at the pinned revision 234 of the 350 samples do.

The split is fixed: within each board, sorted sample ids are shuffled with SEED and the first EVAL_FRACTION of them
are held out. Eval rows take the boards in turn, so the first 16 rows hold 4 of each board.
"""

import collections
import itertools
import json
import os
import pathlib
import random
import re
import sys

EVAL_FRACTION = 0.2
SEED = 0
IMAGE_KEYS = ("image_1", "image_2", "image_3")
VIDEO_KEY = "reference_video_1"
HANDLE = re.compile(r"@(Image|Video|Audio)(\d+)")
SENTENCE_BREAK = re.compile(r'(?<=[.!?"])\s+(?=[A-Z@])')
# The benchmark's prompts are templated: music as "A piano music track supports the setting." and other sound as
# "The sound of footsteps accompanies the action."; speech ("@Image1 says, ...") is left to the picture rewards.
SOUND_SENTENCE = re.compile(r"^(?:(?:An?|The)\b[^.]*\btrack supports\b|The sound of\b)")


def audio_caption(prompt: str) -> str | None:
    """The prompt's music and sound-effect sentences, its non-speech sound alone; None when it describes none.

    A reference handle in them reads "the subject": CLAP has never seen the benchmark's or H3's handles.
    """
    sentences = [sentence for sentence in SENTENCE_BREAK.split(prompt) if SOUND_SENTENCE.match(sentence)]
    return HANDLE.sub("the subject", " ".join(sentences)) if sentences else None


def convert(sample: dict, dataset_dir_from_output: str, model: str = "h3") -> dict | None:
    """The sample's row, or None when its prompt cites a reference it does not carry."""

    def uri(key: str) -> str:
        return os.path.normpath(os.path.join(dataset_dir_from_output, sample[key]))

    image_slot_keys = [(slot, key) for slot, key in enumerate(IMAGE_KEYS, 1) if sample[key]]
    tags = {f"Image{slot}": f"<Picture {ordinal}>" for ordinal, (slot, _) in enumerate(image_slot_keys, 1)}
    conditions = [{"type": "image", "uri": uri(key), "role": "reference"} for _, key in image_slot_keys]
    if sample[VIDEO_KEY]:
        tags["Video1"] = "<Video 1>"
        conditions.append({"type": "video", "uri": uri(VIDEO_KEY), "role": "reference"})
    if model == "magi2":
        # tags is in the order of conditions
        tags = {handle: f"ref_{ordinal}" for ordinal, handle in enumerate(tags, 1)}
    cited = {kind + slot for kind, slot in HANDLE.findall(sample["prompt"])}
    if not cited <= tags.keys():
        return None
    metadata = {"source": "MultiRef-Compass", "sample_id": sample["sample_id"], "board": sample["board"]}
    if caption := audio_caption(sample["prompt"]):
        metadata["audio_caption"] = caption
    return {
        "input": HANDLE.sub(lambda match: tags[match.group(1) + match.group(2)], sample["prompt"]),
        "conditions": conditions,
        "metadata": metadata,
    }


def main() -> None:
    if len(sys.argv) not in (3, 4) or sys.argv[3:] not in ([], ["h3"], ["magi2"]):
        sys.exit(__doc__)
    dataset_dir, output_dir = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    samples = [json.loads(line) for line in (dataset_dir / "data/samples.jsonl").read_text().splitlines() if line]
    dataset_dir_from_output = os.path.relpath(dataset_dir, output_dir)

    rows_by_board, dropped = collections.defaultdict(list), []
    for sample in samples:
        row = convert(sample, dataset_dir_from_output, *sys.argv[3:])
        if row is None:
            dropped.append(sample["sample_id"])
        else:
            rows_by_board[sample["board"]].append(row)

    train_rows, eval_rows_by_board = [], []
    for board in sorted(rows_by_board):
        rows = sorted(rows_by_board[board], key=lambda row: row["metadata"]["sample_id"])
        random.Random(SEED).shuffle(rows)
        num_eval = round(len(rows) * EVAL_FRACTION)
        eval_rows_by_board.append(rows[:num_eval])
        train_rows += rows[num_eval:]
    eval_rows = [row for turn in itertools.zip_longest(*eval_rows_by_board) for row in turn if row is not None]

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train_rows), ("eval", eval_rows)):
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as file:
            file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    report = {
        "samples": len(samples),
        "rows": {
            split: dict(collections.Counter(row["metadata"]["board"] for row in rows))
            for split, rows in (("train", train_rows), ("eval", eval_rows))
        },
        "rows_with_audio_caption": {
            split: sum("audio_caption" in row["metadata"] for row in rows)
            for split, rows in (("train", train_rows), ("eval", eval_rows))
        },
        "dropped": dropped,
        "eval_fraction": EVAL_FRACTION,
        "seed": SEED,
    }
    (output_dir / "conversion_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({key: report[key] for key in ("samples", "rows")}), f"dropped: {len(dropped)}")


if __name__ == "__main__":
    main()
