"""The MultiRef-Compass converter renumbers references the way H3 cites them and drops what it cannot carry.

    image_1 ""  image_2 "a.png"  image_3 "b.png"  reference_video_1 "v.mp4"
    "@Image2 and @Image3 walk in @Video1"  ->  "<Picture 1> and <Picture 2> walk in <Video 1>"
    conditions: image a.png, image b.png, video v.mp4 (H3 numbers each type in request order)
    a prompt citing @Audio1 (no audio files in the release)  ->  no row
    "... A piano music track supports the setting. @Image2 says, ..."  ->  audio_caption: the music sentence only
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import importlib.util
from pathlib import Path

CONVERTER = Path(__file__).resolve().parents[3] / "scripts" / "h3_multiref_compass" / "convert_multiref_compass.py"
spec = importlib.util.spec_from_file_location(CONVERTER.stem, CONVERTER)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


def _sample(prompt):
    return {
        "sample_id": "MultiOmni-board4-001",
        "board": "board4",
        "prompt": prompt,
        "image_1": "",
        "image_2": "images/board4/001/a.png",
        "image_3": "images/board4/001/b.png",
        "reference_video_1": "reference_videos/board4/001/v.mp4",
    }


def test_references_are_renumbered_per_type_in_request_order():
    row = converter.convert(_sample("@Image2 and @Image3 walk in @Video1"), "..")

    assert row["input"] == "<Picture 1> and <Picture 2> walk in <Video 1>"
    assert row["conditions"] == [
        {"type": "image", "uri": "../images/board4/001/a.png", "role": "reference"},
        {"type": "image", "uri": "../images/board4/001/b.png", "role": "reference"},
        {"type": "video", "uri": "../reference_videos/board4/001/v.mp4", "role": "reference"},
    ]


def test_magi2_numbers_all_references_in_the_order_of_the_conditions():
    row = converter.convert(_sample("@Image2 and @Image3 walk in @Video1"), "..", "magi2")

    assert row["input"] == "ref_1 and ref_2 walk in ref_3"
    assert [condition["type"] for condition in row["conditions"]] == ["image", "image", "video"]


def test_a_sample_citing_a_reference_it_does_not_carry_is_dropped():
    assert converter.convert(_sample("@Image2 speaks in the voice of @Audio1"), "..") is None


def test_the_audio_caption_keeps_the_music_and_sound_sentences_and_no_speech():
    """CLAP scores the sound against this caption; speech and picture sentences would drown it."""
    row = converter.convert(
        _sample(
            "@Image2 waves at @Image3. A soft piano music track supports the setting. @Image2 says, "
            '"Come sit." The sound of @Image3 stepping on gravel accompanies the action. @Image2 smiles.'
        ),
        "..",
    )

    assert row["metadata"]["audio_caption"] == (
        "A soft piano music track supports the setting. "
        "The sound of the subject stepping on gravel accompanies the action."
    )
    assert "audio_caption" not in converter.convert(_sample('@Image2 says, "Hello."'), "..")["metadata"]
