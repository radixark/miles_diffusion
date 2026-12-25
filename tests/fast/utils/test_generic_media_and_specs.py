"""Unit tests for PR 2 minimal stdlib plugin specs, generic multi-stream media, and output-store cleanup."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import asyncio
import subprocess
import sys
import types
from argparse import Namespace

import pytest
import torch

from miles.plugins import AlgorithmPlugin, ModelFamilyPlugin, RewardPlugin
from miles.rollout.rm_hub.core import _StoredOutputRewardActor
from miles.rollout.sglang_diffusion_rollout import release_generated_outputs
from miles.streams.groups import StreamGroup
from miles.utils.diffusion_rollout_response import apply_rollout_image_response
from miles.utils.media import write_sample_media
from miles.utils.metric_buffer import MetricReduce
from miles.utils.output_store import StoredTensor
from miles.utils.types import GeneratedMedia, Sample


def _wire_tensor(t: torch.Tensor) -> dict:
    return {"__tensor__": True, "tensor": t}


def _deserialize(value):
    if value is None:
        return None
    if isinstance(value, dict) and value.get("__tensor__"):
        return value["tensor"]
    raise TypeError(type(value))


def test_plugin_specs_and_metric_buffer_are_stdlib_only():
    code = (
        "import sys; "
        "import miles.plugins; "
        "import miles.plugins.algorithm; "
        "import miles.plugins.model; "
        "import miles.plugins.reward; "
        "import miles.streams.groups; "
        "import miles.utils.metric_buffer; "
        "from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import AtomicUpdateGroup; "
        "heavy = [m for m in ('torch', 'ray', 'sglang', 'diffusers', 'peft', 'numpy') if m in sys.modules]; "
        "assert not heavy, f'Heavy imports found in stdlib specs: {heavy}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # Verify concrete dataclasses are directly instantiable without boilerplate subclasses.
    g = StreamGroup(name="visual", streams=("visual",), reward_weights=(("pickscore", 1.0),))
    algo = AlgorithmPlugin(loss_type="test_algo")
    model = ModelFamilyPlugin(model_family="test_model", config_cls_path="pkg.Cfg")
    rm = RewardPlugin(rm_type="test_rm", required_media=frozenset({"visual"}))
    assert (g.name, algo.loss_type, model.model_family, rm.rm_type) == (
        "visual",
        "test_algo",
        "test_model",
        "test_rm",
    )
    assert MetricReduce.MEAN is not MetricReduce.MAX


def test_apply_rollout_response_parses_3rd_stream_and_cond_extra():
    visual = torch.rand(2, 8, 8, 3)  # FHWC -> normalized to CFHW (3, 2, 8, 8)
    audio = torch.randn(2, 32)
    action = torch.randn(6, 7)
    extra_cond = torch.randn(4, 16)
    body = {
        "request_id": "req-1",
        "prompt": "pick up cup",
        "generated_output": _wire_tensor(visual),
        "extra_streams": {
            "audio": {
                "generated_output": _wire_tensor(audio),
                "sample_rate": 24000,
                "rollout_log_probs": None,
                "rollout_debug_tensors": None,
                "dit_trajectory": None,
            },
            "action": {
                "generated_output": _wire_tensor(action),
                "control_hz": 50,
                "rollout_log_probs": None,
                "rollout_debug_tensors": None,
                "dit_trajectory": None,
            },
        },
        "denoising_env": {
            "pos_cond_kwargs": {
                "txt_seq_lens": [4],
                "robot_proprio": {"joints": _wire_tensor(extra_cond), "gripper": [1.0]},
            }
        },
    }
    sample = apply_rollout_image_response(Sample(index=0, height=8, width=8), body, deserialize_func=_deserialize)
    assert sample.generated_output.shape == (3, 2, 8, 8)
    assert sample.generated_audio is audio and sample.audio_sample_rate == 24000
    assert sample.extra_generated_media["action"] is action
    assert sample.extra_media_metadata["action"] == {"control_hz": 50}
    gm = sample.generated_media
    assert gm.get_stream("visual") is sample.generated_output
    assert gm.get_stream("audio") is audio
    assert gm.get_stream("action") is action
    assert torch.equal(sample.denoising_env.pos_cond_kwargs.extra["robot_proprio"]["joints"], extra_cond)
    assert sample.denoising_env.pos_cond_kwargs.extra["robot_proprio"]["gripper"] == [1.0]


def test_non_visual_primary_stream_does_not_overwrite_generated_output():
    action = torch.randn(10, 7)
    sample = apply_rollout_image_response(
        Sample(index=0),
        {"generated_output": _wire_tensor(action)},
        deserialize_func=_deserialize,
        primary_stream="action",
    )
    assert sample.generated_output is None
    assert sample.extra_generated_media["action"] is action
    assert sample.generated_media.get_stream("action") is action


def test_stored_output_reward_actor_reads_each_stream_once():
    raw_visual = torch.rand(2, 8, 8, 3)
    raw_action = torch.randn(4, 7)
    st_v = StoredTensor(ref=object(), field="generated_output")
    st_a = StoredTensor(ref=object(), field="extra_streams.action.generated_output")
    reads = []

    class _FakeReader:
        def read(self, refs):
            reads.append(list(refs))
            return [raw_visual if r is st_v else raw_action for r in refs]

    captured = []

    class _FakeScorer:
        def score_batch(self, outputs, prompts):
            captured.extend(outputs)
            return [1.0 for _ in outputs]

    actor = object.__new__(_StoredOutputRewardActor)
    actor._scorer = _FakeScorer()
    actor._reader = _FakeReader()

    scores = actor.score_batch([GeneratedMedia(visual=st_v, extra_media={"action": st_a})], ["p"])
    assert scores == [1.0]
    assert len(reads) == 2  # once for visual, once for action
    assert captured[0].visual.shape == (3, 2, 8, 8)
    assert torch.equal(captured[0].get_stream("action"), raw_action)


def test_release_generated_outputs_deletes_extra_stored_streams():
    import msgspec

    class _Field(msgspec.Struct):
        name: str

    class _Ref(msgspec.Struct):
        fields: tuple[_Field, ...]

    ref = _Ref(fields=(_Field("generated_output"), _Field("extra_streams.action.generated_output")))
    sample = Sample(
        index=0,
        generated_output=StoredTensor(ref=ref, field="generated_output"),
        extra_generated_media={"action": StoredTensor(ref=ref, field="extra_streams.action.generated_output")},
    )
    deleted = []
    state = types.SimpleNamespace(
        media_outputs_left=0,
        output_reader=None,
        output_store=types.SimpleNamespace(delete_many=lambda refs: deleted.extend(refs)),
    )
    asyncio.run(release_generated_outputs(state, [sample]))
    assert sample.generated_output is None
    assert sample.extra_generated_media == {}
    assert len(deleted) == 1
    assert {f.name for f in deleted[0].fields} == {"generated_output", "extra_streams.action.generated_output"}


def test_sample_get_reward_value_and_write_sample_media_guard(tmp_path):
    g_vis = StreamGroup(name="visual", streams=("visual",), reward_key="aesthetic")
    s_dict = Sample(prompt="p", reward={"visual": 1.5, "audio": 0.25})
    assert s_dict.get_reward_value(Namespace(reward_key=None), g_vis) == 1.5
    s_keyed = Sample(prompt="p", reward={"aesthetic": 2.25})
    assert s_keyed.get_reward_value(Namespace(reward_key=None), g_vis) == 2.25
    assert Sample(prompt="p", reward=3.0).get_reward_value(Namespace(reward_key=None), g_vis) == 3.0

    # Audio without sample_rate fails loudly when writing video.
    bad_video = Sample(generated_output=torch.rand(3, 2, 8, 8), generated_audio=torch.randn(2, 16), audio_sample_rate=None)
    with pytest.raises(ValueError, match="audio_sample_rate"):
        write_sample_media(bad_video, str(tmp_path / "out"), fps=4.0)
