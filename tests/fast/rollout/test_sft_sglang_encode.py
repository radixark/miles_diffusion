"""The sglang backend's encode.

    encode_through_sglang_pools ──► each pool gets its own request and its reply comes back under its role
                                ──► one sample failing stops the others and fails the rollout
    SglangEncodeClient          ──► one EncodingClient across rollouts, a new one after a rollout that failed
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import asyncio
from argparse import Namespace

import pytest
import torch
from sglang.multimodal_gen.runtime.disaggregation.deployment import client as client_module

from miles.rollout import encoder_hub, sft_rollout
from miles.utils.types import Sample


class _FakeEncodingClient:
    built = []

    def __init__(self, endpoint, **kwargs):
        self.endpoint, self.closed, self.cancelled = endpoint, False, []
        self.built.append(self)

    async def __aexit__(self, *exc):
        self.closed = True

    async def encode(self, request, role):
        if request.get("prompt") == "prompt broken":
            raise RuntimeError("Stage role text failed")
        try:
            # the slower pool answers last, so a reply matched by arrival order would land under the wrong role
            await asyncio.sleep(0.02 if role == "text" else 0)
        except asyncio.CancelledError:
            self.cancelled.append(role)
            raise
        return {"role": role, "request": request}


class _Family:
    @staticmethod
    def sglang_encoder_requests(sample, media_clip, args):
        return {"text": {"prompt": sample.prompt}, "target": {"path": sample.target["visual"], **media_clip}}

    @staticmethod
    def encoder_outputs_from_sglang(sample, media_clip, replies_by_role):
        return replies_by_role

    @staticmethod
    def assemble_train_pair(sample, encoder_outputs):
        return {"prompt": sample.prompt, "replies": encoder_outputs, "latent": torch.zeros(1)}


@pytest.fixture
def args(monkeypatch):
    monkeypatch.setattr(encoder_hub, "get_encoder", lambda family, task: _Family)
    monkeypatch.setattr(
        sft_rollout, "probe_media_clip", lambda path, **geometry: {"num_frames": geometry["num_frames"]}
    )
    monkeypatch.setattr(client_module, "EncodingClient", _FakeEncodingClient)
    monkeypatch.setattr(_FakeEncodingClient, "built", [])
    return Namespace(
        diffusion_model_family="h3",
        diffusion_task="t2va",
        diffusion_height=768,
        diffusion_width=1344,
        diffusion_output_num_frames=107,
        sft_frame_stride=1,
    )


def _samples(*names):
    samples = []
    for name in names:
        sample = Sample(prompt=f"prompt {name}", target={"visual": f"/data/{name}.mp4"})
        sample.metadata["sft_cache_name"] = f"{name}.pt"
        samples.append(sample)
    return samples


def test_each_sample_is_cached_from_its_own_pools_replies(args, monkeypatch, tmp_path):
    probed = []

    def probe(path, **geometry):
        probed.append((path, geometry))
        return {"num_frames": geometry["num_frames"]}

    monkeypatch.setattr(sft_rollout, "probe_media_clip", probe)

    client = _FakeEncodingClient("tcp://10.0.0.1:17001")
    asyncio.run(sft_rollout.encode_through_sglang_pools(args, client, _samples("a", "b"), tmp_path))

    assert probed[0] == ("/data/a.mp4", {"height": 768, "width": 1344, "num_frames": 107, "frame_stride": 1})
    for name in ("a", "b"):
        pair = torch.load(tmp_path / f"{name}.pt", weights_only=True)
        assert pair["prompt"] == f"prompt {name}"
        assert pair["replies"]["text"] == {"role": "text", "request": {"prompt": f"prompt {name}"}}
        assert pair["replies"]["target"]["role"] == "target"
        assert pair["replies"]["target"]["request"] == {"path": f"/data/{name}.mp4", "num_frames": 107}
    assert not list(tmp_path.glob("*.tmp"))


def test_one_sample_failing_stops_the_others_and_fails_the_rollout(args, tmp_path):
    client = _FakeEncodingClient("tcp://10.0.0.1:17001")
    with pytest.raises(RuntimeError, match="Stage role text failed"):
        asyncio.run(sft_rollout.encode_through_sglang_pools(args, client, _samples("a", "broken"), tmp_path))
    # sample a was still waiting on its text pool; it is cancelled, not left to finish into the cache
    assert client.cancelled == ["text"]
    assert not list(tmp_path.iterdir())


def test_one_client_serves_every_rollout_and_a_failed_rollout_ends_its_client(args, tmp_path):
    actor = sft_rollout.SglangEncodeClient(args, "tcp://10.0.0.1:17001")

    async def rollouts():
        await actor.encode(_samples("a"), str(tmp_path))
        await actor.encode(_samples("b"), str(tmp_path))
        with pytest.raises(RuntimeError, match="Stage role text failed"):
            await actor.encode(_samples("broken"), str(tmp_path))
        await actor.encode(_samples("c"), str(tmp_path))

    asyncio.run(rollouts())

    first, second = _FakeEncodingClient.built
    assert first.endpoint == second.endpoint == "tcp://10.0.0.1:17001"
    assert first.closed and not second.closed
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.pt", "b.pt", "c.pt"]
