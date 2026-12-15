"""The sglang backend's encode: each pool gets its own request and its reply comes back under its role."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import asyncio
from argparse import Namespace

import pytest
import torch

client_module = pytest.importorskip("sglang.multimodal_gen.runtime.disaggregation.deployment.client")

from miles.rollout import sft_rollout
from miles.utils.types import Sample


class _FakeEncodingClient:
    def __init__(self, endpoint, **kwargs):
        self.endpoint = endpoint

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def encode(self, request, role):
        # the slower pool answers last, so a reply matched by arrival order would land under the wrong role
        await asyncio.sleep(0.02 if role == "text" else 0)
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


def test_each_sample_is_cached_from_its_own_pools_replies(monkeypatch, tmp_path):
    from miles.rollout import encoder_hub

    monkeypatch.setattr(client_module, "EncodingClient", _FakeEncodingClient)
    monkeypatch.setattr(encoder_hub, "get_encoder", lambda family, task: _Family)
    probed = []

    def probe(path, **geometry):
        probed.append((path, geometry))
        return {"num_frames": geometry["num_frames"]}

    monkeypatch.setattr(sft_rollout, "probe_media_clip", probe)
    args = Namespace(
        diffusion_model_family="h3",
        diffusion_task="t2va",
        diffusion_height=768,
        diffusion_width=1344,
        diffusion_output_num_frames=107,
        sft_frame_stride=1,
    )
    samples = []
    for name in ("a", "b"):
        sample = Sample(prompt=f"prompt {name}", target={"visual": f"/data/{name}.mp4"})
        sample.metadata["sft_cache_name"] = f"{name}.pt"
        samples.append(sample)

    asyncio.run(sft_rollout.encode_through_sglang_pools(args, "tcp://10.0.0.1:17001", samples, tmp_path))

    assert probed[0] == ("/data/a.mp4", {"height": 768, "width": 1344, "num_frames": 107, "frame_stride": 1})
    for name in ("a", "b"):
        pair = torch.load(tmp_path / f"{name}.pt", weights_only=True)
        assert pair["prompt"] == f"prompt {name}"
        assert pair["replies"]["text"] == {"role": "text", "request": {"prompt": f"prompt {name}"}}
        assert pair["replies"]["target"]["role"] == "target"
        assert pair["replies"]["target"]["request"] == {"path": f"/data/{name}.mp4", "num_frames": 107}
    assert not list(tmp_path.glob("*.tmp"))
