"""ImageBind reward plumbing that does not need the checkpoint or the imagebind package.

Mental model (one audio-video clip scored by ImageBind):

    sample.generated_media (visual at its video_fps, audio at audio_sample_rate)
        -> imagebind_rm -> AsyncRewardActorPool : requires visual and audio, passes the checkpoint to the actor (1)
        -> ImageBindScorer : 5 video clips x 3 crops, 3 audio clips (official loaders; GPU test)
        -> reward = cosine(video embedding, audio embedding), not their dot product (2)

batched_async_rm routes imagebind through the registry (3).
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import shlex
import sys
from argparse import Namespace
from types import ModuleType
from unittest.mock import AsyncMock

import pytest
import torch

import miles.rollout.rm_hub.imagebind as imagebind_module
from miles.rollout.rm_hub import batched_async_rm
from miles.utils.types import GeneratedMedia, Sample


def _pool_args(**overrides) -> Namespace:
    args = dict(
        imagebind_checkpoint_path=None,
        imagebind_num_workers=1,
        imagebind_batch_size=8,
        imagebind_num_gpus_per_worker=1.0,
        imagebind_reward_colocate=False,
    )
    return Namespace(**(args | overrides))


def test_pool_passes_the_checkpoint_to_its_actors(monkeypatch):
    """(1) A checkpoint flag that does not reach the actor would score with the default weights."""
    captured = {}
    monkeypatch.setattr(
        imagebind_module.AsyncRewardActorPool, "__init__", lambda self, **kwargs: captured.update(kwargs)
    )
    pool = imagebind_module.AsyncImageBindPool.__new__(imagebind_module.AsyncImageBindPool)

    pool.__init__(_pool_args())
    assert captured["actor_kwargs"] == {"checkpoint_path": None}
    assert captured["actor_cls"].required_media == frozenset({"visual", "audio"})


def test_reward_is_the_cosine_although_the_audio_head_scales_its_embedding(monkeypatch):
    """(2) ImageBind's audio head multiplies its unit embedding by 20; a dot product would report 20x the cosine."""
    modality_type = ModuleType("imagebind.models.imagebind_model")
    modality_type.ModalityType = Namespace(VISION="vision", AUDIO="audio")
    monkeypatch.setitem(sys.modules, "imagebind.models.imagebind_model", modality_type)

    scorer = imagebind_module.ImageBindScorer.__new__(imagebind_module.ImageBindScorer)
    torch.nn.Module.__init__(scorer)
    scorer.device = torch.device("cpu")
    scorer.video_clips = lambda visual, fps: torch.zeros(1)
    scorer.audio_clips = lambda audio, sample_rate: torch.zeros(1)
    # vision (1, 0) and audio 20 * (0.6, 0.8): cosine 0.6, dot product 12
    scorer.model = lambda inputs: {"vision": torch.tensor([[1.0, 0.0]]), "audio": torch.tensor([[12.0, 16.0]])}
    media = GeneratedMedia(
        visual=torch.zeros(3, 2, 2, 2), video_fps=24.0, audio=torch.zeros(1, 2), audio_sample_rate=16000
    )

    assert scorer([media]) == [pytest.approx(0.6)]
    with pytest.raises(ValueError, match="scores videos, but a sample generated an image"):
        scorer([GeneratedMedia(visual=torch.zeros(3, 1, 2, 2), audio=torch.zeros(1, 2), audio_sample_rate=16000)])


async def test_batched_async_rm_routes_imagebind_through_the_registry(monkeypatch):
    """A missing BUILTIN_RMS entry would leave --rm-type imagebind unroutable; the batch is scored in one call."""
    imagebind_rm = AsyncMock(return_value=[0.3, 0.4])
    monkeypatch.setattr(imagebind_module, "imagebind_rm", imagebind_rm)
    args = Namespace(
        custom_rm_path=None, rm_type="imagebind", reward_weights_by_stream_view={"audio": {"imagebind": 1.0}}
    )
    samples = [Sample(index=3), Sample(index=1)]

    assert await batched_async_rm(args, samples) == [
        {"imagebind": 0.3, "audio": 0.3},
        {"imagebind": 0.4, "audio": 0.4},
    ]
    imagebind_rm.assert_awaited_once_with(args, samples)


def _parse(monkeypatch, extra_args: str) -> Namespace:
    from miles.backends.fsdp_utils.arguments import load_fsdp_args
    from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args, set_default_diffusion_args

    argv = (
        "test --hf-checkpoint Lightricks/LTX-2.3 --diffusion-task t2v --prompt-data prompts.jsonl "
        "--rollout-batch-size 2 --n-samples-per-prompt 2 --global-batch-size 4 --num-rollout 1 "
        "--actor-num-gpus-per-node 2 --rollout-num-gpus 2 --rollout-num-gpus-per-engine 1 "
        "--micro-batch-size 1 --rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        "--diffusion-sde-type cps --diffusion-guidance-scale 1.0 "
        f"--diffusion-model-family ltx_av --fsdp-supervised-streams visual,audio --rm-type imagebind {extra_args}"
    )
    monkeypatch.setattr(sys, "argv", shlex.split(argv))
    args = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
    set_default_diffusion_args(args)
    miles_validate_args(args)
    return args


def test_an_audio_video_command_line_with_imagebind_parses(monkeypatch):
    """(4) An unregistered flag or rm type would only surface once the engines launched."""
    args = _parse(monkeypatch, "")
    assert args.reward_weights_by_stream_view == {"joint": {"imagebind": 1.0}}
    assert (args.imagebind_num_workers, args.imagebind_batch_size) == (1, 8)
