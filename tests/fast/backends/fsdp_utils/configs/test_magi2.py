"""MAGI-2's packed sequence as the model receives it, from a rollout response, and what the family refuses.

    latents [1, 48, T, H, W] and [1, A, 64], packed sequence  ──► the model's rows: video in (T, H, W) order with
                                                                   channels 48..63 zero, audio, static rows, padding
    the model's velocity                                      ──► back in the latents' layouts
    a rollout as sglang-miles' response builder sends it      ──► the same forward inputs, one sample at a time
    a given first frame, conditions, unsupported arguments    ──► refused
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import sys
from argparse import Namespace

import pytest
import torch

from miles.backends.fsdp_utils.configs.magi2 import Magi2TrainPipelineConfig
from miles.backends.fsdp_utils.models.native.magi2.modeling import AUDIO, TEXT, VIDEO
from miles.utils.diffusion_rollout_response import apply_rollout_image_response
from miles.utils.types import CondKwargs, Sample

GRID = (2, 3, 4)  # (frames, height, width) of the video latent: 24 video rows
# 24 video rows, 2 audio rows, 2 text rows, 1 reference video row, 1 padding row
MODALITY = torch.tensor([VIDEO] * 24 + [AUDIO] * 2 + [TEXT] * 2 + [VIDEO] + [TEXT])
TIME_IDS = torch.tensor([VIDEO] * 24 + [AUDIO] * 2 + [TEXT] * 4)
NUM_VALID = 29
TIMESTEPS = {"visual": torch.tensor([700.0]), "audio": torch.tensor([300.0])}


def _time_embedding(time):
    angles = time / 10000 ** (torch.arange(32, dtype=torch.float64) / 32)
    return torch.cat([angles.cos(), angles.sin()]).float()


def _cond():
    """One sample's packed sequence, as the trainer receives it."""
    return dict(
        text=torch.randn(3, 16),
        coords=torch.randn(30, 10),
        modality=MODALITY,
        time_ids=TIME_IDS,
        static_rows=torch.randn(4, 64),
        valid=NUM_VALID,
    )


def _latents():
    return {"visual": torch.randn(1, 48, *GRID), "audio": torch.randn(1, 2, 64)}


def _doubling_model(received):
    def model(**inputs):
        received.update(inputs)
        return inputs["latents"] * 2

    return model


@pytest.mark.parametrize("sequence_parallel_size, num_rows", [(1, 30), (3, 30), (4, 32)])
def test_packed_sequence(sequence_parallel_size, num_rows):
    config = Magi2TrainPipelineConfig()
    config.configure(Namespace(sequence_parallel_size=sequence_parallel_size))
    latents, cond = _latents(), _cond()
    visual, audio = latents["visual"], latents["audio"]
    received = {}

    predictions = config.compute_noise_pred(
        model=_doubling_model(received), latents_input=latents, timesteps_input=TIMESTEPS, pos_cond=cond
    )

    assert torch.equal(received["latents"][:24, :48], visual[0].permute(1, 2, 3, 0).reshape(24, 48))
    assert not received["latents"][:24, 48:].any()
    assert torch.equal(received["latents"][24:26], audio[0])
    assert torch.equal(predictions["visual"], 2 * visual)
    assert torch.equal(predictions["audio"], 2 * audio)
    assert received["num_valid"] == NUM_VALID
    assert {len(received[name]) for name in ("latents", "text_index", "coords", "modality", "time_features")} == {
        num_rows
    }
    assert torch.equal(received["latents"][26:30], cond["static_rows"])
    assert received["modality"].tolist() == MODALITY.tolist() + [TEXT] * (num_rows - 30)
    is_text = received["modality"] == TEXT
    assert received["text_index"][is_text].tolist() == list(range(len(received["text"])))
    expected = [_time_embedding(700)] * 24 + [_time_embedding(300)] * 2 + [_time_embedding(0)] * 3
    expected += [torch.zeros(64)] * (num_rows - NUM_VALID)
    torch.testing.assert_close(received["time_features"], torch.stack(expected), rtol=0, atol=1e-4)


def _rollout_response(cond, latents):
    """One MAGI-2 rollout as sglang-miles' response builder sends it: video the primary stream, audio an extra one."""
    from sglang.multimodal_gen.configs.post_training.rl_rollout import AUDIO_STREAM, PRIMARY_STREAM
    from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import _build_response
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
    from sglang.multimodal_gen.runtime.post_training import rl_dataclasses as engine

    def stream(latent):
        return engine.RolloutStreamData(
            rollout_log_probs=torch.zeros(1, 2),
            dit_trajectory=engine.RolloutDitTrajectory(
                latents=torch.stack([latent[0], latent[0]])[None],
                timesteps=torch.linspace(1000.0, 0.0, 3),
                sigmas=torch.linspace(1.0, 0.0, 3),
            ),
        )

    # The engine holds its batch of one; the builder splits it into samples.
    batched = {name: value[None] if isinstance(value, torch.Tensor) else value for name, value in cond.items()}
    env = engine.RolloutDenoisingEnv(pos_cond_kwargs={"magi2_packed_sequence": batched})
    streams = {PRIMARY_STREAM: stream(latents["visual"]), AUDIO_STREAM: stream(latents["audio"])}
    result = OutputBatch(
        output=torch.rand(1, 3, 1, 8, 8),
        rollout_trajectory_data=engine.RolloutTrajectoryData(denoising_env=env, streams=streams),
    )
    (response,) = _build_response("request", "a prompt", 0, True, result)
    return response.model_dump()


def test_a_rollout_reaches_the_forward_as_its_inputs():
    config = Magi2TrainPipelineConfig()
    config.configure(Namespace(sequence_parallel_size=1))
    cond, latents = _cond(), _latents()
    sample = apply_rollout_image_response(Sample(), _rollout_response(cond, latents))

    prepared = config.prepare_cond_kwargs(sample.denoising_env.pos_cond_kwargs, "cpu")
    first_step = {
        "visual": sample.dit_trajectory.latents[0][None],
        "audio": sample.extra_streams["audio"].dit_trajectory.latents[0][None],
    }
    from_rollout, direct = {}, {}
    config.compute_noise_pred(
        model=_doubling_model(from_rollout),
        latents_input=first_step,
        timesteps_input=TIMESTEPS,
        pos_cond=config.collate_cond_for_sample_batch([prepared], "cpu"),
    )
    config.compute_noise_pred(
        model=_doubling_model(direct), latents_input=latents, timesteps_input=TIMESTEPS, pos_cond=cond
    )

    assert from_rollout.keys() == direct.keys()
    for name, value in direct.items():
        assert (
            torch.equal(from_rollout[name], value) if isinstance(value, torch.Tensor) else from_rollout[name] == value
        )
    with pytest.raises(ValueError, match="magi2_packed_sequence"):
        config.prepare_cond_kwargs(CondKwargs(), "cpu")


def test_a_given_first_frame_is_refused():
    cond = _cond()
    cond["time_ids"] = cond["time_ids"].clone()
    cond["time_ids"][0] = TEXT
    with pytest.raises(NotImplementedError, match="first frame"):
        Magi2TrainPipelineConfig().compute_noise_pred(
            model=None, latents_input=_latents(), timesteps_input=TIMESTEPS, pos_cond=cond
        )


def test_a_samples_references_become_the_requests_groups_in_order():
    references = [{"type": kind, "uri": f"/{kind}", "role": "reference"} for kind in ("image", "video")]
    request = Magi2TrainPipelineConfig.rollout_sample_params(
        Namespace(), Sample(prompt="ref_1", conditions=references)
    )
    assert request == {
        "reference_groups": [{"image_path": "/image"}, {"video_path": "/video", "audio_path": "/video"}]
    }
    assert Magi2TrainPipelineConfig.rollout_sample_params(Namespace(), Sample(prompt="a cat")) == {}
    first_frame = Sample(prompt="a cat", conditions=[{"type": "image", "uri": "/cat", "role": "first_frame"}])
    with pytest.raises(ValueError, match="reference conditions"):
        Magi2TrainPipelineConfig.rollout_sample_params(Namespace(), first_frame)


ACCEPTED = dict(
    loss_type="policy_loss",
    micro_batch_size=1,
    use_lora=False,
    fsdp_flow_shift=None,
    diffusion_forward_dtype="bf16",
    fsdp_master_dtype="fp32",
    fsdp_attention_backend="_flash_3",
    sequence_parallel_size=4,
    ulysses_degree=0,
    ring_algorithm="rotate",
)


@pytest.mark.parametrize(
    "refused, message",
    [
        (dict(loss_type="dmd2"), "--loss-type"),
        (dict(micro_batch_size=2), "--micro-batch-size 1"),
        (dict(diffusion_forward_dtype="fp16"), "--diffusion-forward-dtype bf16"),
        (dict(loss_type="sft_loss", fsdp_flow_shift={"visual": 7.0}), "--fsdp-flow-shift"),
        (dict(fsdp_attention_backend=None), "_flash_3 or _flash_4"),
        (dict(ulysses_degree=2, ring_algorithm="rotate"), "--ring-algorithm gather"),
    ],
)
def test_refused_arguments(refused, message):
    Magi2TrainPipelineConfig.validate_args(Namespace(**ACCEPTED))
    with pytest.raises(ValueError, match=message):
        Magi2TrainPipelineConfig.validate_args(Namespace(**ACCEPTED | refused))


def test_fast_replay_requires_attention_only_ulysses8():
    args = dict(
        ACCEPTED,
        loss_type="sft_loss",
        use_lora=True,
        lora_target_modules=["linear_qkv", "linear_proj"],
        fsdp_flow_shift={"visual": 7.0, "audio": 3.0},
        fsdp_attention_backend="_flash_4",
        sequence_parallel_size=8,
        expert_parallel_size=8,
        gradient_checkpointing=True,
        magi2_cache_frozen_experts=True,
        magi2_fast_replay=True,
    )
    Magi2TrainPipelineConfig.validate_args(Namespace(**args))
    keep = dict(args, gradient_checkpointing=False, offload_train=False, fsdp_frozen_params_in_forward_dtype=True)
    Magi2TrainPipelineConfig.validate_args(Namespace(**keep))
    Magi2TrainPipelineConfig.validate_args(Namespace(**keep, magi2_retain_expert_layers=4))
    Magi2TrainPipelineConfig.validate_args(Namespace(**keep, magi2_quack_experts=True))
    overlap = dict(keep, magi2_overlap_shared=True, magi2_replicate_frozen=True)
    Magi2TrainPipelineConfig.validate_args(Namespace(**overlap))
    for change in [dict(magi2_replicate_frozen=False), dict(gradient_checkpointing=True)]:
        with pytest.raises(ValueError, match="--magi2-overlap-shared"):
            Magi2TrainPipelineConfig.validate_args(Namespace(**(overlap | change)))
    with pytest.raises(ValueError, match="--magi2-quack-experts"):
        Magi2TrainPipelineConfig.validate_args(
            Namespace(**(args | dict(magi2_fast_replay=False, magi2_quack_experts=True)))
        )
    for change in [
        dict(magi2_retain_expert_layers=-1),
        dict(magi2_retain_expert_layers=37),
        dict(magi2_retain_expert_layers=1, gradient_checkpointing=True),
    ]:
        with pytest.raises(ValueError, match="--magi2-retain-expert-layers"):
            Magi2TrainPipelineConfig.validate_args(Namespace(**(keep | change)))
    factored = dict(keep, magi2_factored_lora_grad=True, lora_rank=16, lora_alpha=32)
    Magi2TrainPipelineConfig.validate_args(Namespace(**factored))
    Magi2TrainPipelineConfig.validate_args(Namespace(**factored, magi2_unmerged_lora=True))
    Magi2TrainPipelineConfig.validate_args(Namespace(**(factored | dict(lora_alpha=16, magi2_unmerged_lora=True))))
    with pytest.raises(ValueError, match="--magi2-factored-lora-grad"):
        Magi2TrainPipelineConfig.validate_args(Namespace(**(factored | dict(lora_alpha=8, magi2_unmerged_lora=True))))
    with pytest.raises(ValueError, match="--magi2-unmerged-lora"):
        Magi2TrainPipelineConfig.validate_args(Namespace(**keep, magi2_unmerged_lora=True))
    for change in [dict(lora_rank=8), dict(lora_alpha=16), dict(magi2_fast_replay=False, gradient_checkpointing=True)]:
        with pytest.raises(ValueError, match="--magi2-factored-lora-grad"):
            Magi2TrainPipelineConfig.validate_args(Namespace(**(factored | change)))
    split = dict(keep, magi2_split_lora_grad=True, lora_rank=16, lora_alpha=32)
    Magi2TrainPipelineConfig.validate_args(Namespace(**split))
    for change in [
        dict(lora_rank=8),
        dict(lora_alpha=16),
        dict(magi2_fast_replay=False, gradient_checkpointing=True),
        dict(magi2_factored_lora_grad=True),
    ]:
        with pytest.raises(ValueError, match="--magi2-split-lora-grad"):
            Magi2TrainPipelineConfig.validate_args(Namespace(**(split | change)))
    replicated = dict(keep, magi2_replicate_frozen=True)
    Magi2TrainPipelineConfig.validate_args(Namespace(**replicated))
    for change in [dict(offload_train=True), dict(fsdp_frozen_params_in_forward_dtype=False)]:
        with pytest.raises(ValueError, match="--magi2-replicate-frozen"):
            Magi2TrainPipelineConfig.validate_args(Namespace(**replicated | change))
    with pytest.raises(ValueError, match="--magi2-cache-frozen-experts"):
        Magi2TrainPipelineConfig.validate_args(Namespace(**(keep | dict(magi2_fast_replay=False))))
    for change in [
        dict(magi2_cache_frozen_experts=False),
        dict(lora_target_modules=["shared_down_proj"]),
        dict(fsdp_attention_backend="_flash_3"),
        dict(ulysses_degree=2, ring_algorithm="gather"),
    ]:
        with pytest.raises(ValueError, match="--magi2-fast-replay"):
            Magi2TrainPipelineConfig.validate_args(Namespace(**args | change))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
