"""SFT argument validation.

    --loss-type sft_loss ──► requires the convert and rollout-log paths; its prepare / loss hooks come from the
                             loss hub, so a --custom-prepare-train-batch-path is rejected
    producer   built-in ──► --sft-encoder-checkpoint required, encoder validates its args
               external ──► no encoder requirement
    --fsdp-flow-shift        "5" is the visual shift, "visual=12,audio=3" keys each stream; visual required, > 0
    --fsdp-supervised-streams comma-separated, visual required, only visual / audio known
    --diffusion-task         must be one of the config's tasks
    --sft-encoder-backend    sglang needs a family with encoder pools and --sft-encoder-pool-gpus naming every pool,
                             adding up to --rollout-num-gpus
"""

import shlex
import sys
from argparse import Namespace

import pytest

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

from miles.backends.fsdp_utils.arguments import load_fsdp_args
from miles.utils.arguments import (
    get_miles_extra_args_provider,
    miles_validate_args,
    parse_sft_encoder_pool_gpus,
    parse_stream_flow_shifts,
    parse_stream_names,
    resolve_sft_encoder_pool_stages,
    set_default_diffusion_args,
    validate_sft_encoder_backend_args,
)


@pytest.fixture
def args(monkeypatch: pytest.MonkeyPatch) -> Namespace:
    from miles.backends.fsdp_utils.configs import train_pipeline_config

    class Config:
        model_backend_path = "external.Backend"
        primary_stream = "visual"
        forward_extra_streams = ()
        supports_cfg_training = True
        tasks = ("t2v",)

        default_video_fps = None

        @classmethod
        def validate_args(cls, args: Namespace) -> None:
            pass

    config = Config
    monkeypatch.setattr(train_pipeline_config, "get_train_pipeline_config_cls", lambda family: config)
    monkeypatch.setattr(
        sys,
        "argv",
        shlex.split(
            "test --hf-checkpoint external-checkpoint --diffusion-model-family wan2_2 --diffusion-task t2v "
            "--train-only --loss-type sft_loss --prompt-data dataset.yaml "
            "--rollout-function-path external.generate --fsdp-flow-shift 5 "
            "--rollout-batch-size 1 --global-batch-size 1 --num-rollout 1 "
            "--actor-num-gpus-per-node 1 --micro-batch-size 1 "
            "--custom-convert-samples-to-train-data-path external.convert "
            "--custom-rollout-log-function-path external.log"
        ),
    )
    result = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
    set_default_diffusion_args(result)
    return result


def test_flow_shift_is_keyed_by_stream(args: Namespace) -> None:
    # --fsdp-flow-shift 5 is the visual shift; name=value terms key each stream.
    assert args.fsdp_flow_shift == {"visual": 5.0}
    assert parse_stream_flow_shifts("visual=12,audio=3") == {"visual": 12.0, "audio": 3.0}


@pytest.mark.parametrize(
    "flow_shift,message", [({"audio": 3.0}, "visual"), ({"visual": 5.0, "audio": float("nan")}, "positive")]
)
def test_flow_shift_rejects_missing_visual_and_bad_values(args: Namespace, flow_shift, message) -> None:
    args.fsdp_flow_shift = flow_shift
    with pytest.raises(ValueError, match=message):
        miles_validate_args(args)


def test_task_outside_config_tasks_is_rejected(args: Namespace) -> None:
    args.diffusion_task = "t2i"
    with pytest.raises(ValueError, match="trains --diffusion-task"):
        miles_validate_args(args)


def test_supervised_streams_are_comma_separated(args: Namespace) -> None:
    # Both streams by default; "visual,audio" names them like --fsdp-flow-shift's terms.
    miles_validate_args(args)
    assert args.fsdp_supervised_streams == ["visual", "audio"]
    assert parse_stream_names("visual,audio") == ["visual", "audio"]


@pytest.mark.parametrize("streams,message", [(["audio"], "include visual"), (["visual", "audoi"], "visual and audio")])
def test_supervised_streams_reject_missing_visual_and_unknown_names(args: Namespace, streams, message) -> None:
    args.fsdp_supervised_streams = streams
    with pytest.raises(ValueError, match=message):
        miles_validate_args(args)


def test_external_producer_needs_no_builtin_encoder(args: Namespace) -> None:
    args.diffusion_model_family = "external"
    assert args.sft_encoder_checkpoint is None
    miles_validate_args(args)


def test_builtin_producer_still_requires_checkpoint(args: Namespace) -> None:
    args.rollout_function_path = "miles.rollout.sft_rollout.generate_rollout"
    with pytest.raises(ValueError, match="sft-encoder-checkpoint"):
        miles_validate_args(args)


def test_sft_loss_rejects_a_prepare_path(args: Namespace) -> None:
    # The SFT hooks come from the loss hub; a path would be a second, possibly different, source.
    args.custom_prepare_train_batch_path = "external.prepare"
    with pytest.raises(ValueError, match="read only under --loss-type custom_loss"):
        miles_validate_args(args)


def test_external_producer_still_requires_the_convert_hook(args: Namespace) -> None:
    args.custom_convert_samples_to_train_data_path = None
    with pytest.raises(ValueError, match="custom-convert-samples-to-train-data-path"):
        miles_validate_args(args)


class _PooledEncoder:
    @staticmethod
    def sglang_encoder_pools() -> dict:
        return {"text": "text_stage", "target": "target_stage"}

    @staticmethod
    def sglang_stage_specs() -> tuple:
        return (
            Namespace(name="text_stage", outputs=("extra.text",)),
            Namespace(name="unplaced_stage", outputs=("latents",)),
            Namespace(name="target_stage", outputs=("extra.rows", "extra.grid")),
        )


def _backend_args(**overrides) -> Namespace:
    base = dict(
        sft_encoder_backend="sglang",
        sft_encoder_pool_gpus=parse_sft_encoder_pool_gpus("text=1,target=3"),
        rollout_num_gpus=4,
        sft_offload_encoder=False,
        colocate=False,
        diffusion_model_family="h3",
        diffusion_task="t2va",
    )
    return Namespace(**(base | overrides))


def test_sglang_encoder_backend_accepts_pools_that_fill_the_rollout_gpus() -> None:
    assert _backend_args().sft_encoder_pool_gpus == {"text": 1, "target": 3}
    validate_sft_encoder_backend_args(_backend_args(), _PooledEncoder)


def test_each_pools_stage_and_outputs_are_read_from_the_familys_contracts() -> None:
    assert resolve_sft_encoder_pool_stages(_PooledEncoder) == {
        "text": {"stage": "text_stage", "outputs": ["extra.text"]},
        "target": {"stage": "target_stage", "outputs": ["extra.rows", "extra.grid"]},
    }


@pytest.mark.parametrize(
    "overrides,encoder_module,message",
    [
        ({}, object, "has no encoder pools"),
        ({"sft_encoder_pool_gpus": None}, _PooledEncoder, "at least one GPU for each"),
        ({"sft_encoder_pool_gpus": {"text": 4}}, _PooledEncoder, "at least one GPU for each"),
        ({"sft_encoder_pool_gpus": {"text": 0, "target": 4}}, _PooledEncoder, "at least one GPU for each"),
        ({"rollout_num_gpus": 8}, _PooledEncoder, "rollout-num-gpus GPUs, which is 8"),
        ({"sft_offload_encoder": True}, _PooledEncoder, "sft-offload-encoder"),
        ({"colocate": True}, _PooledEncoder, "instead of --colocate"),
        ({"sft_encoder_backend": "local"}, _PooledEncoder, "pass --sft-encoder-backend sglang"),
    ],
)
def test_sglang_encoder_backend_rejects_unservable_pool_layouts(overrides, encoder_module, message) -> None:
    with pytest.raises(ValueError, match=message):
        validate_sft_encoder_backend_args(_backend_args(**overrides), encoder_module)


def test_sglang_encoder_backend_is_rejected_for_an_external_producer(args: Namespace) -> None:
    # The fixture's rollout function is external: no pools would be launched for it to use.
    args.sft_encoder_backend = "sglang"
    with pytest.raises(ValueError, match="brings its own encoders"):
        miles_validate_args(args)
