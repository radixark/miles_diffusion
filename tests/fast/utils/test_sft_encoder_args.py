"""SFT argument validation.

    --loss-type sft_loss ──► requires the convert and rollout-log paths; its prepare / loss hooks come from the
                             loss hub, so a --custom-prepare-train-batch-path is rejected
    producer   built-in ──► --sft-encoder-checkpoint required, encoder validates its args
               external ──► no encoder requirement
    --fsdp-flow-shift        "5" is the visual shift, "visual=12,audio=3" keys each stream; visual required, > 0
    --fsdp-supervised-streams comma-separated, visual required, only visual / audio known
    --diffusion-task         must be one of the config's tasks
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
    parse_stream_flow_shifts,
    parse_stream_names,
    set_default_diffusion_args,
)


@pytest.fixture
def args(monkeypatch: pytest.MonkeyPatch) -> Namespace:
    from miles.backends.fsdp_utils.configs import train_pipeline_config

    class Config:
        model_backend_path = "external.Backend"
        primary_stream = "visual"
        forward_extra_streams = ()
        multistream_rl_losses = frozenset()
        supports_cfg_training = True
        tasks = ("t2v",)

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
