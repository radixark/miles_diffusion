from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.backends.fsdp_utils.arguments import validate_attention_output_cache_args
from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig
from miles.backends.fsdp_utils.configs.sd3 import SD3TrainPipelineConfig


def _args(**overrides):
    """An H3 run that keeps attention outputs."""
    return Namespace(
        **(
            {
                "gradient_checkpointing_attention_output_cache_gib": 56.0,
                "gradient_checkpointing": True,
                "debug_skip_optimizer_step": False,
                "model_backend_path": H3TrainPipelineConfig.model_backend_path,
                "fsdp_attention_backend": "_flash_4",
                "sequence_parallel_size": 1,
            }
            | overrides
        )
    )


def test_a_run_that_can_keep_attention_outputs_is_accepted():
    validate_attention_output_cache_args(_args(), H3TrainPipelineConfig)
    validate_attention_output_cache_args(_args(fsdp_attention_backend="_flash_3"), H3TrainPipelineConfig)
    # 0 keeps none: nothing else is read
    validate_attention_output_cache_args(
        Namespace(gradient_checkpointing_attention_output_cache_gib=0.0), SD3TrainPipelineConfig
    )


@pytest.mark.parametrize(
    "overrides,train_pipeline_config_cls,message",
    [
        ({"gradient_checkpointing_attention_output_cache_gib": -1.0}, H3TrainPipelineConfig, "0 or more"),
        ({"gradient_checkpointing_attention_output_cache_gib": float("inf")}, H3TrainPipelineConfig, "finite"),
        ({"gradient_checkpointing_attention_output_cache_gib": float("nan")}, H3TrainPipelineConfig, "finite"),
        ({"gradient_checkpointing": False}, H3TrainPipelineConfig, "add --gradient-checkpointing"),
        ({"debug_skip_optimizer_step": True}, H3TrainPipelineConfig, "--debug-skip-optimizer-step skips"),
        ({}, SD3TrainPipelineConfig, "has no attention output cache"),
        # the Diffusers class of H3, which docs/models/h3 names as an alternative backend
        ({"model_backend_path": SD3TrainPipelineConfig.model_backend_path}, H3TrainPipelineConfig, "its own model"),
        ({"fsdp_attention_backend": "native"}, H3TrainPipelineConfig, "_flash_3 / _flash_4 only"),
        ({"fsdp_attention_backend": None}, H3TrainPipelineConfig, "_flash_3 / _flash_4 only"),
        ({"sequence_parallel_size": 4}, H3TrainPipelineConfig, "sequence parallelism"),
    ],
)
def test_a_cache_no_training_forward_would_use_is_rejected(overrides, train_pipeline_config_cls, message):
    """Each of these would start the run and keep nothing, or fail when the models load, minutes in."""
    with pytest.raises(ValueError, match=message):
        validate_attention_output_cache_args(_args(**overrides), train_pipeline_config_cls)
