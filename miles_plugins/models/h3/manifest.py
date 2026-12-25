"""MiniMax H3 (audio-video) model family plugin manifest."""

from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import AtomicUpdateGroup
from miles.plugins import ModelFamilyPlugin

PLUGIN = ModelFamilyPlugin(
    model_family="h3",
    config_cls_path="miles.backends.fsdp_utils.configs.h3.H3TrainPipelineConfig",
    hf_ckpt_name_patterns=("minimax-h3", "minimax_h3", "/h3"),
    fsdp_parallel_plan_module="miles.backends.fsdp_utils.models.diffusers.h3.parallel_plan",
    atomic_update_groups=(
        AtomicUpdateGroup(
            key="qkv_proj",
            suffixes=(".attn.to_q.lora_A", ".attn.to_k.lora_A", ".attn.to_v.lora_A"),
            optional=True,
        ),
    ),
    sft_encoder_modules={
        "ref2va": "miles.rollout.encoder_hub.h3.ref2va",
        None: "miles.rollout.encoder_hub.h3.t2va",
    },
)


def register(registry) -> None:
    registry.register(PLUGIN.model_family, PLUGIN)
