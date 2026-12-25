"""Cosmos3 model family plugin manifest."""

from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import AtomicUpdateGroup
from miles.plugins import ModelFamilyPlugin

PLUGIN = ModelFamilyPlugin(
    model_family="cosmos3",
    config_cls_path="miles.backends.fsdp_utils.configs.cosmos3.Cosmos3TrainPipelineConfig",
    hf_ckpt_name_patterns=("cosmos3", "cosmos-3"),
    fsdp_parallel_plan_module="miles.backends.fsdp_utils.models.diffusers.cosmos3.parallel_plan",
    atomic_update_groups=(
        AtomicUpdateGroup(
            key="to_added_qkv",
            suffixes=(".add_q_proj.lora_A", ".add_k_proj.lora_A", ".add_v_proj.lora_A"),
            optional=True,
        ),
    ),
)


def register(registry) -> None:
    registry.register(PLUGIN.model_family, PLUGIN)
