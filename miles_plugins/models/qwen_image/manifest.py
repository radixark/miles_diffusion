"""Qwen-Image model family plugin manifest."""

from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import AtomicUpdateGroup
from miles.plugins import ModelFamilyPlugin

PLUGIN = ModelFamilyPlugin(
    model_family="qwen_image",
    config_cls_path="miles.backends.fsdp_utils.configs.qwen_image.QwenImageTrainPipelineConfig",
    hf_ckpt_name_patterns=("qwen-image",),
    fsdp_parallel_plan_module="miles.backends.fsdp_utils.models.diffusers.qwen_image.parallel_plan",
    atomic_update_groups=(
        AtomicUpdateGroup(
            key="to_added_qkv",
            suffixes=(".add_q_proj.lora_A", ".add_k_proj.lora_A", ".add_v_proj.lora_A"),
            optional=True,
        ),
    ),
    rollout_patch_modules={
        "qwen_image": "miles.backends.sglang_diffusion_utils.monkey_patches.patch_qwen_image",
    },
)


def register(registry) -> None:
    registry.register(PLUGIN.model_family, PLUGIN)
