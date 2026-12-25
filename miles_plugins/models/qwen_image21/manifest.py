"""Qwen-Image 2.1 model family plugin manifest."""

from miles.plugins import ModelFamilyPlugin

PLUGIN = ModelFamilyPlugin(
    model_family="qwen_image21",
    config_cls_path="miles.backends.fsdp_utils.configs.qwen_image21.QwenImage21TrainPipelineConfig",
    hf_ckpt_name_patterns=(
        "qwen-image-2.1",
        "qwen-image-21",
        "qwenimage21",
        "qwen_image_21",
        "qwen_image21",
    ),
    fsdp_parallel_plan_module="miles.backends.fsdp_utils.models.diffusers.qwen_image21.parallel_plan",
    rollout_patch_modules={
        "qwen_image21": "miles.backends.sglang_diffusion_utils.monkey_patches.patch_qwen_image21",
    },
)


def register(registry) -> None:
    registry.register(PLUGIN.model_family, PLUGIN)
