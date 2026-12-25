"""Wan2.2 model family plugin manifest."""

from miles.plugins import ModelFamilyPlugin

PLUGIN = ModelFamilyPlugin(
    model_family="wan2_2",
    config_cls_path="miles.backends.fsdp_utils.configs.wan2_2.Wan2_2TrainPipelineConfig",
    hf_ckpt_name_patterns=("wan2.2", "wan-2.2"),
    fsdp_parallel_plan_module="miles.backends.fsdp_utils.models.diffusers.wan2_2.parallel_plan",
    sft_encoder_modules={None: "miles.rollout.encoder_hub.wan2_2"},
    rollout_patch_modules={
        "wan": "miles.backends.sglang_diffusion_utils.monkey_patches.patch_wan_norm_ops",
    },
)


def register(registry) -> None:
    registry.register(PLUGIN.model_family, PLUGIN)
