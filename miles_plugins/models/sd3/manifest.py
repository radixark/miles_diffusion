"""SD3 model family plugin manifest."""

from miles.plugins import ModelFamilyPlugin

PLUGIN = ModelFamilyPlugin(
    model_family="sd3",
    config_cls_path="miles.backends.fsdp_utils.configs.sd3.SD3TrainPipelineConfig",
    hf_ckpt_name_patterns=("stable-diffusion-3", "sd3"),
    fsdp_parallel_plan_module="miles.backends.fsdp_utils.models.diffusers.sd3.parallel_plan",
)


def register(registry) -> None:
    registry.register(PLUGIN.model_family, PLUGIN)
