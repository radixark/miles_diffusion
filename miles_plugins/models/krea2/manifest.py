"""Krea2 model family plugin manifest."""

from miles.plugins import ModelFamilyPlugin

PLUGIN = ModelFamilyPlugin(
    model_family="krea2",
    config_cls_path="miles.backends.fsdp_utils.configs.krea2.Krea2TrainPipelineConfig",
    hf_ckpt_name_patterns=("krea-2",),
    fsdp_parallel_plan_module="miles.backends.fsdp_utils.models.diffusers.krea2.parallel_plan",
)


def register(registry) -> None:
    registry.register(PLUGIN.model_family, PLUGIN)
