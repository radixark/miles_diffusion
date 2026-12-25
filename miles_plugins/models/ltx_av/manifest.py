"""LTX-AV (audio-video) model family plugin manifest."""

from miles.plugins import ModelFamilyPlugin

PLUGIN = ModelFamilyPlugin(
    model_family="ltx_av",
    config_cls_path="miles.backends.fsdp_utils.configs.ltx.LTXAVTrainPipelineConfig",
    hf_ckpt_name_patterns=(),
)


def register(registry) -> None:
    registry.register(PLUGIN.model_family, PLUGIN)
