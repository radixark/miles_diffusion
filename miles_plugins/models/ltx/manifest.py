"""LTX (video-only) model family plugin manifest."""

from miles.plugins import ModelFamilyPlugin

PLUGIN = ModelFamilyPlugin(
    model_family="ltx",
    config_cls_path="miles.backends.fsdp_utils.configs.ltx.LTXTrainPipelineConfig",
    hf_ckpt_name_patterns=("ltx",),
    rollout_patch_modules={
        "ltx": "miles.backends.sglang_diffusion_utils.monkey_patches.patch_ltx2_disable_av_cross",
    },
)


def register(registry) -> None:
    registry.register(PLUGIN.model_family, PLUGIN)
