"""Built-in reward plugin manifests (lightweight, zero heavy imports)."""

from miles.plugins import RewardPlugin

_BUILTIN_REWARDS: tuple[RewardPlugin, ...] = (
    RewardPlugin(rm_type="none", required_media=frozenset(), rm_fn=None),
    RewardPlugin(
        rm_type="pickscore",
        required_media=frozenset({"visual"}),
        rm_fn="miles.rollout.rm_hub.pickscore.pickscore_rm",
        colocate_flag="pickscore_reward_colocate",
        num_workers_flag="pickscore_num_workers",
        pool_cls_path="miles.rollout.rm_hub.pickscore.AsyncPickScorePool",
        exclusive_flags=(
            ("pickscore_num_workers", "--pickscore-num-workers"),
            ("pickscore_num_gpus_per_worker", "--pickscore-num-gpus-per-worker"),
            ("pickscore_reward_colocate", "--pickscore-reward-colocate"),
            ("pickscore_batch_size", "--pickscore-batch-size"),
            ("pickscore_processor_path", "--pickscore-processor-path"),
            ("pickscore_num_frames", "--pickscore-num-frames"),
            ("pickscore_model_path", "--pickscore-model-path"),
        ),
    ),
    RewardPlugin(
        rm_type="hps",
        required_media=frozenset({"visual"}),
        rm_fn="miles.rollout.rm_hub.hps.hps_rm",
        colocate_flag="hps_reward_colocate",
        num_workers_flag="hps_num_workers",
        pool_cls_path="miles.rollout.rm_hub.hps.AsyncHPSPool",
        exclusive_flags=(
            ("hps_num_workers", "--hps-num-workers"),
            ("hps_num_gpus_per_worker", "--hps-num-gpus-per-worker"),
            ("hps_reward_colocate", "--hps-reward-colocate"),
            ("hps_batch_size", "--hps-batch-size"),
            ("hps_version", "--hps-version"),
            ("hps_checkpoint_path", "--hps-checkpoint-path"),
        ),
    ),
    RewardPlugin(
        rm_type="hpsv3",
        required_media=frozenset({"visual"}),
        rm_fn="miles.rollout.rm_hub.hpsv3.hpsv3_rm",
        colocate_flag="hpsv3_reward_colocate",
        num_workers_flag="hpsv3_num_workers",
        pool_cls_path="miles.rollout.rm_hub.hpsv3.AsyncHPSv3Pool",
        exclusive_flags=(
            ("hpsv3_num_workers", "--hpsv3-num-workers"),
            ("hpsv3_num_gpus_per_worker", "--hpsv3-num-gpus-per-worker"),
            ("hpsv3_reward_colocate", "--hpsv3-reward-colocate"),
            ("hpsv3_batch_size", "--hpsv3-batch-size"),
            ("hpsv3_checkpoint_path", "--hpsv3-checkpoint-path"),
        ),
    ),
    RewardPlugin(
        rm_type="geneval",
        required_media=frozenset({"visual"}),
        rm_fn="miles.rollout.rm_hub.geneval.geneval_rm",
        colocate_flag="geneval_reward_colocate",
        num_workers_flag="geneval_num_workers",
        pool_cls_path="miles.rollout.rm_hub.geneval.AsyncGenEvalPool",
        exclusive_flags=(
            ("geneval_num_workers", "--geneval-num-workers"),
            ("geneval_num_gpus_per_worker", "--geneval-num-gpus-per-worker"),
            ("geneval_reward_colocate", "--geneval-reward-colocate"),
            ("geneval_batch_size", "--geneval-batch-size"),
            ("geneval_checkpoint_path", "--geneval-checkpoint-path"),
        ),
    ),
    RewardPlugin(
        rm_type="ocr",
        required_media=frozenset({"visual"}),
        rm_fn="miles.rollout.rm_hub.ocr.ocr_rm",
        exclusive_flags=(("ocr_num_workers", "--ocr-num-workers"),),
    ),
    RewardPlugin(
        rm_type="clap",
        required_media=frozenset({"audio"}),
        rm_fn="miles.rollout.rm_hub.clap.clap_rm",
        colocate_flag="clap_reward_colocate",
        num_workers_flag="clap_num_workers",
        pool_cls_path="miles.rollout.rm_hub.clap.AsyncClapPool",
        exclusive_flags=(
            ("clap_num_workers", "--clap-num-workers"),
            ("clap_num_gpus_per_worker", "--clap-num-gpus-per-worker"),
            ("clap_reward_colocate", "--clap-reward-colocate"),
            ("clap_batch_size", "--clap-batch-size"),
            ("clap_model_path", "--clap-model-path"),
        ),
    ),
    RewardPlugin(
        rm_type="dover",
        required_media=frozenset({"visual"}),
        rm_fn="miles.rollout.rm_hub.dover.dover_rm",
        colocate_flag="dover_reward_colocate",
        num_workers_flag="dover_num_workers",
        pool_cls_path="miles.rollout.rm_hub.dover.AsyncDOVERPool",
        exclusive_flags=(
            ("dover_num_workers", "--dover-num-workers"),
            ("dover_num_gpus_per_worker", "--dover-num-gpus-per-worker"),
            ("dover_reward_colocate", "--dover-reward-colocate"),
            ("dover_batch_size", "--dover-batch-size"),
            ("dover_checkpoint_path", "--dover-checkpoint-path"),
            ("dover_score_type", "--dover-score-type"),
        ),
    ),
    RewardPlugin(
        rm_type="audiobox",
        required_media=frozenset({"audio"}),
        rm_fn="miles.rollout.rm_hub.audiobox.audiobox_rm",
        colocate_flag="audiobox_reward_colocate",
        num_workers_flag="audiobox_num_workers",
        pool_cls_path="miles.rollout.rm_hub.audiobox.AsyncAudioboxPool",
        exclusive_flags=(
            ("audiobox_num_workers", "--audiobox-num-workers"),
            ("audiobox_num_gpus_per_worker", "--audiobox-num-gpus-per-worker"),
            ("audiobox_reward_colocate", "--audiobox-reward-colocate"),
            ("audiobox_batch_size", "--audiobox-batch-size"),
            ("audiobox_checkpoint_path", "--audiobox-checkpoint-path"),
            ("audiobox_score_type", "--audiobox-score-type"),
        ),
    ),
    RewardPlugin(
        rm_type="custom_api",
        required_media=frozenset({"visual"}),
        rm_fn="miles.rollout.rm_hub.api.custom_api_rm",
        api_config_flag="custom_api_rm_config",
        exclusive_flags=(("custom_api_rm_config", "--custom-api-rm-config"),),
    ),
    RewardPlugin(
        rm_type="openai_api",
        required_media=frozenset({"visual"}),
        rm_fn="miles.rollout.rm_hub.openai_api.openai_api_rm",
        api_config_flag="openai_api_rm_config",
        exclusive_flags=(("openai_api_rm_config", "--openai-api-rm-config"),),
    ),
)


def register(registry) -> None:
    for plugin in _BUILTIN_REWARDS:
        registry.register(plugin.rm_type, plugin)
