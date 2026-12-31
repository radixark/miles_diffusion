"""Command-line arguments for diffusion training.

`diffusion-` marks the modality, so a CLI merged with miles LLM says what a flag is for:

  - Prefix concepts from diffusion modelling — denoising, SDE, CFG, latents, frames.
  - Not generic ML/RL — clipping, KL, EMA, LoRA, batching — nor what `lora-` etc. place.
  - `fsdp-`/`rollout-` mark the side: `--fsdp-flow-shift` vs `--diffusion-flow-shift`.

Shared concepts miles names differently (`--diffusion-clip-range` vs `--eps-clip`) keep
the prefix until the CLIs merge; stripping it early leaves two names for one idea.
"""

import argparse
import json
import logging
import math
import os
import uuid
from typing import Any

import yaml

from miles.backends.fsdp_utils.configs import train_pipeline_config
from miles.backends.fsdp_utils.loss_hub import LOSS_HOOKS, get_loss_hooks, loss_supports_stream_views
from miles.backends.sglang_diffusion_utils.arguments import add_sglang_diffusion_arguments
from miles.backends.sglang_diffusion_utils.arguments import validate_args as sglang_validate_args
from miles.rollout.rm_hub import COLOCATED_RM_NAMES, requires_decoded_media, resolve_reward_weights_by_stream_view
from miles.streams.view import STREAM_FILTER_POLICIES, STREAM_MODES, build_stream_views
from miles.utils.api_rm_config import resolve_api_rm_configs
from miles.utils.eval_config import EvalDatasetConfig, build_eval_dataset_configs, ensure_dataset_list
from miles.utils.logging_utils import configure_logger
from miles.utils.output_store import parse_size, plugin_keeps_read_buffers
from miles.utils.trainer_config import compute_trainer_args, compute_trainer_configs

logger = logging.getLogger(__name__)


def reset_arg(parser, name, **kwargs):
    """
    Reset the default value of a Megatron argument.
    :param parser: The argument parser.
    :param name: The name of the argument to reset.
    :param default: The new default value.
    """
    for action in parser._actions:
        if name in action.option_strings:
            if "default" in kwargs:
                action.default = kwargs["default"]
            break
    else:
        parser.add_argument(name, **kwargs)


def parse_stream_flow_shifts(value: str) -> dict[str, float]:
    """``"12"`` -> {"visual": 12.0}; ``"visual=12,audio=3"`` -> {"visual": 12.0, "audio": 3.0}."""
    if "=" not in value:
        return {"visual": float(value)}
    stream_flow_shifts = {}
    for term in value.split(","):
        stream_name, _, shift = term.strip().partition("=")
        stream_flow_shifts[stream_name] = float(shift)
    return stream_flow_shifts


def _parse_per_stream(value: str, cast) -> dict[str | None, Any]:
    """``"x"`` -> {None: x}, one value for every stream; ``"visual=x,audio=y"`` -> a value per named stream."""
    if "=" not in value:
        return {None: cast(value)}
    terms = [(name.strip(), item.strip()) for name, _, item in (term.partition("=") for term in value.split(","))]
    names = [name for name, _ in terms]
    # A dict would keep the last of two values and hide the repeat from the check against the run's streams.
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"a stream is named twice in {value!r}")
    return {name: cast(item) for name, item in terms}


def parse_stream_sde_types(value: str) -> dict[str | None, str]:
    return _parse_per_stream(value, str)


def parse_stream_noise_levels(value: str) -> dict[str | None, float]:
    return _parse_per_stream(value, float)


def parse_stream_kl_betas(value: str) -> dict[str | None, float]:
    return _parse_per_stream(value, float)


def parse_stream_log_prob_weights(value: str) -> dict[str | None, float]:
    return _parse_per_stream(value, float)


def _resolve_per_stream(flag: str, values: dict[str | None, Any], streams: tuple[str, ...]) -> dict[str, Any]:
    if set(values) == {None}:
        return dict.fromkeys(streams, values[None])
    if set(values) != set(streams):
        raise ValueError(
            f"{flag} names the streams {sorted(values)}; give one value, or one for each of {list(streams)}"
        )
    return {stream_name: values[stream_name] for stream_name in streams}


def parse_hf_checkpoint_components(value: str) -> dict[str, str]:
    """``"transformer=transformer_ref"`` -> {"transformer": "transformer_ref"}: a checkpoint component per module."""
    terms = [tuple(name.strip() for name in term.split("=")) for term in value.split(",")]
    if any(len(term) != 2 or not all(term) for term in terms):
        raise argparse.ArgumentTypeError(f"expected <module>=<component>[,<module>=<component>...], got {value!r}")
    module_names = [module_name for module_name, _ in terms]
    # A dict would keep the last of two components and train weights the command does not show.
    if len(set(module_names)) != len(module_names):
        raise argparse.ArgumentTypeError(f"a module is named twice in {value!r}")
    return dict(terms)


def _resolve_supervised_streams(args, streams: tuple[str, ...], config_name: str) -> list[str]:
    """The streams the main objective trains. A rollout loss on a forward that reads several has to name them."""
    supervised = args.fsdp_supervised_streams
    if args.loss_type == "sft_loss":
        # An SFT pair comes from a dataset: these are supervised among the streams it carries.
        return ["visual", "audio"] if supervised is None else supervised
    if supervised is None:
        if len(streams) > 1:
            raise ValueError(
                f"{config_name}'s forward reads the streams {list(streams)}: name the ones the main objective trains "
                f'with --fsdp-supervised-streams, "{",".join(streams)}" for every stream or "{args.primary_stream}" '
                "for that stream alone"
            )
        return [args.primary_stream]
    if len(set(supervised)) != len(supervised) or not set(supervised) <= set(streams):
        raise ValueError(
            f"--fsdp-supervised-streams names streams {config_name}'s forward reads, {list(streams)}, each once; "
            f"got {supervised}"
        )
    return supervised


# The removed --rollout-extra-streams and the value resolved from the model config: neither is a key a config file sets.
_STREAM_LIST_KEYS = ("rollout_extra_streams", "forward_extra_streams")


def parse_stream_names(value: str) -> list[str]:
    """``"visual,audio"`` -> ["visual", "audio"]."""
    return [stream_name.strip() for stream_name in value.split(",")]


def get_miles_extra_args_provider(add_custom_arguments=None):
    def add_miles_arguments(parser):
        # Ray
        def add_cluster_arguments(parser):
            parser.add_argument("--actor-num-nodes", type=int, default=1, help="Number of nodes for training actor")
            parser.add_argument(
                "--actor-num-gpus-per-node", type=int, default=8, help="Number of gpus per node for training actor"
            )
            parser.add_argument(
                "--rollout-num-gpus",
                type=int,
                default=None,
                help=(
                    "Number of GPUs for rollout-side work. For train-only SFT, leave unset to colocate encoders "
                    "with training or set it to reserve dedicated encoder GPUs, which also lets encoding overlap "
                    "training. Under --colocate this is overridden to actor_num_gpus_per_node * actor_num_nodes."
                ),
            )
            parser.add_argument(
                "--rollout-num-gpus-per-engine",
                type=int,
                default=1,
                help="Number of GPUs per inference engine, just like the tp_size in sglang.",
            )
            parser.add_argument(
                "--num-gpus-per-node",
                type=int,
                default=8,
                help=(
                    "Number of gpus per node for rollout."
                    "Notice: If you are going to use less than 8 gpus per node under colocate mode, you should set this number."
                ),
            )
            parser.add_argument(
                "--colocate",
                action="store_true",
                default=False,
                help=(
                    "Whether to colocate the inference engines and the actor. "
                    "Turning this on will also set --offload to true."
                ),
            )
            parser.add_argument(
                "--offload",
                action="store_true",
                default=False,
                help=("Equivalent to --offload-train + --offload-rollout. "),
            )
            parser.add_argument(
                "--offload-train",
                action=argparse.BooleanOptionalAction,
                help=(
                    "Whether to offload the training actor to CPU during training. "
                    "Defaults to on when --colocate is set."
                ),
            )
            parser.add_argument(
                "--offload-rollout",
                action=argparse.BooleanOptionalAction,
                help=(
                    "Whether to offload the rollout generator to CPU during training. "
                    "Defaults to on when --colocate is set."
                ),
            )
            parser.add_argument(
                "--offload-rollout-drop-weights",
                action="store_true",
                default=False,
                help=(
                    "While the engines sleep, free the trained modules' weights instead of copying them to host "
                    "memory; the weight sync that follows every sleep rewrites them. Needs an sglang-diffusion with "
                    "drop_weights on /release_memory_occupation; an older one ignores it and copies."
                ),
            )
            parser.add_argument(
                "--skip-train-actor-gc-collect",
                action="store_true",
                help=(
                    "Skip gc.collect() in the train actor's clear_memory after each rollout's training; "
                    "torch.cuda.empty_cache() still runs. A full collection over a large actor process costs "
                    "0.2-0.5 s per rollout and frees no GPU memory."
                ),
            )

            reset_arg(parser, "--distributed-backend", type=str, default="nccl")
            reset_arg(parser, "--distributed-timeout-minutes", type=int, default=10)

            return parser

        def add_train_arguments(parser):
            parser.add_argument(
                "--train-backend",
                type=str,
                choices=["fsdp"],
                default="fsdp",
                help="The backend for training.",
            )
            parser.add_argument(
                "--fsdp-master-dtype",
                type=str,
                default="fp32",
                choices=["fp16", "bf16", "fp32"],
                help=(
                    "dtype for the FSDP-wrapped master copy of the model. "
                    "Loaded at this dtype, sharded at this dtype, optimizer state "
                    "lives at this precision. fp32 (default) gives proper "
                    "mixed-precision training when paired with a lower "
                    "--diffusion-forward-dtype."
                ),
            )
            parser.add_argument(
                "--fsdp-reduce-dtype",
                type=str,
                default="fp32",
                choices=["fp16", "bf16", "fp32"],
                help=(
                    "dtype for FSDP MixedPrecisionPolicy.reduce_dtype "
                    "(grad reduce-scatter precision). fp32 (default) keeps "
                    "multi-rank gradient sums numerically stable; bf16 matches "
                    "flow_grpo's all-bf16 mixed-precision policy at the cost "
                    "of bf16 add-non-associativity noise across ranks."
                ),
            )
            parser.add_argument(
                "--fsdp-frozen-params-in-forward-dtype",
                action="store_true",
                help=(
                    "Store frozen parameters (a LoRA model's base, the teacher and reference models) in the dtype "
                    "the forward reads them in, cast once at load, instead of --fsdp-master-dtype: the same "
                    "forward values from half the memory under an fp32 master and a bf16 forward. Trainable "
                    "parameters and their optimizer state keep --fsdp-master-dtype."
                ),
            )
            parser.add_argument(
                "--fsdp-flow-shift",
                type=parse_stream_flow_shifts,
                default=None,
                help=(
                    "Flow-matching shift of the SFT training sigma grid per latent stream, e.g. "
                    '"visual=12,audio=3"; a bare number is the visual shift. DMD2 noises its critic on this '
                    "grid; other RL pairs carry their rollout sigmas instead. "
                    "Distinct from --diffusion-flow-shift, which configures the rollout engine."
                ),
            )
            parser.add_argument(
                "--fsdp-supervised-streams",
                type=parse_stream_names,
                default=None,
                help=(
                    'Comma-separated latent streams the main objective trains, e.g. "visual,audio": SFT supervises '
                    "them, Flow-GRPO scores them, DMD2 distills them, and DiffusionNFT / DiffusionART optimize them "
                    "via --stream-mode. A stream left out is still fed to the DiT, keeping its native joint input, but "
                    "the main objective skips it. SFT defaults to visual,audio among the streams the pair carries; a "
                    "rollout loss on a model whose forward reads several streams must name them."
                ),
            )
            parser.add_argument(
                "--stream-mode",
                type=str,
                choices=list(STREAM_MODES),
                default=None,
                help=(
                    "How multiple --fsdp-supervised-streams project into StreamView(s) for losses that support stream "
                    "views (such as --loss-type nft or art): 'separate' gives each supervised stream its own "
                    "StreamView, advantage/guidance, and loss term summed as sum_i w_i * L_i (weighted by "
                    "--stream-loss-weight without dividing by sum_i w_i); 'flatten' concatenates all supervised "
                    "streams into one 'joint' StreamView with one shared advantage/guidance and per-element mean "
                    "reduction (weighting each stream by its latent element count)."
                ),
            )
            parser.add_argument(
                "--stream-loss-weight",
                type=str,
                default=None,
                help=(
                    "Per-stream loss weights under --stream-mode separate, e.g. 'visual=1.0,audio=0.5'. Multiplies "
                    "each stream view's loss directly as sum_i w_i * L_i without normalizing by sum_i w_i; omitted "
                    "supervised streams default to 1.0."
                ),
            )
            parser.add_argument(
                "--stream-filter-policy",
                type=str,
                choices=list(STREAM_FILTER_POLICIES),
                default=None,
                help=(
                    "Dynamic zero-std prompt-group filter policy when multiple stream views and "
                    "--dynamic-sampling-filter-path are active (--stream-mode separate; defaults to 'any'): "
                    "'any' keeps a prompt group when at least one view has non-zero reward std; 'all' "
                    "requires every view to have non-zero std; 'primary' checks only the primary stream view."
                ),
            )
            parser.add_argument(
                "--diffusion-forward-dtype",
                type=str,
                default="bf16",
                choices=["fp16", "bf16", "fp32"],
                help=(
                    "dtype for the DiT forward compute. Used in three places "
                    "with the same value: sglang-d rollout engine, FSDP "
                    "MixedPrecisionPolicy.param_dtype on the training side, "
                    "and the training-side input cast that matches rollout "
                    "for log-prob alignment."
                ),
            )
            parser.add_argument(
                "--train-env-vars",
                type=json.loads,
                default="{}",
                help="Extra environment variables for training process, e.g. PyTorch memory management ones.",
            )

            return parser

        # rollout
        def add_rollout_arguments(parser):
            parser.add_argument(
                "--hf-checkpoint",
                type=str,
                default=None,
                help=(
                    "The diffusers pipeline to train, as a HuggingFace repo id or a local directory. "
                    "One value serves three readers, so they cannot disagree: the training side loads "
                    "the components from it, the sglang-d engine serves it, and the model "
                    "family is matched from its name unless --diffusion-model-family says otherwise. "
                    "Required."
                ),
            )
            parser.add_argument(
                "--rollout-function-path",
                type=str,
                default="miles.rollout.sglang_rollout.generate_rollout",
                help=(
                    "Path to the rollout generation function."
                    "You should use this model to create your own custom rollout function, "
                    "and then set this to the path of your custom rollout function. "
                    "The signature of the function should be "
                    "`def generate_rollout(args, rollout_id, *, evaluation=False) -> list[list[Sample]]`"
                    "and within the output sample, you should at least set `tokens`, `response_length`, `reward` "
                    "and `truncated`."
                ),
            )
            parser.add_argument(
                "--diffusion-model-family",
                type=str,
                default=None,
                help=(
                    "Registered family key, e.g. sd3, wan2_2, ltx, qwen_image, qwen_image21. Default: the longest "
                    "name pattern in --hf-checkpoint, so Qwen-Image-2.1 resolves to qwen_image21. Pass it when "
                    "the checkpoint does not carry the family name, which your own local weights usually do "
                    "not, or when two families train one checkpoint: an LTX-2.3 name resolves to ltx (video "
                    "alone), and ltx_av (video with audio) is only ever named here. Use "
                    "--train-pipeline-config-path instead for a family that is not registered."
                ),
            )
            parser.add_argument(
                "--diffusion-task",
                type=str,
                default=None,
                help=(
                    "Task to train, one of the family TrainPipelineConfig's tasks: input-to-output in SGLang's "
                    "ModelTaskType terms (t2i, t2v), or the family's own SGLang request task (H3: t2va, ref2va). "
                    "Required unless the config declares no tasks."
                ),
            )
            parser.add_argument(
                "--train-pipeline-config-path",
                type=str,
                default=None,
                help="TrainPipelineConfig class path; default resolved from the model family.",
            )
            parser.add_argument(
                "--model-backend-path",
                type=str,
                default=None,
                help="Model backend class path, constructed with the family config; default from the family config.",
            )
            parser.add_argument(
                "--diffusion-num-steps",
                type=int,
                default=10,
                help="Number of diffusion inference steps for rollout.",
            )
            parser.add_argument(
                "--diffusion-flow-shift",
                type=float,
                default=None,
                help=(
                    "Flow-matching shift for the generation schedule. Passed to the rollout "
                    "engine at launch as its pipeline-config flow_shift override, so both "
                    "the rollout and eval schedulers use it. None = engine default "
                    "(12.0 for Wan2.2-T2V-A14B)."
                ),
            )
            parser.add_argument(
                "--rollout-microgroup-size",
                type=int,
                default=1,
                help="Samples per prompt sent in one rollout request (sub-batch of the group).",
            )
            parser.add_argument(
                "--rollout-video-dtype",
                type=str,
                choices=["keep", "uint8"],
                default="keep",
                help=(
                    "Dtype of the decoded video in rollout and eval responses. 'keep' returns the "
                    "engine's raw float tensor; 'uint8' quantises engine-side with the same "
                    "formula the reward path applies, cutting the response body (with --use-output-store, "
                    "the stored output) ~4x. Use "
                    "'keep' for any consumer that needs the unquantised tensor."
                ),
            )
            parser.add_argument(
                "--video-fps",
                "--diffusion-fps",
                type=float,
                default=None,
                help="The fps the video renders at, sent to the engine; rewards read the video by it and saved media "
                "play at it. Defaults to the model family's (its TrainPipelineConfig.default_video_fps).",
            )
            parser.add_argument(
                "--diffusion-output-num-frames",
                type=int,
                default=1,
                help="Frame count of the trained media: decoded rollout frames, SFT encode frames per clip. Wan2.2 MVP "
                "uses 1. An H3 rollout renders at 24 fps for 4 to 15 s.",
            )
            parser.add_argument(
                "--diffusion-guidance-scale",
                type=float,
                default=4.0,
                help="Guidance scale for diffusion rollout.",
            )
            parser.add_argument(
                "--diffusion-guidance-scale-2",
                type=float,
                default=None,
                help="Optional Wan2.2 low-noise guidance scale for diffusion rollout.",
            )
            parser.add_argument(
                "--diffusion-noise-level",
                type=parse_stream_noise_levels,
                default="0.7",
                help=(
                    "SDE noise level for diffusion rollout (matches flow_grpo sample.noise_level). One value for every "
                    'latent stream, or one per stream, e.g. "visual=0.7,audio=0.3"; positive for an sde or cps stream, '
                    "ignored by an ode stream."
                ),
            )
            parser.add_argument(
                "--diffusion-height",
                type=int,
                default=512,
                help="Height of the trained media: rollout output height; SFT target media must already have it. "
                "An H3 rollout takes one of its canvases at short edge 768, or, with a warning, a canvas an "
                "aspect-ratio preset renders at its own short edge.",
            )
            parser.add_argument(
                "--diffusion-width",
                type=int,
                default=512,
                help="Width of the trained media: rollout output width; SFT target media must already have it. "
                "An H3 rollout takes one of its canvases; see --diffusion-height.",
            )
            parser.add_argument(
                "--diffusion-h3-reference-resize-mode",
                type=str,
                default="diffusers",
                help="MiniMax H3 reference_resize_mode (diffusers, max or match) sent with every rollout and eval "
                "request; diffusers is sgl-d's default.",
            )
            parser.add_argument(
                "--diffusion-audio-flow-shift",
                type=float,
                default=3.0,
                help="MiniMax H3 audio_flow_shift for rollout.",
            )
            parser.add_argument(
                "--diffusion-negative-prompt",
                type=str,
                default=None,
                help="Negative prompt for sglang-diffusion POST /rollout/generate.",
            )
            parser.add_argument(
                "--diffusion-true-cfg-scale",
                type=float,
                default=None,
                help="Optional true_cfg_scale for sglang-diffusion POST /rollout/generate.",
            )
            parser.add_argument(
                "--diffusion-generator-device",
                type=str,
                default="cuda",
                help="generator_device field for POST /rollout/generate.",
            )
            parser.add_argument(
                "--diffusion-quality",
                type=str,
                choices=["exact", "lossless", "high"],
                default="exact",
                help="sglang-diffusion request quality level; exact is the bit-identical reference path.",
            )
            parser.add_argument(
                "--diffusion-sde-type",
                type=parse_stream_sde_types,
                default="sde",
                help=(
                    "Rollout dynamics: sde, cps or ode. One value for every latent stream, or one per stream, "
                    'e.g. "visual=cps,audio=ode"; Flow-GRPO scores only the non-ode streams, which have to be '
                    "the --fsdp-supervised-streams."
                ),
            )
            parser.add_argument(
                "--sde-step-backend-path",
                type=str,
                default=None,
                help="SdeStepBackend class path; default = flow-matching SDE over the rollout's recorded sigmas.",
            )
            parser.add_argument(
                "--diffusion-num-sde-steps",
                type=int,
                default=0,
                help="Number of SDE steps to train on; 0 disables. The step strategy "
                "interprets it (contiguous window for sde_window, random subset for "
                "random_step_subset_and_return_last or epoch_global_random_choice); other steps run ODE and are not returned.",
            )
            parser.add_argument(
                "--diffusion-sde-window-range",
                type=str,
                default=None,
                help="'lo,hi': the whole SDE window lies in [lo, hi). " "Defaults to [0, num_inference_steps).",
            )
            parser.add_argument(
                "--diffusion-sde-candidate-steps",
                type=str,
                default=None,
                help="Comma-separated step indices forming the SDE window candidate "
                "set for step strategies that draw from a list (e.g. '1,2,3'). "
                "Required by epoch_global_random_choice: valid indices depend on the schedule, so "
                "there is no safe default.",
            )
            parser.add_argument(
                "--diffusion-step-strategy-path",
                type=str,
                default=None,
                help="Dotted path to `fn(args, sample, num_steps, seed) -> (sde_step_indices, "
                "returned_latent_indices, stop_step_index)`, called per engine request. The built-ins in "
                "miles.rollout.step_strategy_hub read --diffusion-num-sde-steps.",
            )
            parser.add_argument(
                "--diffusion-shape-strategy-path",
                type=str,
                default=None,
                help="Dotted path to `fn(args, sample, seed) -> (height, width)`, or `(height, width, num_frames)` "
                "to set a video's length too, called once per prompt group so every request of that group renders "
                "at one shape. Unset, the run stays at --diffusion-height / --diffusion-width and "
                "--diffusion-output-num-frames. The built-ins live in miles.rollout.shape_strategy_hub; eval "
                "keeps the fixed shape.",
            )
            parser.add_argument(
                "--diffusion-resolution-buckets",
                type=str,
                default=None,
                help="Candidate resolutions for the shape strategies that pick a canvas, "
                "'HxW[,HxW...]' with height first, e.g. '512x512,672x384,384x672'. Each side must be a "
                "positive multiple of the model family's resolution_granularity (16 for qwen_image, 32 for h3); "
                "an h3 canvas must also be one its aspect-ratio presets render (see docs/models/h3/h3.md).",
            )
            parser.add_argument(
                "--diffusion-resolution-weights",
                type=str,
                default=None,
                help="Optional draw weights for --diffusion-resolution-buckets, e.g. '2,1,1'; "
                "one per bucket, normalized to probabilities. Unset draws uniformly.",
            )
            parser.add_argument(
                "--diffusion-num-frames-buckets",
                type=str,
                default=None,
                help="Candidate video frame counts, e.g. '96,120,192', for the shape strategies that pick a "
                "length (the num_frames, product and paired ones in miles.rollout.shape_strategy_hub). The "
                "model family checks each (h3: 4 to 15 s at 24 fps).",
            )
            parser.add_argument(
                "--diffusion-num-frames-weights",
                type=str,
                default=None,
                help="Optional draw weights for --diffusion-num-frames-buckets, e.g. '2,1,1'; one per bucket, "
                "normalized to probabilities. Unset draws uniformly.",
            )
            parser.add_argument(
                "--diffusion-log-prob-no-const",
                action="store_true",
                default=False,
                help="Set rollout_log_prob_no_const=true on POST /rollout/generate.",
            )
            parser.add_argument(
                "--rollout-patch-group",
                type=str,
                default=None,
                help=(
                    "Comma-separated rollout patch groups applied at sglang-d startup so its "
                    "forward is numerically aligned with the training side, e.g. 'qwen_image' "
                    "or 'ltx' (see sglang_diffusion_utils/monkey_patches)."
                ),
            )
            parser.add_argument(
                "--update-weight-target-module",
                type=str,
                default="transformer",
                help=(
                    "Comma-separated names of the sglang-d pipeline modules to train and push "
                    "updated weights to. Defaults to 'transformer', the DiT of "
                    "diffusers-based pipelines. For dual-expert models (Wan2.2) pass "
                    "'transformer,transformer_2' to train both the high- and low-noise DiT."
                ),
            )
            parser.add_argument(
                "--hf-checkpoint-component",
                type=parse_hf_checkpoint_components,
                default={},
                help=(
                    "Comma-separated <module>=<component> terms: read the trained module <module> from the "
                    "component <component> of every HF checkpoint this run loads (--hf-checkpoint, --critic-load, "
                    "--teacher-load, --ref-load). A module of --update-weight-target-module that is not listed "
                    "reads the component of its own name."
                ),
            )
            parser.add_argument(
                "--rollout-seed",
                type=int,
                default=42,
                help=(
                    "The seed for the random number generator during rollout. "
                    "This is used to shuffle the prompts and also for the random sampling of the prompts."
                ),
            )
            parser.add_argument(
                "--rollout-shuffle",
                action="store_true",
                default=False,
                help="Shuffle the prompt order once per epoch, seeded by --rollout-seed; off reads the jsonl in file order.",
            )

            # sampling
            parser.add_argument(
                "--over-sampling-batch-size",
                type=int,
                default=None,
                help=(
                    "This defines the granularity of the sampling batch in the rollout function. "
                    "When the number of available samples falls below the target, a sampling "
                    "operation of size over_sampling_batch_size will be triggered."
                    "Regardless of whether partial rollout is used or filters are applied, "
                    "the sampling granularity is always determined by this value. "
                    "If this value is None, rollout_batch_size will be used as the default over_sampling_batch_size."
                ),
            )
            parser.add_argument(
                "--dynamic-sampling-filter-path",
                type=str,
                default=None,
                help=(
                    "This is the filter function for dynamic sampling. "
                    "It should be able to judge whether the result of a prompt should be selected or not."
                    "We will do dynamic filter for sampling as in DAPO. e.g. not all correct or all wrong samples."
                    "You could use `miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std` as an example."
                ),
            )

            parser.add_argument(
                "--buffer-filter-path",
                type=str,
                default=None,
                help=(
                    "Path to the buffer filter function. "
                    "It should be able to select the samples in the buffer. "
                    "The function should take list[list[Sample]] and return list[list[Sample]]."
                ),
            )

            # Customization extension hooks (load_function dispatch).
            parser.add_argument(
                "--custom-generate-function-path",
                type=str,
                default=None,
                help=(
                    "Substitute the per-microgroup generation call inside the diffusion rollout: "
                    "`async def generate(args, microgroup: list[Sample], sampling_params) -> list[Sample]`. "
                    "Useful for multi-turn refinement / custom CFG schedules / specialised sampling "
                    "pipelines. The function may optionally accept `evaluation=...`."
                ),
            )
            parser.add_argument(
                "--custom-rollout-log-function-path",
                type=str,
                default=None,
                help=(
                    "Custom function for logging train rollout data. Signature: "
                    "`def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool`. "
                    "Truthy return skips the default logging."
                ),
            )
            parser.add_argument(
                "--custom-eval-rollout-log-function-path",
                type=str,
                default=None,
                help=(
                    "Custom function for logging eval rollout data. Signature: "
                    "`def log_eval_rollout_data(rollout_id, args, data, extra_metrics) -> bool`. "
                    "Truthy return skips the default logging."
                ),
            )
            parser.add_argument(
                "--custom-convert-samples-to-train-data-path",
                type=str,
                default=None,
                help=(
                    "Replace `RolloutManager._convert_samples_to_train_data`. Signature: "
                    "`def convert_samples_to_train_data(args, samples) -> dict`. "
                ),
            )
            parser.add_argument(
                "--custom-expand-samples-to-train-pairs-path",
                type=str,
                default=None,
                help=(
                    "Expand post-processed rollout samples into train pairs. Signature: "
                    "`def expand_samples_to_train_pairs(args, samples, rewards, view_rewards) -> dict`. "
                    "Defaults to the Flow-GRPO implementation."
                ),
            )
            parser.add_argument(
                "--rollout-sample-filter-path",
                type=str,
                default=None,
                help=(
                    "In-place hook run on the train rollout's groups before they are returned. Signature: "
                    "`def filter(args, data: list[list[Sample]]) -> None`. Nothing downstream reads a "
                    "per-sample drop flag, so it cannot exclude samples from the loss."
                ),
            )
            parser.add_argument(
                "--use-output-store",
                action="store_true",
                default=False,
                help=(
                    "Rollout requests put their latents, debug and cond tensors and their generated output in "
                    "the run's Mooncake (sglang-d --output-store-backend) and return a ref; the reward actors read "
                    "the output and the trainer reads the tensors. In the rollout process a sample's "
                    "generated_output is a StoredTensor until its reward and None after it, except the first "
                    "--wandb-log-num-images scored samples of a rollout that logs media, which become tensors. "
                    "Outputs wait in the store until scored; see --output-store-global-segment-size."
                ),
            )
            parser.add_argument(
                "--output-store-mooncake-master",
                type=str,
                default=None,
                help=(
                    "host:port of the Mooncake master every output store client connects to; the launcher "
                    "starts one on the head node. Required with --use-output-store."
                ),
            )
            parser.add_argument(
                "--output-store-local-buffer-size",
                type=str,
                default="2gb",
                help=(
                    "Mooncake local buffer of each sglang-d engine; bounds the bytes of its puts in flight, and one "
                    "request's tensors and generated output must fit in it."
                ),
            )
            parser.add_argument(
                "--output-store-global-segment-size",
                type=str,
                default="72gb",
                help=(
                    "Memory each training node lends the store, mounted by its first trainer actor; the run's "
                    "stored objects live in these segments, so their sum bounds what a rollout can store. Outputs "
                    "wait there until scored: the segments should hold one rollout's outputs plus two rollouts of "
                    "latents, or a reward slower than generation fills the store and requests fail. The default "
                    "holds an LTX-2.3 rollout of 64 float videos."
                ),
            )
            parser.add_argument(
                "--output-store-protocol",
                type=str,
                choices=("rdma", "tcp"),
                default="rdma",
                help=(
                    "Mooncake transfer protocol of every output store client. rdma needs an RDMA device on every "
                    "node; tcp works without one and is much slower, above all for puts."
                ),
            )
            parser.add_argument(
                "--output-store-device-name",
                type=str,
                default="",
                help="RDMA device Mooncake uses on every node; empty lets Mooncake choose.",
            )
            # update weight
            parser.add_argument(
                "--update-weight-buffer-size",
                type=int,
                default=512 * 1024**2,
                help=(
                    "buffer size for update weight, in bytes. "
                    "This is used for updating weights by chunk and should be useful for MoE models."
                ),
            )
            return parser

        def add_fault_tolerance_arguments(parser):
            parser.add_argument(
                "--use-fault-tolerance",
                action="store_true",
                default=False,
                help="Whether to enable the fault tolerance function during rollout.",
            )
            parser.add_argument(
                "--rollout-health-check-interval",
                type=float,
                default=30.0,
                help="Interval in seconds between rollout engine /health_generate checks during generate/eval.",
            )
            parser.add_argument(
                "--rollout-health-check-timeout",
                type=float,
                default=30.0,
                help="Timeout in seconds to wait for a rollout engine /health_generate response before killing it.",
            )
            parser.add_argument(
                "--rollout-health-check-first-wait",
                type=float,
                default=0,
                help="Initial grace period (in seconds) before starting health checks. This allows time for model compilation and initialization. Increase this value significantly when using deepgemm.",
            )
            return parser

        # data
        def add_data_arguments(parser):
            # dataset
            # TODO: maybe add an num_epoch and calculate the num_rollout from buffer
            parser.add_argument(
                "--num-rollout",
                type=int,
                default=None,
                help="Number of rollout steps. If not set, we will calculate the number of rollout steps from the dataset size.",
            )
            parser.add_argument(
                "--num-epoch",
                type=int,
                default=None,
                help=(
                    "Number of epochs for the training. "
                    "This is used to calculate the number of rollout steps from the dataset size. "
                    "If set, we will calculate the number of rollout steps as `num_rollout = num_epoch * dataset_size // rollout_batch_size`."
                    "If both `--num-epoch` and `--num-rollout` are set, `--num-epoch` will be ignored."
                ),
            )

            parser.add_argument(
                "--disable-rollout-global-dataset",
                action="store_false",
                dest="rollout_global_dataset",
                help=(
                    "Whether to use a global dataset for rollout. "
                    "If set, the rollout will use the `--prompt-data` as the prompt dataset, "
                    "and the prompts for rollout will be sampled from the dataset. "
                    "If not set, you need to manage the data by your self."
                ),
            )

            parser.add_argument(
                "--data-source-path",
                type=str,
                default="miles.rollout.data_source.RolloutDataSourceWithBuffer",
                help="The data source class for rollout data.",
            )
            parser.add_argument(
                "--prompt-data",
                type=str,
                default=None,
                help=(
                    "The path to the prompt data. "
                    "Currently we only support jsonl format, and each line should contains --input-key and --label-key, "
                    "which will be used as the prompt and the label respectively. "
                    "If you want to use a custom template, you can set --apply-chat-template to true, in that case, "
                    "the input should be the same structure as an openai message, e.g. [{'role': 'user', 'content': 'blabla'}]. "
                ),
            )
            parser.add_argument("--input-key", type=str, default="input", help="JSON dataset key")
            parser.add_argument("--metadata-key", type=str, default="metadata", help="JSON dataset key")
            # SFT (--loss-type sft_loss) reads --prompt-data/--input-key like RL; the media path
            # lives in each row's "target" dict under "visual", a video or an image (images train
            # as single frames and require --diffusion-output-num-frames 1).
            # Encode geometry comes from --diffusion-height/--diffusion-width/--diffusion-output-num-frames.
            # Encoded pairs are cached next to the jsonl under .sft_cache/, one content-addressed file per sample.
            parser.add_argument("--sft-frame-stride", type=int, default=1, help="SFT encode temporal stride")
            parser.add_argument(
                "--log-loss-sigma-bucket",
                type=int,
                default=10,
                help=(
                    "number of sigma buckets for each supervised stream's per-bucket loss curves, bucketed by that "
                    "stream's own sigma (0 disables; emitted by the SFT loss today)"
                ),
            )
            parser.add_argument(
                "--sft-offload-encoder",
                action="store_true",
                help="keep the frozen encoder in host RAM, on the GPU only during encode bursts",
            )
            parser.add_argument(
                "--sft-encoder-checkpoint",
                type=str,
                default=None,
                help="HF name or path for the frozen SFT encoders (tokenizer/text_encoder/vae subfolders).",
            )

            parser.add_argument(
                "--start-rollout-id",
                type=int,
                default=None,
                help=(
                    "The starting rollout step; if unset, resume it from --load when continuing "
                    "training, otherwise default to 0 (train from scratch)."
                ),
            )

            # batch sizes
            parser.add_argument(
                "--rollout-batch-size",
                type=int,
                required=True,
                help=(
                    "The number of prompts in each rollout step. "
                    "The total data returned should be rollout_batch_size * n_samples_per_prompt. "
                ),
            )
            parser.add_argument(
                "--n-samples-per-prompt", type=int, default=1, help="Number of responses for each prompt in generation"
            )

            # gbs of the training, note that the gbs is of sample, not of prompts,
            # so if you hope to train 1 step for each rollout, the global_bach_size should be set as
            # `rollout_batch_size * n_samples_per_prompt`.
            reset_arg(parser, "--global-batch-size", type=int, default=None)
            parser.add_argument(
                "--num-steps-per-rollout",
                type=int,
                default=None,
                help=(
                    "Number of steps per rollout, e.g. It is equivalent to setting gbs as "
                    "`rollout_batch_size * n_samples_per_prompt // num_steps_per_rollout`."
                ),
            )
            reset_arg(
                parser,
                "--micro-batch-size",
                type=int,
                default=1,
                help=(
                    "Diffusion FSDP: number of train-pair dicts per DiT forward "
                    "(contiguous within each optimizer window). LLM/Megatron paths "
                    "use this knob differently."
                ),
            )
            parser.add_argument(
                "--micro-batch-size-sample",
                type=int,
                default=None,
                help=(
                    "Samples per DiT-forward tile. When set together with --micro-batch-size-tstep, "
                    "the RolloutManager groups train pairs into sample x timestep tiles rather than "
                    "contiguous --micro-batch-size chunks. The two together are more expressive than "
                    "--micro-batch-size, which can only cut the flat pair list: they control how many "
                    "samples and how many timesteps share one forward."
                ),
            )
            parser.add_argument(
                "--micro-batch-size-tstep",
                type=int,
                default=None,
                help=("SDE timesteps per DiT-forward tile; pairs with --micro-batch-size-sample."),
            )
            parser.add_argument(
                "--train-dp-split-mode",
                type=str,
                default="contiguous",
                choices=["contiguous", "stride"],
                help=(
                    "How rollout train pairs are dealt to DP ranks. contiguous gives each rank an "
                    "adjacent block, so a micro-batch can reproduce a rollout microgroup exactly. "
                    "stride deals samples round-robin, which balances the ranks when the samples of "
                    "different prompts differ in cost."
                ),
            )
            parser.add_argument(
                "--train-balance-microbatches-by-length",
                action="store_true",
                default=False,
                help=(
                    "--loss-type dmd2: within each optimizer step, deal the step's samples to the DP ranks and "
                    "micro-batch positions in order of train sequence length, which the model family reports "
                    "(H3), so the ranks run micro-batches of similar length in lockstep. Every step trains on the "
                    "samples it trains on without this flag; only the rank and position each sample takes changes, "
                    "and with it the order gradients are summed in. With --dmd2-critic-draw-seed sample every "
                    "sample also keeps the critic's noise."
                ),
            )
            parser.add_argument(
                "--diffusion-train-iter-order",
                type=str,
                default="sample_major",
                choices=["sample_major", "timestep_major"],
                help=("Tile iteration order; only meaningful with --micro-batch-size-sample/-tstep."),
            )
            return parser

        def add_eval_arguments(parser):
            parser.add_argument(
                "--eval-function-path",
                type=str,
                default=None,
                help=(
                    "Path to the eval generation function."
                    "If not set, we will use rollout_function_path as the default. "
                ),
            )

            # change the default value of eval_interval from Megatron to None
            reset_arg(parser, "--eval-interval", type=int, default=None)

            parser.add_argument(
                "--eval-prompt-data",
                type=str,
                default=None,
                nargs="+",
                help=(
                    "Path to the evaluation prompt data, "
                    "should first input the name of the eval dataset and then the path, e.g. "
                    "aime /path/to/aime.jsonl"
                ),
            )
            parser.add_argument(
                "--eval-config",
                type=str,
                default=None,
                help=(
                    "Path to an OmegaConf YAML/JSON file describing evaluation datasets. "
                    "When provided, this overrides --eval-prompt-data."
                ),
            )
            parser.add_argument(
                "--skip-eval-before-train",
                action="store_true",
                default=False,
                help="Whether to skip evaluation before training.",
            )

            # The following keys are used to override the rollout version during eval.
            parser.add_argument("--eval-input-key", type=str, default=None, help="JSON dataset key")
            parser.add_argument(
                "--n-samples-per-eval-prompt",
                type=int,
                default=1,
                help="number of responses for each prompt in generation",
            )

            parser.add_argument(
                "--diffusion-eval-num-steps",
                type=int,
                default=None,
                help="Number of diffusion inference steps for eval rollout. Defaults to diffusion-num-steps.",
            )
            parser.add_argument(
                "--rollout-denoise-backend",
                type=str,
                choices=["engine", "trainer"],
                default="engine",
                help=(
                    "Where rollout denoising executes: 'engine' runs SGLang DiT denoising (default); "
                    "'trainer' runs 0-step SGLang encode (skipping DiT, and skipping VAE when the task "
                    "has no reference-media VAE encoding) and denoises on the FSDP trainer for bitwise "
                    "train-rollout parity."
                ),
            )
            parser.add_argument(
                "--rollout-trainer-micro-batch-size",
                type=int,
                default=1,
                help=(
                    "Maximum same-shape samples batched together per FSDP forward during "
                    "--rollout-denoise-backend trainer. Defaults to 1 (required for packed-sequence families like H3)."
                ),
            )
            return parser

        def add_algo_arguments(parser):
            reset_arg(parser, "--load", type=str, default=None)
            reset_arg(parser, "--save", type=str, default=None)
            reset_arg(parser, "--save-interval", type=int, default=None)
            parser.add_argument(
                "--save-total-limit",
                type=int,
                default=None,
                help="Keep only the newest N checkpoints of --save, deleting older ones after each save. Default: all.",
            )
            parser.add_argument(
                "--ckpt-step",
                type=int,
                default=None,
                help="Checkpoint iteration to load from --load. Defaults to latest_checkpointed_iteration.txt.",
            )
            parser.add_argument(
                "--no-load-optim",
                action="store_true",
                default=False,
                help="Do not load optimizer state when resuming from --load.",
            )
            parser.add_argument(
                "--no-load-rng",
                action="store_true",
                default=False,
                help="Do not restore RNG state when resuming from --load.",
            )
            parser.add_argument(
                "--async-exact-resume",
                action="store_true",
                default=False,
                help=(
                    "Async training only: also checkpoint the EMA from before the latest step, and resample a "
                    "resumed run's first batch with it so the resume matches an uninterrupted run. Without it, "
                    "the first batch after a resume samples the loaded EMA."
                ),
            )
            reset_arg(
                parser,
                "--no-save-optim",
                action="store_true",
                default=False,
                help=(
                    "If set, do not save the optimizer state when saving checkpoints. "
                    "This reduces checkpoint size but disables training resumption from the saved checkpoint."
                ),
            )
            reset_arg(parser, "--seed", type=int, default=1234)
            reset_arg(parser, "--clip-grad", type=float, default=1.0)
            reset_arg(parser, "--lr", type=float, default=1e-6)
            parser.add_argument(
                "--loss-type",
                type=str,
                choices=["policy_loss", "sft_loss", "custom_loss", "nft", "dmd2", "art"],
                default="policy_loss",
                help=(
                    "Train objective. Each loss type selects its prepare / loss-formula / train-input / train-output "
                    "hooks from the loss hub by (loss_type, trainer role): policy_loss is Flow-GRPO; nft and dmd2 "
                    "also pick their default --custom-expand-samples-to-train-pairs-path, dmd2 trains a critic "
                    "group before the actor, and art (DiffusionART) trains Flow-GRPO's pairs of an ode rollout. "
                    "Only custom_loss reads the --custom-*-path hook flags. "
                    "DiT forward always stays in the FSDP actor."
                ),
            )
            parser.add_argument(
                "--custom-prepare-train-batch-path",
                type=str,
                default=None,
                help=(
                    "Dotted path to prepare hook "
                    "`fn(ctx, batch, *, microbatch_id, optim_step_idx, pad_to_len=None) -> PreparedBatches`. "
                    "Builds the micro-batch's stages (the training forward's input, plus the teacher's and the actor's "
                    "extra no-grad forward's when the loss wants them); --loss-type custom_loss only, default is "
                    "Flow-GRPO SDE-pair stacking."
                ),
            )
            parser.add_argument(
                "--custom-loss-function-path",
                type=str,
                default=None,
                help=(
                    "Dotted path to a loss *formula* only: "
                    "`fn(ctx, batch, prepared, *, new_pred, old_pred, ref_pred, teacher_pred, teacher_batch, "
                    "actor_forward_pred, actor_forward_batch, metrics, ...) -> Tensor`. "
                    "--loss-type custom_loss only, default is Flow-GRPO's. "
                    "DiT forward is owned by the actor; this hook only computes the objective."
                ),
            )
            parser.add_argument(
                "--custom-train-input-postprocess-path",
                type=str,
                default=None,
                help=(
                    "Dotted path to `fn(ctx, train_pairs) -> list` that preprocesses this rank's train pairs (the "
                    "converted rollout output) before they are split into micro-batches and optimizer steps. It "
                    "returns the pairs to train on; `ctx.external_data` holds earlier trainer groups' outputs. "
                    "--loss-type custom_loss only."
                ),
            )
            parser.add_argument(
                "--custom-train-output-function-path",
                type=str,
                default=None,
                help=(
                    "Dotted path to `fn(ctx, train_pairs, train_output_inputs) -> Any`, run without grad after the "
                    "train steps of a rollout with the list the loss formula filled. Its return value reaches the paired rank of every trainer group that trains "
                    "later on the same rollout as `ctx.external_data[<role>]`. --loss-type custom_loss only."
                ),
            )
            parser.add_argument(
                "--diffusion-nft-beta",
                type=float,
                default=1.0,
                help="DiffusionNFT dual-prediction blend coefficient (UniRL beta).",
            )
            parser.add_argument(
                "--no-diffusion-nft-adaptive-weight",
                action="store_false",
                dest="diffusion_nft_adaptive_weight",
                default=True,
                help="Disable DiffusionNFT adaptive MSE weight.",
            )
            parser.add_argument(
                "--diffusion-nft-timestep-strategy-path",
                type=str,
                default="miles.ray.data_conversion_hub.nft.drop_random_steps",
                help="Dotted path to a (args, num_steps, generator) -> list[int] function returning the rollout "
                "sampling steps each NFT sample trains on, in training order; generator is seeded per sample. "
                "Built in: drop_random_steps, drop_final_steps.",
            )
            parser.add_argument(
                "--diffusion-nft-num-dropped-timesteps",
                type=int,
                default=0,
                help="Sampling steps the built-in NFT timestep strategies drop: random ones per sample for "
                "drop_random_steps, the final (lowest-noise) ones for drop_final_steps.",
            )
            parser.add_argument(
                "--diffusion-art-mask-threshold",
                type=float,
                default=1e-5,
                help="DiffusionART (arXiv:2610.12572) trust region: a pair whose velocity has moved from v_old by "
                "this much, as the per-element KL between their Flow-GRPO SDE steps at noise level 0.8, is left out "
                "of the loss while the update would push it further out. Logs the KL as train/art_step_kl and the "
                "share of pairs left out as train/art_masked_frac.",
            )
            parser.add_argument(
                "--diffusion-art-reference-mse-beta",
                type=float,
                default=0.0,
                help="Weight of the MSE to the reference model's velocity (--ref-mode lora_base or ref) added to "
                "every pair's loss under --loss-type art, also where the trust region masks the policy term. Logs "
                "the MSE as train/art_reference_mse.",
            )
            parser.add_argument(
                "--dmd2-critic-steps-per-rollout",
                type=int,
                default=5,
                help=(
                    "DMD2 critic optimizer steps per rollout, taken before the actor's single step (TTUR); "
                    "the critic scores its last step's samples and the actor trains on those only."
                ),
            )
            parser.add_argument(
                "--dmd2-teacher-guidance-scale",
                type=float,
                default=None,
                help="CFG scale of the frozen teacher when DMD2 scores the student's samples; 1 runs it unguided.",
            )
            parser.add_argument(
                "--dmd2-score-sigma-range",
                type=float,
                nargs=2,
                metavar=("MIN", "MAX"),
                default=[0.02, 0.98],
                help="Unshifted sigma range in which DMD2 scores the student's samples: the grid points between MIN "
                "and MAX, read through each stream's --fsdp-flow-shift. Defaults to the reference DMD2's range.",
            )
            parser.add_argument(
                "--dmd2-critic-loss-space",
                type=str,
                choices=["velocity", "x0"],
                default="velocity",
                help="Space of the DMD2 critic's flow-matching loss: velocity, or x0 = x_sigma - sigma * v, "
                "which weights the velocity MSE by sigma^2.",
            )
            parser.add_argument(
                "--dmd2-critic-scoring",
                type=str,
                choices=["reuse-critic-step", "original"],
                default="reuse-critic-step",
                help="How the DMD2 critic scores its last step's samples. reuse-critic-step: that step's training "
                "forward, drawn in --dmd2-score-sigma-range, is the critic's score, so only the teacher's forward "
                "is added. original: tianweiy/DMD2's order, a separate draw and critic forward on those samples "
                "before the critic trains on them, which costs a critic forward per scored sample.",
            )
            parser.add_argument(
                "--dmd2-critic-draw-seed",
                type=str,
                choices=["microbatch", "sample"],
                default="microbatch",
                help="What seeds the DMD2 critic's draws (grid point and noise). microbatch: the micro-batch number "
                "and DP rank, as SFT seeds them. sample: the sample index, so a sample draws the same on any rank and "
                "at any micro-batch position, which --train-balance-microbatches-by-length moves it between.",
            )
            parser.add_argument(
                "--dmd2-pdmd",
                action="store_true",
                help="PDMD (arXiv:2609.35768): per sample and distilled stream, the DMD2 student update loses its "
                "component along the critic's x0 minus the student's sample, an estimate of the critic's own error. "
                "Logs the share of the update norm that is kept as train/dmd2_grad_kept_norm_ratio.",
            )
            parser.add_argument(
                "--critic-load",
                type=str,
                default=None,
                help="HF pipeline checkpoint the DMD2 critic starts from. Defaults to --teacher-load.",
            )
            parser.add_argument(
                "--critic-lr",
                type=float,
                default=None,
                help="Learning rate of the DMD2 critic. Defaults to --lr.",
            )
            parser.add_argument(
                "--advantage-estimator",
                type=str,
                choices=[
                    "grpo",
                ],
                default="grpo",
            )
            parser.add_argument(
                "--disable-grpo-std-normalization",
                action="store_false",
                dest="grpo_std_normalization",
                help="from Dr.GRPO https://arxiv.org/pdf/2503.20783",
            )
            parser.add_argument(
                "--globalize-reward-mean",
                action="store_true",
                default=False,
                help=(
                    "Use batch-wide mean instead of per-prompt mean for GRPO advantage. "
                    "flow_grpo's PerPromptStatTracker uses per-prompt mean, so leave this OFF "
                    "for flow_grpo parity."
                ),
            )
            parser.add_argument(
                "--globalize-reward-std",
                action="store_true",
                default=False,
                help=(
                    "Use batch-wide std instead of per-group std for GRPO advantage. "
                    "flow_grpo's pickscore recipe sets global_std=True, so enable this for parity."
                ),
            )
            parser.add_argument(
                "--diffusion-clip-range",
                type=float,
                default=1e-4,
                help="Clip range for diffusion GRPO ratio.",
            )
            parser.add_argument(
                "--diffusion-adv-clip-max",
                type=float,
                default=5.0,
                help=(
                    "Advantage clip. Under --loss-type policy_loss this only bounds outliers. "
                    "Under nft it also sets the advantage-to-r slope, so raising it flattens the "
                    "positive/negative contrast."
                ),
            )
            parser.add_argument(
                "--diffusion-recompute-old-log-prob",
                action="store_true",
                help=(
                    "Recompute old log-probs with the trainer forward (pre-update weights) "
                    "instead of using rollout-stored values, making the PPO ratio "
                    "implementation-consistent. The first optimizer window skips the extra "
                    "pass and reuses its training forward's log-prob (ratio == 1)."
                ),
            )
            parser.add_argument(
                "--diffusion-score-centering",
                action="store_true",
                help=(
                    "Experimental. Flow-GRPO only: subtract the expected clipped-ratio score under the rollout step's "
                    "Gaussian from the PPO gradient, so train/rollout drift stops acting as a reward. "
                    "Needs --diffusion-debug-mode for the rollout's per-step means and noise stds."
                ),
            )
            parser.add_argument(
                "--diffusion-kl-beta",
                type=parse_stream_kl_betas,
                default="0.0",
                help=(
                    "Reference KL coefficient for diffusion GRPO. When any stream's beta is > 0, enables a "
                    "reference DiT forward (see --ref-mode; default lora_base). One value for every latent "
                    'stream, or one per stream, e.g. "visual=0,audio=0.0001". A scored stream adds the squared gap of '
                    "its step means over 2 std^2; an ode stream, and --loss-type nft, add the velocity MSE. NFT "
                    "regularizes the primary stream alone: one value is that stream's beta, and a beta named "
                    "for another stream is rejected."
                ),
            )
            parser.add_argument(
                "--diffusion-log-prob-weight",
                type=parse_stream_log_prob_weights,
                default=None,
                help=(
                    "Weight of each scored stream's per-element mean log-prob in the Flow-GRPO ratio, applied as "
                    'typed: one value for every scored stream, or one per scored stream, e.g. "visual=0.5,audio=0.5". '
                    "Unset: each stream's share of the pair's latent elements (with sde, the per-element mean of the "
                    "joint log-density). Other weights change what the PPO clip bounds."
                ),
            )
            parser.add_argument(
                "--ref-mode",
                type=str,
                choices=["none", "lora_base", "ref"],
                default=None,
                help=(
                    "Reference model of the KL term: lora_base runs the actor with its adapters disabled, "
                    "ref runs the frozen model from --ref-load. Auto: lora_base when any stream's --diffusion-kl-beta > 0."
                ),
            )
            parser.add_argument(
                "--ref-load", type=str, default=None, help="HF pipeline checkpoint for the frozen reference model."
            )
            parser.add_argument(
                "--teacher-load", type=str, default=None, help="HF pipeline checkpoint for the frozen teacher model."
            )
            parser.add_argument(
                "--ref-lora-adapter-path",
                dest="ref_lora_adapter_paths",
                nargs="+",
                default=None,
                help="PEFT adapter directories for --ref-load, one per --update-weight-target-module entry, in order.",
            )
            parser.add_argument(
                "--teacher-lora-adapter-path",
                dest="teacher_lora_adapter_paths",
                nargs="+",
                default=None,
                help=(
                    "PEFT adapter directories for --teacher-load, "
                    "one per --update-weight-target-module entry, in order."
                ),
            )
            parser.add_argument(
                "--ref-cpu-offload",
                action="store_true",
                help="Keep reference parameter shards in pinned CPU memory between FSDP forwards.",
            )
            parser.add_argument(
                "--teacher-cpu-offload",
                action="store_true",
                help="Keep teacher parameter shards in pinned CPU memory between FSDP forwards.",
            )
            parser.add_argument(
                "--teacher-from-lora-base",
                action="store_true",
                help=(
                    "Run the teacher's forwards on the model that trains LoRA over --teacher-load, with its adapters "
                    "disabled, instead of loading that checkpoint a second time."
                ),
            )
            return parser

        def add_router_arguments(parser):
            parser.add_argument(
                "--use-miles-router",
                action="store_true",
                default=False,
                help="Whether to use MilesRouter for text-based routing instead of SGLang token-based routing",
            )
            parser.add_argument(
                "--miles-router-timeout",
                type=float,
                default=None,
                help="Timeout for MilesRouter HTTP requests in seconds.",
            )
            parser.add_argument(
                "--miles-router-max-connections",
                type=int,
                default=None,
                help="Max connections for MilesRouter HTTP client.",
            )
            parser.add_argument(
                "--miles-router-health-check-failure-threshold",
                type=int,
                default=3,
                help="Number of consecutive failures before marking a worker as unhealthy.",
            )
            return parser

        # wandb
        def add_wandb_arguments(parser):
            # wandb parameters
            parser.add_argument("--use-wandb", action="store_true", default=False)
            parser.add_argument(
                "--wandb-mode",
                type=str,
                default=None,
                choices=["online", "offline", "disabled"],
                help="W&B mode: online (default), offline (local only), or disabled. Overrides WANDB_MODE env var.",
            )
            parser.add_argument(
                "--wandb-dir",
                type=str,
                default=None,
                help="Directory to store wandb logs. Default is ./wandb in current directory.",
            )
            parser.add_argument("--wandb-key", type=str, default=None)
            parser.add_argument("--wandb-host", type=str, default=None)
            parser.add_argument("--wandb-team", type=str, default=None)
            parser.add_argument("--wandb-group", type=str, default=None)
            reset_arg(parser, "--wandb-project", type=str, default=None)
            parser.add_argument(
                "--disable-wandb-random-suffix",
                action="store_false",
                dest="wandb_random_suffix",
                default=True,
                help=(
                    "Whether to add a random suffix to the wandb run name. "
                    "By default, we will add a random 6 length string with characters to the run name."
                ),
            )
            parser.add_argument(
                "--wandb-run-id",
                type=str,
                default=None,
                help="Log to the W&B run with this id, resuming it if it exists, so a job restarted from a checkpoint "
                "keeps one run. Default: a new run.",
            )
            parser.add_argument(
                "--wandb-log-num-images",
                type=int,
                default=0,
                help="Images or videos sent to W&B per rollout (0 disables).",
            )
            parser.add_argument(
                "--wandb-log-image-interval",
                type=int,
                default=1,
                help="Send media every N rollouts. Only used when --wandb-log-num-images > 0.",
            )
            return parser

        def add_lora_arguments(parser):
            parser.add_argument(
                "--use-lora", action="store_true", default=False, help="Use LoRA adapters instead of full finetune."
            )
            parser.add_argument(
                "--lora-adapter-path",
                dest="lora_adapter_paths",
                nargs="+",
                default=None,
                help=(
                    "PEFT adapter directories the actor continues training from, "
                    "one per --update-weight-target-module entry, in order."
                ),
            )
            parser.add_argument("--lora-rank", type=int, default=64)
            parser.add_argument("--lora-alpha", type=int, default=64)
            parser.add_argument(
                "--lora-target-modules",
                type=str,
                nargs="+",
                default=None,
                help="Override LoRA target modules. Default: per-model from TrainPipelineConfig.",
            )
            parser.add_argument(
                "--lora-init-weights",
                type=str,
                default="gaussian",
                help=(
                    "PEFT LoraConfig.init_lora_weights. flow_grpo's Qwen-Image uses 'gaussian' "
                    "(N(0, 1/r) for lora_A, 0 for lora_B). 'kaiming-uniform' maps to PEFT's "
                    "default Kaiming-uniform init. Other PEFT schemes ('olora', 'pissa', "
                    "'pissa_niter_N', 'loftq', ...) pass through unchanged."
                ),
            )
            parser.add_argument(
                "--lora-forward",
                choices=["unmerged", "merged"],
                default="unmerged",
                help=(
                    "Native LoRA's forward: unmerged adds each adapter's low-rank update to its module's output; merged "
                    "runs on the weight with the adapter merged in, as the weight sync sends it to the rollout, at the "
                    "cost of a merge per weight per forward and the merged weight kept for the backward (needs "
                    "--gradient-checkpointing)."
                ),
            )
            parser.add_argument(
                "--lora-ipc-weight-sync",
                action="store_true",
                default=False,
                help=(
                    "With --colocate, sync only lora_A/lora_B to rollout via CUDA IPC with "
                    "weight_update_mode=lora_merge (requires matching sglang-d LoRAPipeline support); without it, "
                    "the trainer merges LoRA into the base weights and pushes full weights. Requires --colocate: "
                    "without --colocate, LoRA always syncs lora_A/lora_B over NCCL for the rollout to merge."
                ),
            )
            return parser

        def add_ema_arguments(parser):
            parser.add_argument(
                "--use-ema",
                action="store_true",
                default=False,
                help=(
                    "Maintain an exponential moving average of the trainable weights as pi_old "
                    "(LoRA or full finetune). Consumed by --loss-type nft; combine with "
                    "--rollout-weights ema to sample under pi_old."
                ),
            )
            parser.add_argument(
                "--rollout-weights",
                type=str,
                choices=["actor", "ema"],
                default="actor",
                help=(
                    "Which weights to push to the rollout engines after each rollout's training: "
                    "the current actor weights, or the EMA copy (pi_old, requires --use-ema)."
                ),
            )
            parser.add_argument(
                "--ema-decay-init",
                type=float,
                default=0.001,
                help="EMA decay during the flat period, before the ramp starts.",
            )
            parser.add_argument(
                "--ema-decay-ramp",
                type=float,
                default=0.001,
                help=(
                    "Per-step increase of the EMA decay once the flat period ends. The ramp "
                    "restarts from zero rather than continuing from --ema-decay-init."
                ),
            )
            parser.add_argument(
                "--ema-decay-max",
                type=float,
                default=0.5,
                help="Ceiling the ramping EMA decay stops at.",
            )
            parser.add_argument(
                "--ema-decay-flat-steps",
                type=int,
                default=0,
                help="Steps the decay holds at --ema-decay-init before the ramp begins.",
            )
            return parser

        def add_dashboard_arguments(parser):
            parser.add_argument(
                "--use-miles-dashboard",
                action="store_true",
                default=False,
                help="Collect phase and trajectory telemetry asynchronously.",
            )
            parser.add_argument(
                "--miles-dashboard-workspace",
                type=str,
                default="./miles_dashboard",
                help="Base directory for miles dashboard telemetry; each launch writes to its own run_<ts> subdir.",
            )
            return parser

        # debug
        def add_debug_arguments(parser):
            parser.add_argument(
                "--save-debug-rollout-data",
                type=str,
                default=None,
                help=(
                    "Save the rollout data to this path for debugging. "
                    "The file will be saved to `save_debug_rollout_data.format(rollout_id)`."
                ),
            )
            parser.add_argument(
                "--save-eval-media-dir",
                type=str,
                default=None,
                help="Keep every eval sample's video (with its audio, if the engine returns it) or image under "
                "<dir>/eval_<rollout_id>/, next to an index.jsonl of prompts, seeds and rewards.",
            )
            parser.add_argument(
                "--load-debug-rollout-data",
                type=str,
                default=None,
                help=(
                    "Load the rollout data from this path for debugging. "
                    "The file will be loaded from `load_debug_rollout_data.format(rollout_id)`. "
                    "When this is enabled, miles will not instantiate sglang servers."
                ),
            )
            parser.add_argument(
                "--load-debug-rollout-data-subsample",
                type=float,
                default=None,
                help="Subsample a portion of the debug rollout data for faster debugging.",
            )
            parser.add_argument(
                "--debug-rollout-only",
                action="store_true",
                default=False,
                help=(
                    "Whether to only run the rollout generation without training. "
                    "This is useful for debugging the rollout generation function."
                ),
            )
            parser.add_argument(
                "--train-only",
                "--debug-train-only",
                dest="train_only",
                action="store_true",
                default=False,
                help=(
                    "Run without rollout engines: skips engine/router startup, weight sync, "
                    "and eval. Used by SFT and for debugging the training side. "
                    "--debug-train-only is a legacy alias."
                ),
            )
            parser.add_argument(
                "--debug-skip-optimizer-step",
                action="store_true",
                default=False,
                help=(
                    "Skip loss.backward() and optimizer.step() so trainer weights "
                    "never drift. Useful for measuring pure forward-path divergence "
                    "from the rollout engine."
                ),
            )

            parser.add_argument(
                "--save-debug-train-data",
                type=str,
                default=None,
                help=(
                    "Save the train data to this path for debugging. "
                    "The file will be saved to `save_debug_train_data.format(rollout_id)`."
                ),
            )
            parser.add_argument(
                "--dump-details",
                type=str,
                default=None,
                help=("Dump all details of training for post-hoc analysis and visualization."),
            )
            parser.add_argument(
                "--diffusion-debug-mode",
                action="store_true",
                default=False,
                help="Set rollout_debug_mode=true on POST /rollout/generate.",
            )
            return parser

        def add_network_arguments(parser):
            parser.add_argument("--use-distributed-post", action="store_true", default=False)
            return parser

        def add_reward_model_arguments(parser):
            parser.add_argument(
                "--rm-type",
                type=str,
                default=None,
                help=(
                    "Reward model specification: a single built-in reward (pickscore / hps / hpsv3 / geneval / ocr / "
                    "clap / dover / audiobox / videoalign / desync / imagebind / custom_api / openai_api / none), a real-weighted linear combination "
                    "(e.g. '0.6*pickscore+0.4*clap', '1.0*pickscore+0.0*hps' for monitor-only components, "
                    "'1.0*pickscore-0.2*ocr' for penalty terms), or per-view assignments under --stream-mode "
                    "separate (e.g. 'visual=pickscore,audio=0.7*clap+0.3*audiobox'). 'none' returns constant 0 and "
                    "skips decoding training rollouts when no active scorer reads media. Overridable per sample via "
                    "metadata.rm_type; ignored when --custom-rm-path is set."
                ),
            )
            parser.add_argument(
                "--rm-item-normalization",
                choices=["none", "group_zscore"],
                default="none",
                help="How each --rm-type item is scaled before a view's weighted sum: none adds raw scores; "
                "group_zscore z-scores every item within its prompt group first (minus the group mean, over the "
                "group std + 1e-4, as GRPO normalizes), so items on different scales count as their weights say.",
            )
            for rm_type in ("custom_api", "openai_api"):
                parser.add_argument(
                    f"--{rm_type.replace('_', '-')}-rm-config",
                    type=str,
                    default=None,
                    help=f"YAML file or inline base64:<payload> configuration for {rm_type}: "
                    "actor_class, actor_kwargs, and max_concurrency. Defaults to the OpenAI-compatible image actor; "
                    "flat OpenAI configuration is also accepted. Inline configs must embed prompt text; "
                    "file configs may use prompt_path relative to the config file.",
                )
            parser.add_argument(
                "--reward-key",
                type=str,
                default=None,
                help=(
                    "Some reward model may return a dict instead of a value, "
                    "this is the key to extract the reward value from the dict. "
                ),
            )
            parser.add_argument(
                "--eval-reward-key",
                type=str,
                default=None,
                help="The eval variant for --reward-key",
            )
            parser.add_argument(
                "--group-rm", action="store_true", default=False, help="Whether to do rm on a whole group."
            )
            parser.add_argument(
                "--ocr-num-workers",
                type=int,
                default=4,
                help="Number of Ray OCR actors used when --rm-type ocr.",
            )
            parser.add_argument(
                "--pickscore-num-workers",
                type=int,
                default=1,
                help="Number of Ray PickScore actors used when --rm-type pickscore.",
            )
            parser.add_argument(
                "--rollout-parser-num-workers",
                type=int,
                default=1,
                help="Number of Ray actors that deserialize rollout responses; raise to keep "
                "engines fed when trajectory tensors are large.",
            )
            parser.add_argument(
                "--rollout-fetch-in-parser",
                action="store_true",
                default=False,
                help=(
                    "Parser actors pick a least-loaded engine via the miles router, fetch the "
                    "rollout response straight from it and parse it in place, so bodies skip "
                    "both the router's data plane and the manager's event loop. Requires "
                    "--use-miles-router and at least as many parser workers as concurrency "
                    "slots, since a fetch occupies its actor for the whole generation."
                ),
            )
            parser.add_argument(
                "--rollout-return-full-trajectory",
                action="store_true",
                default=False,
                help=(
                    "Ask the engine for the whole denoising trajectory instead of the steps "
                    "the step strategy requests. The train tensors are identical either "
                    "way; this keeps the unfiltered path available for debugging and A/B runs."
                ),
            )
            parser.add_argument(
                "--pickscore-num-gpus-per-worker",
                type=float,
                default=1.0,
                help="GPU resources per PickScore actor when reward is not colocated. "
                "Use a fractional value below 1.0 for lightweight single-GPU reward models.",
            )
            parser.add_argument(
                "--pickscore-reward-colocate",
                action="store_true",
                default=False,
                help="Seat PickScore actors on the rollout GPUs, one per placement-group bundle. Requires --colocate.",
            )
            parser.add_argument(
                "--pickscore-batch-size",
                type=int,
                default=8,
                help="Batch size per PickScore actor call.",
            )
            parser.add_argument(
                "--pickscore-processor-path",
                type=str,
                default=None,
                help="Hugging Face processor path for PickScore. Required when --rm-type pickscore.",
            )
            parser.add_argument(
                "--pickscore-num-frames",
                type=int,
                default=None,
                help="Evenly spaced frames to score per video (None = every frame).",
            )
            parser.add_argument(
                "--pickscore-model-path",
                type=str,
                default=None,
                help="Hugging Face model path for PickScore. Required when --rm-type pickscore.",
            )
            parser.add_argument(
                "--hps-num-workers",
                type=int,
                default=1,
                help="Number of Ray HPS actors used when --rm-type hps.",
            )
            parser.add_argument(
                "--hps-num-gpus-per-worker",
                type=float,
                default=1.0,
                help="GPU resources per HPS actor when reward is not colocated.",
            )
            parser.add_argument(
                "--hps-reward-colocate",
                action="store_true",
                default=False,
                help="Seat HPS actors on the rollout GPUs, one per placement-group bundle. Requires --colocate.",
            )
            parser.add_argument(
                "--hps-batch-size",
                type=int,
                default=8,
                help="Batch size per HPS actor call.",
            )
            parser.add_argument(
                "--hps-version",
                type=str,
                default="v2.1",
                choices=["v2.0", "v2.1"],
                help="HPS checkpoint version used when --rm-type hps.",
            )
            parser.add_argument(
                "--hps-checkpoint-path",
                type=str,
                default=None,
                help="Optional local HPS checkpoint path; otherwise download it from Hugging Face.",
            )
            parser.add_argument(
                "--hpsv3-num-workers",
                type=int,
                default=1,
                help="Number of Ray HPSv3 actors used when --rm-type hpsv3.",
            )
            parser.add_argument(
                "--hpsv3-num-gpus-per-worker",
                type=float,
                default=1.0,
                help="GPU resources per HPSv3 actor when reward is not colocated.",
            )
            parser.add_argument(
                "--hpsv3-reward-colocate",
                action="store_true",
                default=False,
                help="Seat HPSv3 actors on the rollout GPUs, one per placement-group bundle. Requires --colocate.",
            )
            parser.add_argument(
                "--hpsv3-batch-size",
                type=int,
                default=8,
                help="Batch size per HPSv3 actor call.",
            )
            parser.add_argument(
                "--hpsv3-checkpoint-path",
                type=str,
                default=None,
                help="Optional local HPSv3.safetensors; otherwise download it from MizzenAI/HPSv3.",
            )
            parser.add_argument(
                "--hpsv3-num-frames",
                type=int,
                default=None,
                help="Evenly spaced frames to score per video (None = every frame).",
            )
            parser.add_argument(
                "--hpsv3-score-type",
                choices=["mean", "art-paper-style"],
                default="mean",
                help="How per-frame HPSv3 scores are aggregated per clip: mean (all scored frames) or "
                "art-paper-style (clamp at 15.0, then average the top 30%% of frames).",
            )
            parser.add_argument(
                "--geneval-num-workers",
                type=int,
                default=1,
                help="Number of Ray GenEval actors used when --rm-type geneval.",
            )
            parser.add_argument(
                "--geneval-num-gpus-per-worker",
                type=float,
                default=1.0,
                help="GPU resources per GenEval actor when reward is not colocated.",
            )
            parser.add_argument(
                "--geneval-reward-colocate",
                action="store_true",
                default=False,
                help="Seat GenEval actors on the rollout GPUs, one per placement-group bundle. Requires --colocate.",
            )
            parser.add_argument(
                "--geneval-batch-size",
                type=int,
                default=8,
                help="Batch size per GenEval actor call.",
            )
            parser.add_argument(
                "--geneval-checkpoint-path",
                type=str,
                default=None,
                help="Optional local copy of GenEval's mmdet Mask2Former checkpoint (.pth); otherwise download it "
                "from download.openmmlab.com.",
            )
            parser.add_argument(
                "--clap-num-workers",
                type=int,
                default=1,
                help="Number of Ray CLAP actors used when --rm-type clap.",
            )
            parser.add_argument(
                "--clap-num-gpus-per-worker",
                type=float,
                default=1.0,
                help="GPU resources per CLAP actor when reward is not colocated. "
                "Use a fractional value below 1.0 to share a GPU with other reward models.",
            )
            parser.add_argument(
                "--clap-reward-colocate",
                action="store_true",
                default=False,
                help="Seat CLAP actors on the rollout GPUs, one per placement-group bundle. Requires --colocate.",
            )
            parser.add_argument(
                "--clap-batch-size",
                type=int,
                default=8,
                help="Batch size per CLAP actor call.",
            )
            parser.add_argument(
                "--clap-model-path",
                type=str,
                default="laion/larger_clap_general",
                help="CLAP checkpoint (transformers ClapModel) for --rm-type clap: a Hugging Face repo or a local path.",
            )
            parser.add_argument(
                "--clap-prompt-metadata-key",
                type=str,
                default=None,
                help="Optional key in each sample's metadata dict holding the audio prompt for CLAP; "
                "when unset, CLAP scores against sample.prompt.",
            )
            parser.add_argument(
                "--dover-num-workers",
                type=int,
                default=1,
                help="Number of Ray DOVER actors used when --rm-type dover.",
            )
            parser.add_argument(
                "--dover-num-gpus-per-worker",
                type=float,
                default=1.0,
                help="GPU resources per DOVER actor when reward is not colocated.",
            )
            parser.add_argument(
                "--dover-reward-colocate",
                action="store_true",
                default=False,
                help="Seat DOVER actors on the rollout GPUs, one per placement-group bundle. Requires --colocate.",
            )
            parser.add_argument(
                "--dover-batch-size",
                type=int,
                default=1,
                help="Videos per DOVER actor call; each video produces three technical clips and one aesthetic clip.",
            )
            parser.add_argument(
                "--dover-checkpoint-path",
                type=str,
                default=None,
                help="Optional local DOVER or DOVER++ checkpoint path; otherwise download teowu/DOVER's DOVER.pth.",
            )
            parser.add_argument(
                "--dover-score-type",
                choices=["overall", "aesthetic", "technical"],
                default="overall",
                help="DOVER quality score to optimize, using the official [0, 1] calibration.",
            )

            parser.add_argument(
                "--audiobox-num-workers",
                type=int,
                default=1,
                help="Number of Ray AudioBox actors used when --rm-type audiobox.",
            )
            parser.add_argument(
                "--audiobox-num-gpus-per-worker",
                type=float,
                default=1.0,
                help="GPU resources per AudioBox actor when the reward is not colocated. "
                "Use a fractional value below 1.0 to share a GPU with other reward models.",
            )
            parser.add_argument(
                "--audiobox-reward-colocate",
                action="store_true",
                default=False,
                help="Seat AudioBox actors on the rollout GPUs, one per placement-group bundle. Requires --colocate.",
            )
            parser.add_argument(
                "--audiobox-batch-size",
                type=int,
                default=8,
                help="Samples scored per AudioBox actor call (their 10 s windows are stacked into one forward).",
            )
            parser.add_argument(
                "--audiobox-checkpoint-path",
                type=str,
                default=None,
                help="facebook/audiobox-aesthetics repo id or a local dir holding its model.safetensors + config.json.",
            )
            parser.add_argument(
                "--audiobox-score-type",
                choices=["pq", "pc", "ce", "cu", "art-paper-style"],
                default="pq",
                help="AudioBox Aesthetics score to optimize: a single axis (pq/pc/ce/cu) or "
                "art-paper-style ((CE + CU + PQ - PC) / 40).",
            )
            parser.add_argument(
                "--videoalign-num-workers",
                type=int,
                default=1,
                help="Number of Ray VideoAlign actors used when --rm-type videoalign.",
            )
            parser.add_argument(
                "--videoalign-num-gpus-per-worker",
                type=float,
                default=1.0,
                help="GPU resources per VideoAlign actor when reward is not colocated.",
            )
            parser.add_argument(
                "--videoalign-reward-colocate",
                action="store_true",
                default=False,
                help="Seat VideoAlign actors on the rollout GPUs, one per placement-group bundle. Requires --colocate.",
            )
            parser.add_argument(
                "--videoalign-batch-size",
                type=int,
                default=4,
                help="Videos per VideoAlign actor call, embedded in one forward.",
            )
            parser.add_argument(
                "--videoalign-model-path",
                type=str,
                default="Qwen/Qwen2-VL-2B-Instruct",
                help=(
                    "Qwen2-VL-2B-Instruct config and processor for --rm-type videoalign: a Hugging Face repo or a "
                    "local path. The default repo loads at the revision the reward was checked against."
                ),
            )
            parser.add_argument(
                "--videoalign-checkpoint-path",
                type=str,
                default=None,
                help="Optional local VideoReward model.pth; otherwise download it from KwaiVGI/VideoReward.",
            )
            parser.add_argument(
                "--videoalign-score-type",
                choices=["overall", "vq", "mq", "ta", "art-paper-style"],
                default="overall",
                help="VideoAlign score to optimize: visual quality, motion quality, text alignment, their sum "
                "(overall), or art-paper-style (0.5 * VQ + 0.5 * TA).",
            )

            parser.add_argument(
                "--desync-num-workers",
                type=int,
                default=1,
                help="Number of Ray DeSync actors used when --rm-type desync.",
            )
            parser.add_argument(
                "--desync-num-gpus-per-worker",
                type=float,
                default=1.0,
                help="GPU resources per DeSync actor when the reward is not colocated. "
                "Use a fractional value below 1.0 to share a GPU with other reward models.",
            )
            parser.add_argument(
                "--desync-reward-colocate",
                action="store_true",
                default=False,
                help="Seat DeSync actors on the rollout GPUs, one per placement-group bundle. Requires --colocate.",
            )
            parser.add_argument(
                "--desync-batch-size",
                type=int,
                default=8,
                help="Samples scored per DeSync actor call.",
            )
            parser.add_argument(
                "--desync-checkpoint-path",
                type=str,
                default=None,
                help="Optional local synchformer_state_dict.pth; otherwise download it from hkchengrex/MMAudio.",
            )

            parser.add_argument(
                "--imagebind-num-workers",
                type=int,
                default=1,
                help="Number of Ray ImageBind actors used when --rm-type imagebind.",
            )
            parser.add_argument(
                "--imagebind-num-gpus-per-worker",
                type=float,
                default=1.0,
                help="GPU resources per ImageBind actor when the reward is not colocated. "
                "Use a fractional value below 1.0 to share a GPU with other reward models.",
            )
            parser.add_argument(
                "--imagebind-reward-colocate",
                action="store_true",
                default=False,
                help="Seat ImageBind actors on the rollout GPUs, one per placement-group bundle. Requires --colocate.",
            )
            parser.add_argument(
                "--imagebind-batch-size",
                type=int,
                default=8,
                help="Samples scored per ImageBind actor call, embedded in one forward.",
            )
            parser.add_argument(
                "--imagebind-checkpoint-path",
                type=str,
                default=None,
                help="Optional local imagebind_huge.pth; otherwise download the official checkpoint.",
            )

            parser.add_argument(
                "--rm-url",
                type=str,
                default=None,
                help=(
                    "URL of a remote reward service, e.g. http://localhost:8000. Mirrors the "
                    "miles-core flag; no built-in --rm-type consumes it here yet, so read it "
                    "from a --custom-rm-path function."
                ),
            )

            # Customization extension hooks for reward computation.
            parser.add_argument(
                "--custom-rm-path",
                type=str,
                default=None,
                help=(
                    "Replace the built-in reward dispatch with a user-supplied batched function. "
                    "Signature: `async def custom_rm(args, samples: list[Sample], **kwargs) -> list[float | dict[str, float]]`. "
                    "Wired in batched_async_rm only — per-sample async_rm dispatch was deliberately "
                    "removed to avoid the (args, sample) vs (args, list) signature ambiguity. "
                    "If you want per-sample routing, do it inside your batched function. "
                    "Shipped: miles.rollout.rm_hub.weighted_mixture_rm.weighted_mixture_rm, a weighted sum of "
                    'built-in rewards configured by --custom-rm-args "hps=0.7,pickscore=0.3" --reward-key weighted.'
                ),
            )
            parser.add_argument(
                "--custom-rm-args",
                type=str,
                default=None,
                help=(
                    "Opaque config string handed to the --custom-rm-path function as `args.custom_rm_args`; "
                    'e.g. "hps=0.7,pickscore=0.3" for miles.rollout.rm_hub.weighted_mixture_rm.'
                ),
            )
            parser.add_argument(
                "--custom-reward-post-process-path",
                type=str,
                default=None,
                help=(
                    "Replace `RolloutManager._post_process_rewards` (advantage normalisation). "
                    "Signature: `def post_process(args, samples) -> tuple[dict[str, list[float]], dict[str, list[float]]]` "
                    "returning `(view_rewards_by_stream_view, rewards_by_stream_view)`."
                ),
            )
            return parser

        def add_ci_arguments(parser):
            parser.add_argument(
                "--ci-test",
                action="store_true",
            )
            parser.add_argument(
                "--ci-metric-checker-key",
                type=str,
                default=None,
            )
            parser.add_argument(
                "--ci-metric-checker-threshold",
                type=float,
                default=None,
            )
            return parser

        # Add custom arguments in front to prevent overwritten some miles arguments.
        if add_custom_arguments is not None:
            parser = add_custom_arguments(parser)

        parser = add_cluster_arguments(parser)
        parser = add_train_arguments(parser)
        parser = add_rollout_arguments(parser)
        parser = add_fault_tolerance_arguments(parser)
        parser = add_data_arguments(parser)
        parser = add_eval_arguments(parser)
        parser = add_algo_arguments(parser)
        parser = add_lora_arguments(parser)
        parser = add_ema_arguments(parser)
        parser = add_wandb_arguments(parser)
        parser = add_dashboard_arguments(parser)
        parser = add_router_arguments(parser)
        parser = add_debug_arguments(parser)
        parser = add_sglang_diffusion_arguments(parser)
        parser = add_network_arguments(parser)
        parser = add_reward_model_arguments(parser)
        parser = add_ci_arguments(parser)
        reset_arg(
            parser,
            "--custom-config-path",
            type=str,
            default=None,
            help="Path to the YAML config for custom function arguments.",
        )

        return parser

    return add_miles_arguments


def parse_args(add_custom_arguments=None):
    # Users may call `parse_args` very early, thus we ensure logger is configured here
    configure_logger()

    # TODO: Diffusion FSDP
    add_miles_arguments = get_miles_extra_args_provider(add_custom_arguments)

    if os.environ.get("MILES_BACKEND") is not None:
        raise Exception("`MILES_BACKEND` is deprecated, please use --train-backend directly.")

    from miles.backends.fsdp_utils.arguments import load_fsdp_args

    args = load_fsdp_args(extra_args_provider=add_miles_arguments)
    args.run_uuid = uuid.uuid4().hex
    args.rank = 0  # Primary process rank for wandb initialization
    args.world_size = args.actor_num_nodes * args.actor_num_gpus_per_node

    set_default_diffusion_args(args)
    miles_validate_args(args)
    sglang_validate_args(args)

    return args


def _resolve_eval_datasets(args) -> list[EvalDatasetConfig]:
    """
    Build evaluation dataset configurations from either --eval-config or --eval-prompt-data.
    """
    datasets_config = []
    defaults: dict[str, Any] = {}

    if args.eval_config:
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(args.eval_config)
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(cfg_dict, dict):
            raise ValueError("--eval-config must contain a mapping at the root.")

        eval_cfg = cfg_dict.get("eval", cfg_dict)
        if not isinstance(eval_cfg, dict):
            raise ValueError("--eval-config must define an `eval` mapping or be a mapping itself.")

        defaults = dict(eval_cfg.get("defaults") or {})
        datasets_config = ensure_dataset_list(eval_cfg.get("datasets"))
        if not datasets_config:
            raise ValueError("--eval-config does not define any datasets under `eval.datasets`.")
    elif args.eval_prompt_data:
        values = list(args.eval_prompt_data)
        if len(values) % 2 != 0:
            raise ValueError("eval prompt data must be provided as name/path pairs.")
        datasets_config = [{"name": values[i], "path": values[i + 1]} for i in range(0, len(values), 2)]
    else:
        datasets_config = []

    eval_datasets = build_eval_dataset_configs(args, datasets_config, defaults)
    if eval_datasets:
        args.eval_prompt_data = [item for dataset in eval_datasets for item in (dataset.name, dataset.path)]
    else:
        args.eval_prompt_data = None

    return eval_datasets


def set_default_diffusion_args(args) -> None:
    # Prefer TP for multi-GPU engines: SP/CFG-parallel change sampling numerics, so they stay
    # opt-in. (The old default targeted a renamed dest and had silently stopped applying.)
    if args.sglang_tp_size is None and args.sglang_sp_degree is None and not args.sglang_enable_cfg_parallel:
        args.sglang_tp_size = args.rollout_num_gpus_per_engine

    if args.loss_type == "nft":
        if args.custom_expand_samples_to_train_pairs_path is None:
            args.custom_expand_samples_to_train_pairs_path = (
                "miles.ray.data_conversion_hub.nft.expand_samples_to_train_pairs"
            )

    if args.loss_type == "dmd2":
        if args.custom_expand_samples_to_train_pairs_path is None:
            args.custom_expand_samples_to_train_pairs_path = (
                "miles.ray.data_conversion_hub.dmd2.expand_samples_to_train_pairs"
            )
        if args.critic_load is None:
            args.critic_load = args.teacher_load
        if args.critic_lr is None:
            args.critic_lr = args.lr

    if args.ref_mode is None:
        args.ref_mode = "lora_base" if any(beta > 0 for beta in args.diffusion_kl_beta.values()) else "none"


def validate_output_store_args(args) -> None:
    if not args.use_output_store:
        if args.output_store_mooncake_master is not None:
            raise ValueError("--output-store-mooncake-master requires --use-output-store")
        return
    if args.output_store_mooncake_master is None:
        raise ValueError("--use-output-store requires --output-store-mooncake-master")
    if not plugin_keeps_read_buffers():
        raise ValueError(
            "--use-output-store needs a radix_transfer_plugins with OutputStore.read_slot (sglang-miles from "
            "sgl-project/sglang#50869 on), which the readers keep their registered buffer in; rebuild the image"
        )
    for flag, value in (
        ("--output-store-global-segment-size", args.output_store_global_segment_size),
        ("--output-store-local-buffer-size", args.output_store_local_buffer_size),
    ):
        try:
            parse_size(value)
        except ValueError:
            raise ValueError(f"{flag} {value!r} is not a size such as 16gb") from None
    for flag, value in (
        ("--save-debug-rollout-data", args.save_debug_rollout_data),
        ("--load-debug-rollout-data", args.load_debug_rollout_data),
    ):
        if value is not None:
            raise ValueError(f"--use-output-store does not support {flag}: output store refs do not outlive their run")


def validate_reference_model_args(args) -> None:
    if args.ref_mode == "ref" and args.ref_load is None:
        raise ValueError("--ref-mode ref requires --ref-load")
    if args.ref_load is not None and args.ref_mode != "ref":
        raise ValueError("--ref-load requires --ref-mode ref")
    if args.ref_lora_adapter_paths is not None and args.ref_load is None:
        raise ValueError("--ref-lora-adapter-path requires --ref-load")
    if args.teacher_lora_adapter_paths is not None and args.teacher_load is None:
        raise ValueError("--teacher-lora-adapter-path requires --teacher-load")
    for flag, adapter_paths in (
        ("--ref-lora-adapter-path", args.ref_lora_adapter_paths),
        ("--teacher-lora-adapter-path", args.teacher_lora_adapter_paths),
    ):
        if adapter_paths is not None and len(adapter_paths) != len(args.update_weight_target_modules):
            raise ValueError(
                f"{flag} needs one adapter per --update-weight-target-module entry "
                f"{args.update_weight_target_modules}, got {len(adapter_paths)}"
            )
    if args.ref_cpu_offload and args.ref_load is None:
        raise ValueError("--ref-cpu-offload requires --ref-load")
    if args.teacher_cpu_offload and args.teacher_load is None:
        raise ValueError("--teacher-cpu-offload requires --teacher-load")
    if args.ref_mode == "lora_base" and not args.use_lora:
        raise ValueError("--ref-mode lora_base requires --use-lora")


def validate_teacher_from_lora_base_args(args) -> None:
    """--teacher-from-lora-base: the frozen base of every trainer group that runs the teacher is --teacher-load."""
    if not args.teacher_from_lora_base:
        return
    if args.teacher_load is None:
        raise ValueError("--teacher-from-lora-base requires --teacher-load, the checkpoint the teacher is")
    if not args.use_lora:
        raise ValueError("--teacher-from-lora-base requires --use-lora: full-parameter training has no frozen base")
    if args.teacher_lora_adapter_paths is not None:
        raise ValueError(
            "--teacher-from-lora-base runs --teacher-load without adapters; drop --teacher-lora-adapter-path"
        )
    if args.teacher_cpu_offload:
        raise ValueError("--teacher-from-lora-base loads no teacher model; drop --teacher-cpu-offload")
    # PEFT's pissa, olora, corda and loftq inits rewrite the base weights they adapt, also when a saved adapter loads
    if args.lora_adapter_paths is None:
        if args.lora_init_weights not in ("gaussian", "kaiming-uniform"):
            raise ValueError(
                "--teacher-from-lora-base needs a LoRA init that leaves the base weights as loaded (gaussian or "
                f"kaiming-uniform), got --lora-init-weights {args.lora_init_weights}"
            )
    else:
        from peft import PeftConfig

        for adapter_path in args.lora_adapter_paths:
            adapter_config = PeftConfig.from_pretrained(adapter_path)
            # a saved kaiming-uniform init is True
            if adapter_config.init_lora_weights not in (True, False, "gaussian") or adapter_config.layer_replication:
                raise ValueError(
                    f"--teacher-from-lora-base needs an adapter that leaves the base model as loaded; {adapter_path} "
                    f"has init_lora_weights={adapter_config.init_lora_weights!r} and "
                    f"layer_replication={adapter_config.layer_replication!r}"
                )
    for trainer in compute_trainer_configs(args):
        trainer_args = compute_trainer_args(args, trainer)
        if trainer_args.teacher_load is not None and trainer_args.hf_checkpoint != trainer_args.teacher_load:
            raise ValueError(
                f"--teacher-from-lora-base: the {trainer.role} group trains LoRA over {trainer_args.hf_checkpoint}, "
                f"not over --teacher-load {trainer_args.teacher_load}; drop the flag to load the teacher on its own"
            )


def uses_trainer_rollout(args) -> bool:
    """Whether rollout denoising runs on the FSDP trainer instead of SGLang."""
    return getattr(args, "rollout_denoise_backend", "engine") == "trainer"


def rollout_skips_dit(args) -> bool:
    """Whether SGLang engines skip loading DiT weights (no engine denoising or weight sync)."""
    return bool(getattr(args, "rollout_skips_dit", False)) or uses_trainer_rollout(args)


def rollout_vae_load_mode(args) -> str:
    """Startup VAE weight-loading mode forwarded to SGLang engines ('full', 'encoder_only', or 'none')."""
    return getattr(args, "rollout_vae_load_mode", "full")


def rollout_merges_lora(args) -> bool:
    """The rollout gets only lora_A/lora_B and merges them: with --lora-ipc-weight-sync, or LoRA without --colocate."""
    return (
        args.use_lora
        and not args.train_only
        and not rollout_skips_dit(args)
        and (args.lora_ipc_weight_sync or not args.colocate)
    )


NATIVE_LORA_INIT_WEIGHTS = ("gaussian", "kaiming-uniform")


def validate_native_lora_args(args) -> None:
    """Native LoRA syncs the weights with its adapters merged in, and reads no PEFT adapter."""
    if not args.use_lora:
        return
    if args.lora_implementation != "native":
        if args.lora_forward == "merged":
            raise ValueError("--lora-forward merged is native LoRA's; PEFT runs its own forward: drop the flag")
        return
    if args.lora_forward == "merged" and not args.gradient_checkpointing:
        raise ValueError(
            "--lora-forward merged keeps each merged weight, whole, for the backward: add --gradient-checkpointing, "
            "which keeps one checkpointed block's at a time"
        )
    if rollout_merges_lora(args):
        raise ValueError(
            "native LoRA (the family's TrainPipelineConfig) syncs the weights with its adapters merged in, which a "
            "rollout engine cannot do itself: use --colocate without --lora-ipc-weight-sync"
        )
    for flag, adapter_paths in (
        ("--lora-adapter-path", args.lora_adapter_paths),
        ("--ref-lora-adapter-path", args.ref_lora_adapter_paths),
        ("--teacher-lora-adapter-path", args.teacher_lora_adapter_paths),
    ):
        if adapter_paths is not None:
            raise ValueError(f"native LoRA (the family's TrainPipelineConfig) reads no PEFT adapter: drop {flag}")
    # split experts shard dim 1 over expert_fsdp, which is the rank in an expert's lora_A [r, in]; which targets
    # land on experts is known only once the model is built
    if args.expert_parallel_size > 1 and args.lora_rank % args.expert_fsdp_size:
        raise ValueError(
            f"native LoRA with --expert-parallel-size {args.expert_parallel_size} needs --lora-rank "
            f"{args.lora_rank} to be a multiple of --expert-fsdp-size {args.expert_fsdp_size}"
        )
    if args.lora_init_weights not in NATIVE_LORA_INIT_WEIGHTS:
        raise ValueError(
            f"native LoRA initializes with {NATIVE_LORA_INIT_WEIGHTS}, got --lora-init-weights {args.lora_init_weights}"
        )


def validate_offload_rollout_drop_weights_args(args) -> None:
    # A --debug-rollout-only run never puts its engines to sleep.
    if not args.offload_rollout_drop_weights or args.debug_rollout_only:
        return
    if not args.offload_rollout:
        raise ValueError(
            "--offload-rollout-drop-weights changes how --offload-rollout frees the engines' weights: add it"
        )
    if rollout_merges_lora(args):
        raise ValueError(
            "--offload-rollout-drop-weights needs a weight sync that rewrites every weight; this one sends the LoRA "
            "adapters alone: drop --lora-ipc-weight-sync, or the flag"
        )


def validate_score_centering_args(args) -> None:
    """Score centering closes the Gaussian integral the stock flow-SDE step and its recorded log-probs define."""
    if not args.diffusion_score_centering:
        return
    if args.loss_type != "policy_loss":
        raise ValueError("--diffusion-score-centering is only supported for policy_loss / Flow-GRPO")
    scored_sde_types = [sde_type for sde_type in args.diffusion_sde_type.values() if sde_type != "ode"]
    if scored_sde_types != ["sde"] or args.sde_step_backend_path is not None:
        raise ValueError(
            "--diffusion-score-centering closes one stream's Gaussian integral: it requires one stream on "
            "--diffusion-sde-type sde with the default SDE step backend and any other stream on ode, got "
            f"{args.diffusion_sde_type}"
        )
    if not args.diffusion_debug_mode:
        raise ValueError(
            "--diffusion-score-centering requires --diffusion-debug-mode (rollout prev-sample means and noise stds)"
        )
    if args.diffusion_recompute_old_log_prob:
        raise ValueError(
            "--diffusion-score-centering centers against the rollout's own log-probs; drop --diffusion-recompute-old-log-prob"
        )
    if not 0.0 < args.diffusion_clip_range < 1.0:
        raise ValueError(
            f"--diffusion-score-centering requires 0 < --diffusion-clip-range < 1, got {args.diffusion_clip_range}"
        )


def validate_actor_lora_adapter(args) -> None:
    if args.lora_adapter_paths is None:
        return
    if not args.use_lora:
        raise ValueError("--lora-adapter-path requires --use-lora")
    if len(args.lora_adapter_paths) != len(args.update_weight_target_modules):
        raise ValueError(
            "--lora-adapter-path needs one adapter per --update-weight-target-module entry "
            f"{args.update_weight_target_modules}, got {len(args.lora_adapter_paths)}"
        )
    from peft import PeftConfig

    for component, adapter_path in zip(args.update_weight_target_modules, args.lora_adapter_paths, strict=True):
        adapter_config = PeftConfig.from_pretrained(adapter_path)
        if (
            adapter_config.use_dora
            or adapter_config.bias != "none"
            or adapter_config.lora_bias
            or adapter_config.modules_to_save
        ):
            raise ValueError(
                f"Actor LoRA adapter for {component} must contain only LoRA A/B matrices; "
                "DoRA, bias training, and modules_to_save are not supported by checkpoint and weight sync"
            )
        if rollout_merges_lora(args) and (
            adapter_config.use_rslora or adapter_config.rank_pattern or adapter_config.alpha_pattern
        ):
            raise ValueError(
                f"Rollout-merged LoRA (--lora-ipc-weight-sync, or LoRA without --colocate) requires uniform "
                f"standard LoRA for {component}; rsLoRA or per-layer rank/alpha need --colocate without "
                "--lora-ipc-weight-sync"
            )
        if (adapter_config.r, adapter_config.lora_alpha) != (args.lora_rank, args.lora_alpha):
            raise ValueError(
                f"Actor LoRA adapter for {component} has r={adapter_config.r}, lora_alpha={adapter_config.lora_alpha}; "
                f"set --lora-rank {adapter_config.r} --lora-alpha {adapter_config.lora_alpha} "
                f"instead of {args.lora_rank}/{args.lora_alpha}"
            )


def validate_lora_weight_sync_args(args) -> None:
    syncs_weights_to_rollout = not args.train_only and not args.debug_rollout_only and not rollout_skips_dit(args)
    if args.lora_ipc_weight_sync:
        if not args.use_lora:
            raise ValueError("--lora-ipc-weight-sync requires --use-lora")
        if not args.colocate and syncs_weights_to_rollout:
            raise ValueError(
                "--lora-ipc-weight-sync requires --colocate; without --colocate, LoRA always syncs "
                "lora_A/lora_B over NCCL for the rollout to merge"
            )
    if rollout_merges_lora(args) and not args.lora_target_modules:
        raise ValueError(
            "Rollout-merged LoRA requires LoRA target modules; "
            "set --hf-checkpoint (for per-model defaults) or --lora-target-modules."
        )


def validate_train_sde_backend(args) -> None:
    """Reject rollouts the train-side SDE backends cannot score like the engine does."""
    sde_types, no_const = args.diffusion_sde_type, args.diffusion_log_prob_no_const
    noise_levels = args.diffusion_noise_level
    # An ode stream carries zero log-probs and no noise: it conditions the joint forward and is not scored.
    scored = [stream_name for stream_name, sde_type in sde_types.items() if sde_type != "ode"]
    # The engine drops the Gaussian constants under this flag while FlowSdeStepBackend keeps them,
    # so every old/new log-prob ratio would be off.
    if args.sde_step_backend_path is None and any(
        no_const[stream_name] and sde_types[stream_name] == "sde" for stream_name in scored
    ):
        raise ValueError(
            "--diffusion-log-prob-no-const with --diffusion-sde-type sde needs a --sde-step-backend-path "
            "whose log_prob also drops the constants"
        )
    if not scored and _uses_flow_grpo_formula(args):
        raise ValueError(
            "--diffusion-sde-type ode is for DiffusionNFT (--loss-type nft), DiffusionART (--loss-type art), DMD2 "
            "or a custom loss formula; the Flow-GRPO loss needs an sde or cps rollout of at least one stream"
        )
    supervised = args.fsdp_supervised_streams
    unscored = [stream_name for stream_name in supervised if stream_name not in scored]
    if unscored and _uses_flow_grpo_formula(args):
        raise ValueError(
            "the Flow-GRPO loss trains a stream through the log-probs of its sde or cps steps: "
            f"--fsdp-supervised-streams {unscored} roll out as ode (--diffusion-sde-type {sde_types})"
        )
    # A scored stream left out of the ratio would be sampled without being accounted for.
    unsupervised = [stream_name for stream_name in scored if stream_name not in supervised]
    if unsupervised and _uses_flow_grpo_formula(args):
        raise ValueError(
            f"--diffusion-sde-type {sde_types} rolls {unsupervised} out as sde or cps, and "
            f"--fsdp-supervised-streams {supervised} leaves them out: a stream that is fed and not trained "
            "rolls out as ode"
        )
    # At a zero noise level a stream samples its own mean: a log-density has no noise to normalize by, and a
    # constant-free term only measures how far the new mean moved from the old one, which carries no reward signal.
    if any(noise_levels[stream_name] <= 0 for stream_name in scored):
        raise ValueError(
            f"--diffusion-noise-level must be positive for an sde or cps stream, got {noise_levels}; "
            "a stream rolled out without noise is --diffusion-sde-type ode"
        )
    # A step's log-prob adds the scored streams': a log-density and a squared distance without the constants
    # do not add.
    if len({no_const[stream_name] for stream_name in scored}) > 1:
        raise ValueError(
            f"the scored streams mix log-probs with and without the Gaussian constants: "
            f"--diffusion-sde-type {sde_types}"
        )
    if args.sde_step_backend_path is not None and len({sde_types[stream_name] for stream_name in scored}) > 1:
        raise ValueError(f"--sde-step-backend-path implements one dynamics; --diffusion-sde-type is {sde_types}")


def _uses_flow_grpo_formula(args) -> bool:
    return get_loss_hooks(args, "actor").formula is LOSS_HOOKS[("policy_loss", "actor")].formula


def validate_kl_beta_forms(args) -> None:
    """Reject a --diffusion-kl-beta the loss would not apply to the streams it is typed for."""
    # One beta > 0 over streams whose Flow-GRPO KL terms differ in scale.
    sde_types = set(args.diffusion_sde_type.values())
    if set(args.diffusion_kl_beta) != {None} or args.diffusion_kl_beta[None] <= 0:
        return
    # A scored stream's term divides the squared gap of its step means by 2 std^2 and an ode stream's is the plain
    # velocity MSE; their ratio changes by orders of magnitude from step to step, so no single beta suits both.
    if "ode" in sde_types and sde_types != {"ode"} and _uses_flow_grpo_formula(args):
        raise ValueError(
            f"--diffusion-kl-beta {args.diffusion_kl_beta[None]} covers ode and scored streams, whose KL terms "
            'differ in scale; give one per stream, e.g. "<scored stream>=0.04,<ode stream>=0.0001"'
        )


def resolve_log_prob_weights(args) -> dict[str, float] | None:
    """The scored streams' weights in the Flow-GRPO ratio; None keeps each stream's share of the elements."""
    weights = args.diffusion_log_prob_weight
    if weights is None:
        return None
    if not _uses_flow_grpo_formula(args):
        raise ValueError(
            f"--diffusion-log-prob-weight weighs the streams of the Flow-GRPO ratio; --loss-type {args.loss_type} "
            "has no Flow-GRPO ratio"
        )
    # An ode stream has no log-prob, so the weights name the scored streams, each of them: one left out would not train.
    scored = tuple(stream_name for stream_name, sde_type in args.diffusion_sde_type.items() if sde_type != "ode")
    return _resolve_per_stream("--diffusion-log-prob-weight", weights, scored)


def validate_loss_hook_paths(args) -> None:
    if args.loss_type == "custom_loss":
        return
    for name in (
        "custom_prepare_train_batch_path",
        "custom_loss_function_path",
        "custom_train_input_postprocess_path",
        "custom_train_output_function_path",
    ):
        if getattr(args, name) is not None:
            raise ValueError(
                f"--{name.replace('_', '-')} is read only under --loss-type custom_loss; "
                f"--loss-type {args.loss_type} selects its own hooks"
            )


def validate_frozen_params_in_forward_dtype_args(args) -> None:
    if not args.fsdp_frozen_params_in_forward_dtype:
        return
    if not args.use_lora and args.ref_load is None and args.teacher_load is None:
        raise ValueError(
            "--fsdp-frozen-params-in-forward-dtype has nothing to store: this run has no LoRA base and no frozen "
            "teacher or reference model (no --use-lora, --teacher-load or --ref-load)"
        )
    # A narrower master rounds the checkpoint before the forward dtype does; a load straight into the forward dtype
    # would skip that rounding.
    if args.fsdp_master_dtype != "fp32":
        raise ValueError(
            "--fsdp-frozen-params-in-forward-dtype casts frozen parameters down from an fp32 master, got "
            f"--fsdp-master-dtype {args.fsdp_master_dtype}"
        )
    # Native LoRA merges in float32 and rounds once, from the base weights its forward reads.
    if (
        args.use_lora
        and not args.train_only
        and not rollout_skips_dit(args)
        and not rollout_merges_lora(args)
        and args.lora_implementation != "native"
    ):
        raise ValueError(
            "--fsdp-frozen-params-in-forward-dtype: this weight sync merges the adapters into the base weights in "
            "the dtype the trainer stores them in, which the flag changes; send the adapters alone with "
            "--lora-ipc-weight-sync, or drop the flag"
        )


def validate_trainer_rollout_args(args, cfg_cls) -> None:
    """Resolve and validate --rollout-denoise-backend trainer at the single validation point."""
    if args.rollout_trainer_micro_batch_size < 1:
        raise ValueError(
            f"--rollout-trainer-micro-batch-size must be >= 1, got {args.rollout_trainer_micro_batch_size}"
        )
    if not uses_trainer_rollout(args):
        args.rollout_skips_dit = False
        args.rollout_vae_load_mode = "full"
        return
    if args.train_only:
        raise ValueError(
            "--rollout-denoise-backend trainer uses SGLang for 0-step prompt/reference encoding and "
            "cannot be combined with --train-only"
        )
    if args.debug_rollout_only:
        raise ValueError(
            "--rollout-denoise-backend trainer requires the FSDP actor model and cannot be combined "
            "with --debug-rollout-only"
        )
    if args.custom_generate_function_path is not None:
        raise ValueError(
            "--rollout-denoise-backend trainer owns the encode-then-denoise rollout loop and cannot be "
            "combined with --custom-generate-function-path"
        )
    allowed_rollout_fns = (
        "miles.rollout.sglang_diffusion_rollout.generate_rollout",
        "miles.rollout.trainer_diffusion_rollout.generate_rollout",
    )
    if args.rollout_function_path not in allowed_rollout_fns:
        raise ValueError(
            f"--rollout-denoise-backend trainer requires --rollout-function-path in {list(allowed_rollout_fns)}, "
            f"got {args.rollout_function_path!r}"
        )
    if args.eval_interval is not None:
        eval_fn_path = args.eval_function_path or args.rollout_function_path
        if eval_fn_path not in allowed_rollout_fns:
            raise ValueError(
                f"--rollout-denoise-backend trainer with --eval-interval requires --eval-function-path in "
                f"{list(allowed_rollout_fns)}, got {eval_fn_path!r}"
            )
    args.rollout_skips_dit = True
    args.rollout_vae_load_mode = "encoder_only" if cfg_cls.rollout_encode_uses_vae(args) else "none"
    needs_rm_decode = (
        requires_decoded_media(args)
        if getattr(args, "reward_weights_by_stream_view", None) is not None
        else (args.custom_rm_path is not None or args.rm_type != "none")
    )
    if needs_rm_decode or args.eval_interval is not None:
        from miles.backends.fsdp_utils.decoder_hub import has_trainer_decoder, registered_trainer_decoders

        if not has_trainer_decoder(args.diffusion_model_family):
            raise ValueError(
                f"--rollout-denoise-backend trainer needs a trainer-side VAE decoder for model family "
                f"{args.diffusion_model_family!r} (required by reward model or online eval); "
                f"supported decoders: {list(registered_trainer_decoders())}"
            )


def validate_flow_shifts(args, streams: tuple[str, ...]) -> None:
    """--fsdp-flow-shift's values, and under DMD2, whose critic noises every stream, a shift for each of them."""
    shifts = args.fsdp_flow_shift or {}
    if not all(math.isfinite(shift) and shift > 0 for shift in shifts.values()):
        raise ValueError(f"--fsdp-flow-shift values must be finite and positive, got {args.fsdp_flow_shift}")
    if args.loss_type == "dmd2" and not set(streams) <= set(shifts):
        raise ValueError(
            f"--loss-type dmd2 noises every stream on the critic's sigma grid: --fsdp-flow-shift takes a shift for "
            f"each of {list(streams)}, got {args.fsdp_flow_shift}"
        )


def validate_art_args(args) -> None:
    """DiffusionART's v_old and per-prompt aggregation hold only for the rollout and train layout checked here."""
    if args.loss_type != "art" or args.debug_rollout_only:
        return
    from miles.rollout.step_strategy_hub import random_step_subset_and_return_last, sde_window
    from miles.utils.misc import load_function

    if set(args.diffusion_sde_type.values()) != {"ode"}:
        raise ValueError(
            f"--loss-type art trains on a deterministic rollout: set --diffusion-sde-type ode, got "
            f"{args.diffusion_sde_type}"
        )
    step_strategy = load_function(args.diffusion_step_strategy_path)
    if step_strategy is sde_window:
        if args.diffusion_num_sde_steps != args.diffusion_num_steps or args.diffusion_sde_window_range is not None:
            raise ValueError(
                "--loss-type art with sde_window trains every rollout step: pass --diffusion-step-strategy-path "
                f"miles.rollout.step_strategy_hub.sde_window --diffusion-num-sde-steps {args.diffusion_num_steps}, "
                "without --diffusion-sde-window-range (or use random_step_subset_and_return_last for ART-Flash)"
            )
    elif step_strategy is random_step_subset_and_return_last:
        from miles.rollout.step_strategy_hub import parse_step_window_range

        lo, hi = parse_step_window_range(args, args.diffusion_num_steps)
        if not 1 <= args.diffusion_num_sde_steps <= hi - lo:
            raise ValueError(
                f"--loss-type art with random_step_subset_and_return_last requires 1 <= --diffusion-num-sde-steps <= {hi - lo}, "
                f"got {args.diffusion_num_sde_steps}"
            )
    else:
        raise ValueError(
            "--loss-type art trains with --diffusion-step-strategy-path "
            "miles.rollout.step_strategy_hub.sde_window (full trajectory) or "
            "miles.rollout.step_strategy_hub.random_step_subset_and_return_last (ART-Flash)"
        )
    if args.rollout_weights != "actor":
        raise ValueError(
            "--loss-type art takes v_old from the actor's weights; drop --use-ema and --rollout-weights ema"
        )
    if any(beta > 0 for beta in args.diffusion_kl_beta.values()):
        raise ValueError("--loss-type art has no KL term; anchor it with --diffusion-art-reference-mse-beta")
    reference_mse_beta = args.diffusion_art_reference_mse_beta
    if not (math.isfinite(reference_mse_beta) and reference_mse_beta >= 0):
        raise ValueError(f"--diffusion-art-reference-mse-beta must be finite and >= 0, got {reference_mse_beta}")
    if (reference_mse_beta > 0) != (args.ref_mode != "none"):
        raise ValueError(
            "--diffusion-art-reference-mse-beta and --ref-mode (lora_base or ref) of --loss-type art go together, got "
            f"{reference_mse_beta} and {args.ref_mode}"
        )
    if args.diffusion_recompute_old_log_prob:
        raise ValueError(
            "--loss-type art always runs the pass that stores v_old; drop --diffusion-recompute-old-log-prob"
        )
    if args.micro_batch_size_sample is not None or args.diffusion_shape_strategy_path is not None:
        raise ValueError(
            "--loss-type art deals each prompt's samples to the optimizer steps: use --micro-batch-size, without "
            "--micro-batch-size-sample / --micro-batch-size-tstep and without --diffusion-shape-strategy-path"
        )
    if args.num_steps_per_rollout > 2:
        raise ValueError(
            "--loss-type art takes the reference's 2 optimizer steps per rollout (1 is its ablation without the "
            f"restoring second step), got {args.num_steps_per_rollout}: pass --num-steps-per-rollout 2"
        )
    dp_size = args.actor_num_gpus_per_node * args.actor_num_nodes // args.sequence_parallel_size
    num_samples = args.rollout_batch_size * args.n_samples_per_prompt
    if (
        args.train_dp_split_mode != "contiguous"
        or args.rollout_batch_size % dp_size != 0
        or args.n_samples_per_prompt < 2
        or args.n_samples_per_prompt % args.num_steps_per_rollout != 0
        or num_samples != args.global_batch_size * args.num_steps_per_rollout
    ):
        raise ValueError(
            "--loss-type art takes each prompt's direction from all of its samples on one DP rank and splits them "
            "evenly over the optimizer steps: it needs --train-dp-split-mode contiguous, --rollout-batch-size "
            f"{args.rollout_batch_size} divisible by the {dp_size} DP ranks, --n-samples-per-prompt "
            f"{args.n_samples_per_prompt} >= 2 and divisible by --num-steps-per-rollout "
            f"{args.num_steps_per_rollout}, and a rollout's {num_samples} samples equal to --global-batch-size "
            f"{args.global_batch_size} x --num-steps-per-rollout"
        )
    if not (math.isfinite(args.diffusion_art_mask_threshold) and args.diffusion_art_mask_threshold > 0):
        raise ValueError(
            f"--diffusion-art-mask-threshold must be finite and positive, got {args.diffusion_art_mask_threshold}"
        )


def validate_dmd2_args(args) -> None:
    if args.loss_type != "dmd2":
        if args.critic_load is not None or args.critic_lr is not None:
            raise ValueError("--critic-load and --critic-lr configure the critic group of --loss-type dmd2")
        if args.dmd2_pdmd:
            raise ValueError("--dmd2-pdmd projects the student update of --loss-type dmd2")
        if args.dmd2_critic_draw_seed != "microbatch":
            raise ValueError("--dmd2-critic-draw-seed seeds the critic of --loss-type dmd2")
        return
    if args.teacher_load is None:
        raise ValueError("--loss-type dmd2 requires --teacher-load to score the student's samples")
    if args.dmd2_teacher_guidance_scale is None or args.dmd2_teacher_guidance_scale < 1:
        raise ValueError(
            f"--loss-type dmd2 requires --dmd2-teacher-guidance-scale >= 1, got {args.dmd2_teacher_guidance_scale}"
        )
    min_sigma, max_sigma = args.dmd2_score_sigma_range
    if not 0 <= min_sigma < max_sigma <= 1:
        raise ValueError(f"--dmd2-score-sigma-range needs 0 <= MIN < MAX <= 1, got {min_sigma} {max_sigma}")
    if args.diffusion_guidance_scale != 1.0 or args.diffusion_true_cfg_scale is not None:
        raise ValueError(
            "--loss-type dmd2 samples the student unguided; set --diffusion-guidance-scale 1.0 "
            "and drop --diffusion-true-cfg-scale"
        )
    if args.teacher_lora_adapter_paths is not None:
        raise ValueError(
            "--loss-type dmd2 takes its teacher from --teacher-load alone; drop --teacher-lora-adapter-path"
        )
    if args.ref_mode != "none":
        raise ValueError("--loss-type dmd2 uses no reference model; drop --ref-mode and --diffusion-kl-beta")
    if args.diffusion_recompute_old_log_prob:
        raise ValueError("--diffusion-recompute-old-log-prob is only supported for policy_loss / Flow-GRPO, not DMD2")
    if args.num_steps_per_rollout != 1:
        raise ValueError(
            f"--loss-type dmd2 takes one actor step per rollout, got --num-steps-per-rollout "
            f"{args.num_steps_per_rollout}; the critic scores each rollout once, for that step"
        )
    dp_size = args.actor_num_gpus_per_node * args.actor_num_nodes // args.sequence_parallel_size
    critic_steps = args.dmd2_critic_steps_per_rollout
    if (
        critic_steps < 1
        or args.global_batch_size % (critic_steps * dp_size) != 0
        or (args.global_batch_size // (critic_steps * dp_size)) % args.micro_batch_size != 0
    ):
        raise ValueError(
            f"--dmd2-critic-steps-per-rollout {critic_steps} must be >= 1 and split each of the {dp_size} DP "
            f"shards of the {args.global_batch_size} samples per rollout into whole --micro-batch-size "
            f"{args.micro_batch_size} micro-batches"
        )


def validate_train_balance_args(args, cfg_cls) -> None:
    """--train-balance-microbatches-by-length re-deals DMD2's one train pair per sample, sorted by what ``cfg_cls``
    reports as each sample's train sequence length."""
    if not args.train_balance_microbatches_by_length:
        return
    from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig

    if args.loss_type != "dmd2":
        raise ValueError(
            "--train-balance-microbatches-by-length deals the one train pair per sample of --loss-type dmd2; it is "
            f"untested with --loss-type {args.loss_type}"
        )
    if args.micro_batch_size_sample is not None:
        raise ValueError(
            "--train-balance-microbatches-by-length deals whole micro-batches of --micro-batch-size samples; drop "
            "--micro-batch-size-sample / --micro-batch-size-tstep, whose tiles it would scatter"
        )
    if args.use_output_store:
        raise ValueError(
            "--train-balance-microbatches-by-length sorts by the rollout cond the rollout manager holds, which "
            "--use-output-store leaves in the store until the trainer reads it; drop one of them"
        )
    if cfg_cls.train_sequence_length.__func__ is TrainPipelineConfig.train_sequence_length.__func__:
        raise ValueError(
            f"{cfg_cls.__name__} does not report a sample's train sequence length (train_sequence_length), which "
            "--train-balance-microbatches-by-length sorts by"
        )


def _known_pairs_per_sample(args, conversion_fn) -> int | None:
    from miles.ray.data_conversion_hub import dmd2
    from miles.ray.data_conversion_hub.flow_grpo import expand_samples_to_train_pairs
    from miles.rollout.step_strategy_hub import epoch_global_random_choice, sde_window
    from miles.utils.misc import load_function

    if conversion_fn is dmd2.expand_samples_to_train_pairs:
        return 1
    if conversion_fn is not expand_samples_to_train_pairs or not args.diffusion_step_strategy_path:
        return None
    step_fn = load_function(args.diffusion_step_strategy_path)
    num_sde_steps = args.diffusion_num_sde_steps
    if num_sde_steps <= 0:
        return None
    if step_fn is sde_window:
        return num_sde_steps
    if step_fn is epoch_global_random_choice and args.diffusion_sde_candidate_steps is not None:
        return min(num_sde_steps, len(args.diffusion_sde_candidate_steps.split(",")))
    return None


def _validate_mixed_shape_microbatch(args, conversion_fn) -> None:
    if args.rollout_batch_size <= 1:
        return
    dp_size = args.actor_num_gpus_per_node * args.actor_num_nodes // args.sequence_parallel_size
    group_samples = (
        (args.n_samples_per_prompt // dp_size if args.n_samples_per_prompt % dp_size == 0 else 1)
        if args.train_dp_split_mode == "stride"
        else args.n_samples_per_prompt
    )
    if args.micro_batch_size_sample is not None:
        if args.micro_batch_size_sample <= 1:
            return
        samples_per_rank = (args.rollout_batch_size * args.n_samples_per_prompt) // dp_size
        samples_per_step = samples_per_rank // args.num_steps_per_rollout
        aligned_samples = math.gcd(group_samples, samples_per_rank, samples_per_step)
        eff_sample = min(args.micro_batch_size_sample, samples_per_step)
        if aligned_samples % eff_sample != 0:
            raise ValueError(
                f"--diffusion-shape-strategy-path needs --micro-batch-size-sample ({args.micro_batch_size_sample}) "
                f"to divide the {aligned_samples} samples per prompt group on each DP rank, so that no micro-batch "
                "mixes shapes"
            )
        return

    if args.micro_batch_size <= 1:
        return
    pairs_per_sample = _known_pairs_per_sample(args, conversion_fn)
    if pairs_per_sample is None:
        return
    group_pairs = group_samples * pairs_per_sample
    pairs_per_rank = (args.rollout_batch_size * args.n_samples_per_prompt * pairs_per_sample) // dp_size
    pairs_per_step = pairs_per_rank // args.num_steps_per_rollout
    aligned_pairs = math.gcd(group_pairs, pairs_per_rank, pairs_per_step)
    if aligned_pairs % args.micro_batch_size != 0:
        raise ValueError(
            f"--diffusion-shape-strategy-path needs --micro-batch-size ({args.micro_batch_size}) "
            f"to divide the {aligned_pairs} train pairs per prompt group on each DP rank, so that no micro-batch "
            "mixes shapes"
        )


def validate_shape_strategy(args, cfg_cls) -> None:
    """Validate mixed-shape args and derive ``diffusion_resolution_bucket_list`` / ``_weights`` and
    ``diffusion_num_frames_bucket_list`` / ``_weights``."""
    args.diffusion_resolution_bucket_list = ()
    args.diffusion_resolution_bucket_weights = None
    args.diffusion_num_frames_bucket_list = ()
    args.diffusion_num_frames_bucket_weights = None
    if args.diffusion_shape_strategy_path is None:
        # Only a strategy reads the buckets: without one they would be dropped without a word.
        canvas_flags = [
            flag
            for flag, value in (
                ("--diffusion-resolution-buckets", args.diffusion_resolution_buckets),
                ("--diffusion-resolution-weights", args.diffusion_resolution_weights),
            )
            if value is not None
        ]
        length_flags = [
            flag
            for flag, value in (
                ("--diffusion-num-frames-buckets", args.diffusion_num_frames_buckets),
                ("--diffusion-num-frames-weights", args.diffusion_num_frames_weights),
            )
            if value is not None
        ]
        if canvas_flags or length_flags:
            picks = "product" if canvas_flags and length_flags else "resolution" if canvas_flags else "num_frames"
            flags = canvas_flags + length_flags
            raise ValueError(
                f"{' / '.join(flags)} {'is' if len(flags) == 1 else 'are'} read by a shape strategy: add "
                f"--diffusion-shape-strategy-path, e.g. miles.rollout.shape_strategy_hub.weighted_{picks}"
            )
        return

    from miles.ray.data_conversion_hub import conversion_labels_rollout_shape, resolve_conversion
    from miles.rollout.shape_strategy_hub import (
        parse_num_frames_buckets,
        parse_num_frames_weights,
        parse_resolution_buckets,
        parse_resolution_weights,
    )
    from miles.utils.misc import load_function

    # Each axis needs its own capability; a family with lengths alone keeps the run's canvas (apply_shape_strategy).
    if not (cfg_cls.supports_mixed_resolution or cfg_cls.supports_mixed_num_frames):
        raise ValueError(
            f"{cfg_cls.__name__} trains at one shape (supports_mixed_resolution=False, "
            "supports_mixed_num_frames=False); drop --diffusion-shape-strategy-path and set --diffusion-height / "
            "--diffusion-width / --diffusion-output-num-frames."
        )
    granularity = cfg_cls.resolution_granularity
    if cfg_cls.supports_mixed_resolution and (granularity is None or granularity <= 0):
        raise ValueError(
            f"{cfg_cls.__name__} sets supports_mixed_resolution=True without a positive resolution_granularity"
        )

    conversion = resolve_conversion(args)
    if not conversion_labels_rollout_shape(conversion.fn):
        raise ValueError(
            f"--diffusion-shape-strategy-path has no effect through {conversion.where}: it does not "
            "label train pairs with the shape (resolution and frame count) their sample was drawn at. Declare "
            "labelling with @miles.ray.data_conversion_hub.labels_rollout_shape."
        )

    _validate_mixed_shape_microbatch(args, conversion.fn)

    if args.diffusion_resolution_buckets is not None:
        if not cfg_cls.supports_mixed_resolution:
            raise ValueError(
                f"{cfg_cls.__name__} trains at one resolution (supports_mixed_resolution=False); "
                "drop --diffusion-resolution-buckets and set --diffusion-height / --diffusion-width."
            )
        buckets = parse_resolution_buckets(args.diffusion_resolution_buckets, granularity=granularity)
        # The family decides which canvases its engine renders as asked (H3: by aspect ratio and short edge).
        for height, width in buckets:
            cfg_cls.check_rollout_resolution(height, width, source=f"--diffusion-resolution-buckets {height}x{width}")
        weights = parse_resolution_weights(args.diffusion_resolution_weights, len(buckets))
        args.diffusion_resolution_bucket_list = tuple(buckets)
        args.diffusion_resolution_bucket_weights = None if weights is None else tuple(weights)
    elif args.diffusion_resolution_weights is not None:
        raise ValueError("--diffusion-resolution-weights weights --diffusion-resolution-buckets, which is unset")

    if args.diffusion_num_frames_buckets is not None:
        if not cfg_cls.supports_mixed_num_frames:
            raise ValueError(
                f"{cfg_cls.__name__} trains at one frame count (supports_mixed_num_frames=False); "
                "drop --diffusion-num-frames-buckets and set --diffusion-output-num-frames."
            )
        frame_buckets = parse_num_frames_buckets(args.diffusion_num_frames_buckets)
        for num_frames in frame_buckets:
            cfg_cls.check_rollout_num_frames(num_frames, source="--diffusion-num-frames-buckets")
        frame_weights = parse_num_frames_weights(args.diffusion_num_frames_weights, len(frame_buckets))
        args.diffusion_num_frames_bucket_list = tuple(frame_buckets)
        args.diffusion_num_frames_bucket_weights = None if frame_weights is None else tuple(frame_weights)
    elif args.diffusion_num_frames_weights is not None:
        raise ValueError("--diffusion-num-frames-weights weights --diffusion-num-frames-buckets, which is unset")

    _validate_builtin_shape_strategy(args, load_function(args.diffusion_shape_strategy_path))


def _validate_builtin_shape_strategy(args, strategy) -> None:
    """A built-in strategy reads exactly the buckets it picks from; a custom one, or metadata_shape, may name any
    buckets, which then only declare per-bucket metrics."""
    from miles.rollout import shape_strategy_hub as hub

    reads = {
        hub.weighted_resolution: ("resolution",),
        hub.balanced_resolution: ("resolution",),
        hub.weighted_num_frames: ("num_frames",),
        hub.balanced_num_frames: ("num_frames",),
        hub.weighted_product: ("resolution", "num_frames"),
        hub.balanced_product: ("resolution", "num_frames"),
        hub.weighted_paired: ("resolution", "num_frames"),
        hub.balanced_paired: ("resolution", "num_frames"),
    }.get(strategy)
    if reads is None:
        return
    name = f"miles.rollout.shape_strategy_hub.{strategy.__name__}"
    for axis, flag, value in (
        ("resolution", "--diffusion-resolution-buckets", args.diffusion_resolution_buckets),
        ("num_frames", "--diffusion-num-frames-buckets", args.diffusion_num_frames_buckets),
    ):
        given = value is not None
        if axis in reads and not given:
            raise ValueError(f"{name} needs {flag}")
        if axis not in reads and given:
            raise ValueError(
                f"{name} does not read {flag}; pick a canvas and a length with the product or paired strategies "
                "of miles.rollout.shape_strategy_hub"
            )
    weights = [
        flag
        for flag, value in (
            ("--diffusion-resolution-weights", args.diffusion_resolution_weights),
            ("--diffusion-num-frames-weights", args.diffusion_num_frames_weights),
        )
        if value is not None
    ]
    if strategy.__name__.startswith("balanced_") and weights:
        raise ValueError(
            f"{name} takes every bucket once per cycle, so it reads no weights; drop {' and '.join(weights)}"
        )
    canvases = [f"{height}x{width}" for height, width in args.diffusion_resolution_bucket_list]
    lengths = [str(num_frames) for num_frames in args.diffusion_num_frames_bucket_list]
    if strategy in (hub.weighted_paired, hub.balanced_paired):
        if len(canvases) != len(lengths):
            raise ValueError(
                f"{name} pairs the i-th canvas with the i-th length, but --diffusion-resolution-buckets has "
                f"{len(canvases)} and --diffusion-num-frames-buckets {len(lengths)}"
            )
        if args.diffusion_num_frames_weights is not None:
            raise ValueError(
                f"{name} picks a pair by --diffusion-resolution-weights; drop --diffusion-num-frames-weights"
            )
        picks = [
            (
                "pair",
                "--diffusion-resolution-buckets / --diffusion-num-frames-buckets",
                "--diffusion-resolution-weights",
                [f"{canvas} at {num_frames} frames" for canvas, num_frames in zip(canvases, lengths, strict=True)],
            )
        ]
    else:
        picks = [
            ("bucket", flag, weights_flag, buckets)
            for axis, flag, weights_flag, buckets in (
                ("resolution", "--diffusion-resolution-buckets", "--diffusion-resolution-weights", canvases),
                ("num_frames", "--diffusion-num-frames-buckets", "--diffusion-num-frames-weights", lengths),
            )
            if axis in reads
        ]
    # What a built-in picks must be listed once: a repeat would weight it out of sight (weighted_*) or take it more
    # than once per cycle (balanced_*). A paired one picks (canvas, length) pairs, so a canvas or a length may come
    # back in several pairs, e.g. one length for every canvas but a square one that runs longer.
    for what, flag, weights_flag, buckets in picks:
        repeated = next((bucket for index, bucket in enumerate(buckets) if bucket in buckets[:index]), None)
        if repeated is None:
            continue
        if strategy.__name__.startswith("weighted_"):
            how, fix = f"draws each {what} by {weights_flag}", "list it once and weight it there"
        else:
            twin = strategy.__name__.replace("balanced_", "weighted_", 1)
            how, fix = (
                f"takes each {what} once per cycle",
                f"list it once, or weight it with {twin} and {weights_flag}",
            )
        raise ValueError(f"{name} {how}, but {repeated} comes more than once in {flag}; {fix}")


def miles_validate_args(args):
    args.eval_datasets = _resolve_eval_datasets(args)

    if args.eval_interval is not None:
        assert args.eval_datasets, "Evaluation datasets must be configured when eval_interval is set."

    if args.save_interval is not None:
        assert args.save is not None, "'--save' is required when save_interval is set."

    if args.rollout_fetch_in_parser and not args.use_miles_router:
        raise ValueError("--rollout-fetch-in-parser requires --use-miles-router for its pick/ack endpoints")

    if args.rollout_fetch_in_parser and args.rollout_num_gpus:
        slots = args.sglang_server_concurrency * args.rollout_num_gpus // args.rollout_num_gpus_per_engine
        if args.rollout_parser_num_workers < slots:
            raise ValueError(
                f"--rollout-fetch-in-parser needs --rollout-parser-num-workers >= the "
                f"{slots} concurrency slots, got {args.rollout_parser_num_workers}"
            )

    if (args.micro_batch_size_sample is None) != (args.micro_batch_size_tstep is None):
        raise ValueError("--micro-batch-size-sample and --micro-batch-size-tstep must be set together")
    if args.micro_batch_size_sample is not None:
        args.micro_batch_size = args.micro_batch_size_sample * args.micro_batch_size_tstep

    if args.eval_reward_key is None:
        args.eval_reward_key = args.reward_key

    args.update_weight_target_modules = [
        name.strip() for name in args.update_weight_target_module.split(",") if name.strip()
    ]
    if not args.update_weight_target_modules:
        raise ValueError(
            f"--update-weight-target-module must name at least one module, got {args.update_weight_target_module!r}"
        )
    if len(set(args.update_weight_target_modules)) != len(args.update_weight_target_modules):
        raise ValueError(f"--update-weight-target-module has duplicates: {args.update_weight_target_module!r}")
    untrained_modules = sorted(set(args.hf_checkpoint_component) - set(args.update_weight_target_modules))
    if untrained_modules:
        raise ValueError(
            f"--hf-checkpoint-component names {untrained_modules}, which --update-weight-target-module "
            f"{args.update_weight_target_module!r} does not train"
        )
    args.hf_checkpoint_components = {
        module_name: args.hf_checkpoint_component.get(module_name, module_name)
        for module_name in args.update_weight_target_modules
    }
    validate_loss_hook_paths(args)
    validate_reference_model_args(args)
    validate_actor_lora_adapter(args)

    if args.wandb_log_image_interval < 1:
        raise ValueError(f"wandb_log_image_interval must be >= 1, got {args.wandb_log_image_interval}")

    args.rollout_patch_groups = [name for name in (args.rollout_patch_group or "").split(",") if name]

    if not args.hf_checkpoint:
        raise ValueError("--hf-checkpoint is required: it names the diffusers pipeline to train and to serve.")

    from miles.utils.misc import load_function

    if args.train_pipeline_config_path is not None:
        if args.diffusion_model_family is not None:
            raise ValueError("--train-pipeline-config-path and --diffusion-model-family both name a config; pass one.")
        # Explicit config path IS the identity (custom classes never need registering).
        cfg_cls = load_function(args.train_pipeline_config_path)
        args.diffusion_model_family = None
    else:
        if args.diffusion_model_family is None:
            args.diffusion_model_family = train_pipeline_config.resolve_diffusion_model_family(args.hf_checkpoint)
        else:
            # Downstream lookups compare this exactly (encoder_hub.get_encoder), so normalize
            # here rather than at every reader.
            args.diffusion_model_family = args.diffusion_model_family.strip().lower()
        cfg_cls = train_pipeline_config.get_train_pipeline_config_cls(args.diffusion_model_family)
        args.train_pipeline_config_path = f"{cfg_cls.__module__}.{cfg_cls.__qualname__}"
    if args.model_backend_path is None:
        args.model_backend_path = cfg_cls.model_backend_path
    args.primary_stream = cfg_cls.primary_stream
    if args.video_fps is None:
        args.video_fps = cfg_cls.default_video_fps
    if not cfg_cls.supports_cfg_training and (
        args.diffusion_guidance_scale != 1.0 or args.diffusion_negative_prompt is not None
    ):
        raise ValueError(
            f"{cfg_cls.__name__} trains unguided (supports_cfg_training=False); set "
            f"--diffusion-guidance-scale 1.0 and drop --diffusion-negative-prompt"
        )
    if cfg_cls.tasks and args.diffusion_task not in cfg_cls.tasks:
        raise ValueError(
            f"{cfg_cls.__name__} trains --diffusion-task {list(cfg_cls.tasks)}, got {args.diffusion_task!r}"
        )
    # --config sets every key the parser does not define; a stream list typed there would be overwritten below.
    already_set = [name for name in _STREAM_LIST_KEYS if name in vars(args)]
    if already_set:
        raise ValueError(
            f"{already_set} is already set: a run's extra streams come from the model family "
            f"({cfg_cls.__name__}.forward_extra_streams), and --rollout-extra-streams is gone"
        )
    if hasattr(cfg_cls, "trainable_extra_streams"):
        raise ValueError(
            f"{cfg_cls.__name__}.trainable_extra_streams is now forward_extra_streams: the streams the config's "
            "forward reads besides the primary one"
        )
    args.forward_extra_streams = list(cfg_cls.forward_extra_streams)
    streams = (args.primary_stream, *args.forward_extra_streams)
    args.fsdp_supervised_streams = _resolve_supervised_streams(args, streams, cfg_cls.__name__)
    args.diffusion_sde_type = _resolve_per_stream("--diffusion-sde-type", args.diffusion_sde_type, streams)
    args.diffusion_noise_level = _resolve_per_stream("--diffusion-noise-level", args.diffusion_noise_level, streams)
    validate_kl_beta_forms(args)
    args.diffusion_kl_beta = _resolve_per_stream("--diffusion-kl-beta", args.diffusion_kl_beta, streams)
    args.diffusion_log_prob_weight = resolve_log_prob_weights(args)
    validate_score_centering_args(args)
    validate_flow_shifts(args, streams)
    cfg_cls.validate_args(args)
    validate_train_balance_args(args, cfg_cls)
    if args.use_lora:
        if args.lora_target_modules is None:
            args.lora_target_modules = list(cfg_cls.lora_target_modules)
        args.lora_implementation = cfg_cls.lora_implementation

    if args.rollout_patch_groups:
        from miles.backends.sglang_diffusion_utils.monkey_patches import validate_rollout_patch_groups

        validate_rollout_patch_groups(args.rollout_patch_groups)
        if args.use_lora and any(name in args.rollout_patch_groups for name in ("qwen_image", "qwen_image21")):
            # Missing on engines whose ServerArgs predates --lora-merge-mode.
            if getattr(args, "sglang_lora_merge_mode", None) != "dynamic":
                logger.warning(
                    "qwen_image / qwen_image21 run LoRA without --sglang-lora-merge-mode dynamic; the engine "
                    "auto-merges the adapters into the base weights, introducing precision "
                    "drift against the trainer's unmerged forward — training still works."
                )

    validate_lora_weight_sync_args(args)

    if not 0.0 <= args.ema_decay_init <= 1.0:
        raise ValueError(f"--ema-decay-init must be in [0, 1], got {args.ema_decay_init}")
    if not math.isfinite(args.ema_decay_ramp) or args.ema_decay_ramp < 0.0:
        raise ValueError(f"--ema-decay-ramp must be finite and non-negative, got {args.ema_decay_ramp}")
    if not 0.0 <= args.ema_decay_max <= 1.0:
        raise ValueError(f"--ema-decay-max must be in [0, 1], got {args.ema_decay_max}")
    if args.ema_decay_flat_steps < 0:
        raise ValueError(f"--ema-decay-flat-steps must be non-negative, got {args.ema_decay_flat_steps}")
    if args.use_ema and args.loss_type != "nft" and args.rollout_weights != "ema":
        raise ValueError("--use-ema has no consumer; use --loss-type nft or --rollout-weights ema")
    if args.rollout_weights == "ema" and not args.use_ema:
        raise ValueError("--rollout-weights ema requires --use-ema")

    if args.loss_type == "sft_loss":
        if not args.train_only:
            raise ValueError("--loss-type sft_loss runs no rollout engines; pass --train-only")
        if args.rollout_function_path == "miles.rollout.sglang_rollout.generate_rollout":
            raise ValueError(
                "--loss-type sft_loss does not run rollout engines; pass "
                "--rollout-function-path miles.rollout.sft_rollout.generate_rollout (or your own)"
            )
        for name in ("custom_convert_samples_to_train_data_path", "custom_rollout_log_function_path"):
            if getattr(args, name) is None:
                raise ValueError(
                    f"--loss-type sft_loss requires --{name.replace('_', '-')}; "
                    "see scripts/run_diffusion_sft_wan22.py"
                )
        if args.prompt_data is None:
            raise ValueError("--loss-type sft_loss requires --prompt-data (jsonl with prompt + target.visual)")
        if args.rollout_function_path == "miles.rollout.sft_rollout.generate_rollout":
            if args.sft_encoder_checkpoint is None:
                raise ValueError(
                    "--loss-type sft_loss requires --sft-encoder-checkpoint "
                    "(HF name or path holding the family's tokenizer/text_encoder/vae)"
                )
            from miles.rollout.encoder_hub import get_encoder

            get_encoder(args.diffusion_model_family, args.diffusion_task).validate_args(args)
        if args.fsdp_flow_shift is None or "visual" not in args.fsdp_flow_shift:
            raise ValueError("--loss-type sft_loss requires a visual --fsdp-flow-shift for the training sigma grid")
        if not set(args.fsdp_supervised_streams) <= {"visual", "audio"}:
            raise ValueError(
                f"--fsdp-supervised-streams names only visual and audio, got {args.fsdp_supervised_streams}"
            )
        if "visual" not in args.fsdp_supervised_streams:
            # The visual sigma picks the DiT component and the sigma-bucket metrics.
            raise ValueError("--fsdp-supervised-streams must include visual")
        if args.n_samples_per_prompt != 1:
            raise ValueError("--loss-type sft_loss requires --n-samples-per-prompt 1")
        if args.eval_interval is not None:
            raise ValueError("--loss-type sft_loss does not support --eval-interval (no rollout engines)")
        if any(beta > 0 for beta in args.diffusion_kl_beta.values()):
            raise ValueError("--loss-type sft_loss does not support --diffusion-kl-beta")
        if args.diffusion_recompute_old_log_prob:
            raise ValueError("--loss-type sft_loss does not support --diffusion-recompute-old-log-prob")
        if args.ref_mode != "none":
            raise ValueError("--loss-type sft_loss does not use a reference model; drop --ref-mode")
        if args.use_ema:
            raise ValueError("--loss-type sft_loss does not support --use-ema")

    is_nft = args.loss_type == "nft"
    if is_nft:
        if any(
            args.diffusion_noise_level[stream_name] == 0 and sde_type != "ode"
            for stream_name, sde_type in args.diffusion_sde_type.items()
        ):
            raise ValueError("--loss-type nft with --diffusion-noise-level 0 requires --diffusion-sde-type ode")
        if args.diffusion_nft_beta <= 0:
            raise ValueError(f"--diffusion-nft-beta must be > 0, got {args.diffusion_nft_beta}")
        if args.diffusion_adv_clip_max <= 0:
            raise ValueError(f"--diffusion-adv-clip-max must be > 0, got {args.diffusion_adv_clip_max}")
        if not 0 <= args.diffusion_nft_num_dropped_timesteps < args.diffusion_num_steps:
            raise ValueError(
                f"--diffusion-nft-num-dropped-timesteps must be in [0, --diffusion-num-steps="
                f"{args.diffusion_num_steps}), got {args.diffusion_nft_num_dropped_timesteps}"
            )
        if args.diffusion_recompute_old_log_prob:
            raise ValueError(
                "--diffusion-recompute-old-log-prob is only supported for policy_loss / Flow-GRPO, not NFT"
            )

    if is_nft and not (args.use_ema and args.rollout_weights == "ema"):
        raise ValueError("--loss-type nft samples and trains against pi_old; set --use-ema --rollout-weights ema")
    if any(beta > 0 for beta in args.diffusion_kl_beta.values()) and args.ref_mode == "none":
        raise ValueError("--diffusion-kl-beta > 0 requires a reference model; set --ref-mode lora_base or ref")

    if args.dump_details is not None:
        args.save_debug_rollout_data = f"{args.dump_details}/rollout_data/{{rollout_id}}.pt"
        args.save_debug_train_data = f"{args.dump_details}/train_data/{{rollout_id}}_{{rank}}.pt"

    if args.load_debug_rollout_data is not None:
        logger.info(
            f"load_debug_rollout_data {args.load_debug_rollout_data} is set, "
            "will not instantiate sglang servers and will only run the training process."
        )
        args.train_only = True

    validate_output_store_args(args)

    if args.offload:
        args.offload_train = True
        args.offload_rollout = True
    del args.offload

    assert not (
        args.debug_rollout_only and args.train_only
    ), "debug_rollout_only and train_only cannot be set at the same time, please set only one of them."

    if args.debug_rollout_only:
        if args.colocate and (not args.rollout_num_gpus):
            args.rollout_num_gpus = args.actor_num_gpus_per_node * args.actor_num_nodes
        else:
            args.actor_num_gpus_per_node = min(8, args.rollout_num_gpus)
            args.actor_num_nodes = args.rollout_num_gpus // args.actor_num_gpus_per_node
        args.colocate = False
        args.offload_train = args.offload_rollout = False

    from miles.backends.fsdp_utils.arguments import (
        validate_attention_output_cache_args,
        validate_expert_parallel_args,
        validate_hybrid_shard_args,
        validate_sp_args,
    )

    validate_sp_args(args)
    validate_hybrid_shard_args(args)
    validate_expert_parallel_args(args)
    validate_attention_output_cache_args(args, cfg_cls)

    # Offload defaults on under --colocate; an explicit --no-offload-* is kept.
    if args.colocate:
        if args.offload_train is None:
            args.offload_train = True
        if args.offload_rollout is None:
            args.offload_rollout = True
        if args.rollout_num_gpus != args.actor_num_gpus_per_node * args.actor_num_nodes:
            logger.info(
                f"rollout_num_gpus {args.rollout_num_gpus} != actor_num_gpus_per_node {args.actor_num_gpus_per_node} "
                f"* actor_num_nodes {args.actor_num_nodes}, overriding rollout_num_gpus to match actor_num_gpus_per_node * actor_num_nodes."
            )
            args.rollout_num_gpus = args.actor_num_gpus_per_node * args.actor_num_nodes

    if args.offload_train is None:
        args.offload_train = False
    if args.offload_rollout is None:
        args.offload_rollout = False
    validate_offload_rollout_drop_weights_args(args)

    if args.hps_num_workers <= 0:
        raise ValueError(f"--hps-num-workers must be positive, got {args.hps_num_workers}")
    if args.hps_batch_size <= 0:
        raise ValueError(f"--hps-batch-size must be positive, got {args.hps_batch_size}")
    if args.hps_num_gpus_per_worker < 0:
        raise ValueError(f"--hps-num-gpus-per-worker must be non-negative, got {args.hps_num_gpus_per_worker}")
    if args.hpsv3_num_workers <= 0:
        raise ValueError(f"--hpsv3-num-workers must be positive, got {args.hpsv3_num_workers}")
    if args.hpsv3_batch_size <= 0:
        raise ValueError(f"--hpsv3-batch-size must be positive, got {args.hpsv3_batch_size}")
    if args.hpsv3_num_gpus_per_worker < 0:
        raise ValueError(f"--hpsv3-num-gpus-per-worker must be non-negative, got {args.hpsv3_num_gpus_per_worker}")
    if args.hpsv3_num_frames is not None and args.hpsv3_num_frames <= 0:
        raise ValueError(f"--hpsv3-num-frames must be positive, got {args.hpsv3_num_frames}")
    if args.geneval_num_workers <= 0:
        raise ValueError(f"--geneval-num-workers must be positive, got {args.geneval_num_workers}")
    if args.geneval_batch_size <= 0:
        raise ValueError(f"--geneval-batch-size must be positive, got {args.geneval_batch_size}")
    if args.geneval_num_gpus_per_worker < 0:
        raise ValueError(f"--geneval-num-gpus-per-worker must be non-negative, got {args.geneval_num_gpus_per_worker}")
    if args.clap_num_workers <= 0:
        raise ValueError(f"--clap-num-workers must be positive, got {args.clap_num_workers}")
    if args.clap_batch_size <= 0:
        raise ValueError(f"--clap-batch-size must be positive, got {args.clap_batch_size}")
    if args.clap_num_gpus_per_worker < 0:
        raise ValueError(f"--clap-num-gpus-per-worker must be non-negative, got {args.clap_num_gpus_per_worker}")
    if args.clap_prompt_metadata_key is not None and not args.clap_prompt_metadata_key.strip():
        raise ValueError("--clap-prompt-metadata-key must be non-empty when set")
    if args.dover_num_workers <= 0:
        raise ValueError(f"--dover-num-workers must be positive, got {args.dover_num_workers}")
    if args.dover_batch_size <= 0:
        raise ValueError(f"--dover-batch-size must be positive, got {args.dover_batch_size}")
    if args.dover_num_gpus_per_worker < 0:
        raise ValueError(f"--dover-num-gpus-per-worker must be non-negative, got {args.dover_num_gpus_per_worker}")
    if args.audiobox_num_workers <= 0:
        raise ValueError(f"--audiobox-num-workers must be positive, got {args.audiobox_num_workers}")
    if args.audiobox_batch_size <= 0:
        raise ValueError(f"--audiobox-batch-size must be positive, got {args.audiobox_batch_size}")
    if args.audiobox_num_gpus_per_worker < 0:
        raise ValueError(
            f"--audiobox-num-gpus-per-worker must be non-negative, got {args.audiobox_num_gpus_per_worker}"
        )
    if args.videoalign_num_workers <= 0:
        raise ValueError(f"--videoalign-num-workers must be positive, got {args.videoalign_num_workers}")
    if args.videoalign_batch_size <= 0:
        raise ValueError(f"--videoalign-batch-size must be positive, got {args.videoalign_batch_size}")
    if args.videoalign_num_gpus_per_worker < 0:
        raise ValueError(
            f"--videoalign-num-gpus-per-worker must be non-negative, got {args.videoalign_num_gpus_per_worker}"
        )
    if args.desync_num_workers <= 0:
        raise ValueError(f"--desync-num-workers must be positive, got {args.desync_num_workers}")
    if args.desync_batch_size <= 0:
        raise ValueError(f"--desync-batch-size must be positive, got {args.desync_batch_size}")
    if args.desync_num_gpus_per_worker < 0:
        raise ValueError(f"--desync-num-gpus-per-worker must be non-negative, got {args.desync_num_gpus_per_worker}")
    if args.imagebind_num_workers <= 0:
        raise ValueError(f"--imagebind-num-workers must be positive, got {args.imagebind_num_workers}")
    if args.imagebind_batch_size <= 0:
        raise ValueError(f"--imagebind-batch-size must be positive, got {args.imagebind_batch_size}")
    if args.imagebind_num_gpus_per_worker < 0:
        raise ValueError(
            f"--imagebind-num-gpus-per-worker must be non-negative, got {args.imagebind_num_gpus_per_worker}"
        )

    colocated_reward_workers = {
        name: getattr(args, f"{name}_num_workers")
        for name in COLOCATED_RM_NAMES
        if getattr(args, f"{name}_reward_colocate")
    }
    if colocated_reward_workers:
        if not args.colocate:
            raise ValueError(
                f"{', '.join(f'--{name}-reward-colocate' for name in colocated_reward_workers)} requires --colocate."
            )
        if sum(colocated_reward_workers.values()) > args.rollout_num_gpus:
            raise ValueError(
                f"colocated reward workers ({sum(colocated_reward_workers.values())}) exceed rollout_num_gpus "
                f"({args.rollout_num_gpus}): the placement group has one reward slot per GPU."
            )
    if args.pickscore_reward_colocate and not (args.pickscore_model_path and args.pickscore_processor_path):
        raise ValueError(
            "--pickscore-reward-colocate builds the PickScore actors at startup; set --pickscore-model-path "
            "and --pickscore-processor-path."
        )
    if args.custom_rm_args is not None and args.custom_rm_path is None:
        raise ValueError("--custom-rm-args requires --custom-rm-path.")
    if args.rm_item_normalization == "group_zscore":
        if args.custom_rm_path is not None or args.custom_reward_post_process_path is not None:
            raise ValueError(
                "--rm-item-normalization group_zscore scales the --rm-type items, which --custom-rm-path and "
                "--custom-reward-post-process-path replace"
            )
        if args.n_samples_per_prompt < 2:
            raise ValueError("--rm-item-normalization group_zscore needs a prompt group of at least 2 samples")
        if args.reward_key is not None:
            raise ValueError(
                "--rm-item-normalization group_zscore builds each view's reward, which --reward-key replaces"
            )
        if args.custom_convert_samples_to_train_data_path is not None:
            raise ValueError(
                "--rm-item-normalization group_zscore applies in reward post-processing, which "
                "--custom-convert-samples-to-train-data-path skips"
            )

    resolve_api_rm_configs(args)

    if args.eval_function_path is None:
        args.eval_function_path = args.rollout_function_path

    # cps/ode log_probs drop Gaussian constants on both the engine and trainer sides.
    args.diffusion_log_prob_no_const = {
        stream_name: args.diffusion_log_prob_no_const or sde_type in ("cps", "ode")
        for stream_name, sde_type in args.diffusion_sde_type.items()
    }
    validate_train_sde_backend(args)

    # The train-side scorer must replicate the rollout dynamics; derive it from the same knob.
    scored_sde_types = {
        stream_name: sde_type for stream_name, sde_type in args.diffusion_sde_type.items() if sde_type != "ode"
    }
    if args.sde_step_backend_path is None:
        sde_step_backends = {
            "sde": "miles.backends.fsdp_utils.sde_step_backend.FlowSdeStepBackend",
            "cps": "miles.backends.fsdp_utils.sde_step_backend.CpsSdeStepBackend",
        }
        if not set(scored_sde_types.values()) <= set(sde_step_backends):
            raise ValueError(
                f"no train-side sde step backend for --diffusion-sde-type {args.diffusion_sde_type}; "
                f"implemented: {sorted(sde_step_backends)}; pass --sde-step-backend-path for a custom one"
            )
        args.sde_step_backend_path = {
            stream_name: sde_step_backends[sde_type] for stream_name, sde_type in scored_sde_types.items()
        }
    else:
        args.sde_step_backend_path = dict.fromkeys(scored_sde_types, args.sde_step_backend_path)

    def rollout_sde_kernel(stream_name: str) -> dict[str, Any]:
        return {
            "rollout_sde_type": args.diffusion_sde_type[stream_name],
            "rollout_noise_level": args.diffusion_noise_level[stream_name],
            "rollout_log_prob_no_const": args.diffusion_log_prob_no_const[stream_name],
        }

    # The request's top-level fields carry the primary stream's settings, which every extra stream inherits; only a
    # stream with other settings is sent its own, and the engine echoes the settings it applied to it.
    args.rollout_extra_stream_sde_args = {
        stream_name: rollout_sde_kernel(stream_name)
        for stream_name in args.forward_extra_streams
        if rollout_sde_kernel(stream_name) != rollout_sde_kernel(args.primary_stream)
    }

    if args.num_steps_per_rollout is not None:
        samples_per_rollout = args.rollout_batch_size * args.n_samples_per_prompt
        derived_gbs = samples_per_rollout // args.num_steps_per_rollout
        if args.global_batch_size is not None and args.global_batch_size != derived_gbs:
            raise ValueError(
                f"global_batch_size={args.global_batch_size} contradicts "
                f"rollout_batch_size×n_samples_per_prompt÷num_steps_per_rollout={derived_gbs}; "
                f"do not pass both."
            )
        args.global_batch_size = derived_gbs

    train_world_size = args.actor_num_gpus_per_node * args.actor_num_nodes
    dp_size = train_world_size // args.sequence_parallel_size
    if args.global_batch_size is not None:
        assert (
            args.global_batch_size % dp_size == 0
        ), f"global_batch_size {args.global_batch_size} is not divisible by dp_size {dp_size}"
    else:
        args.global_batch_size = dp_size

    # Derive num_steps_per_rollout from global_batch_size when not explicitly set.
    if args.num_steps_per_rollout is None:
        samples_per_rollout = args.rollout_batch_size * args.n_samples_per_prompt
        args.num_steps_per_rollout = max(1, samples_per_rollout // args.global_batch_size)

    validate_dmd2_args(args)
    validate_art_args(args)
    validate_teacher_from_lora_base_args(args)
    # after --load-debug-rollout-data has set train_only: such a run syncs no weights
    validate_native_lora_args(args)
    validate_frozen_params_in_forward_dtype_args(args)
    validate_shape_strategy(args, cfg_cls)

    if args.n_samples_per_prompt == 1:
        args.grpo_std_normalization = False
        logger.info("n_samples_per_prompt is set to 1, grpo_std_normalization will be set to False.")

    if args.over_sampling_batch_size is None:
        args.over_sampling_batch_size = args.rollout_batch_size

    assert args.over_sampling_batch_size >= args.rollout_batch_size, (
        f"over_sampling_batch_size {args.over_sampling_batch_size} should be greater than or equal to "
        f"rollout_batch_size {args.rollout_batch_size}"
    )

    if args.num_epoch is not None:
        if args.num_rollout is not None:
            logger.info("Both num_epoch and num_rollout are set, num_epoch will be ignored.")
        else:
            assert args.rollout_global_dataset, (
                "num_epoch is set, but rollout_global_dataset is not set, "
                "please remove --disable-rollout-global-dataset to use num_epoch"
            )
    else:
        # if num_epoch is not set, we should set num_rollout
        assert args.num_rollout is not None, (
            "num_epoch is not set, but num_rollout is not set, " "please set --num-rollout or --num-epoch"
        )

    if args.custom_config_path:
        with open(args.custom_config_path) as f:
            data = yaml.safe_load(f) or {}
        for k, v in data.items():
            if k in _STREAM_LIST_KEYS:
                raise ValueError(f"--custom-config-path sets {k}: a run's extra streams come from the model family")
            if hasattr(args, k):
                logger.info(f"Warning: Argument {k} is already set to {getattr(args, k)}, will override with {v}.")
            setattr(args, k, v)

    supports_stream_views = loss_supports_stream_views(args)
    if not supports_stream_views and (args.stream_mode is not None or args.stream_loss_weight is not None):
        raise ValueError(
            f"--stream-mode and --stream-loss-weight are not supported for --loss-type {args.loss_type!r}; "
            "only stream-view losses (such as --loss-type nft, art, or custom_loss with --custom-loss-function-path) "
            "consume them"
        )
    stream_mode = (
        args.stream_mode if supports_stream_views else ("flatten" if len(args.fsdp_supervised_streams) > 1 else None)
    )
    args.stream_views = build_stream_views(
        args.fsdp_supervised_streams,
        mode=stream_mode,
        raw_loss_weight=args.stream_loss_weight,
    )
    stream_view_names = tuple(view.name for view in args.stream_views)
    if args.stream_filter_policy is not None:
        if args.stream_filter_policy not in STREAM_FILTER_POLICIES:
            raise ValueError(
                f"Unknown --stream-filter-policy {args.stream_filter_policy!r}; expected one of {STREAM_FILTER_POLICIES}"
            )
        if args.dynamic_sampling_filter_path is None:
            raise ValueError("--stream-filter-policy requires --dynamic-sampling-filter-path")
        if len(stream_view_names) == 1:
            raise ValueError(
                f"--stream-filter-policy {args.stream_filter_policy!r} requires multiple stream views "
                f"(--stream-mode separate); active views: {list(stream_view_names)}"
            )
        if args.stream_filter_policy == "primary" and args.primary_stream not in stream_view_names:
            raise ValueError(
                f"--stream-filter-policy 'primary' requires primary stream {args.primary_stream!r} among active "
                f"stream views {list(stream_view_names)}"
            )
    else:
        args.stream_filter_policy = "any"
    args.reward_weights_by_stream_view = resolve_reward_weights_by_stream_view(args, stream_view_names)
    validate_trainer_rollout_args(args, cfg_cls)
