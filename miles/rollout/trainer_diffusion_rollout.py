"""Rollout producer that runs SGLang 0-step encode + FSDP trainer denoising (+ optional VAE decode) + RM.

Outputs standard ``Sample`` objects with the exact same fields as
``sglang_diffusion_rollout.py``, keeping ``rm_hub``, ``filter_hub``,
``data_conversion_hub``, and ``loss_hub`` completely untouched.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from argparse import Namespace
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import ray
import torch
from tqdm import tqdm

from miles.backends.fsdp_utils.trainer_rollout import (
    TrainerRolloutResult,
    TrainerRolloutTask,
    shard_trainer_rollout_tasks,
)
from miles.dashboard import hooks
from miles.rollout.base_types import RolloutFnEvalOutput, RolloutFnTrainOutput
from miles.rollout.filter_hub.base_types import MetricGatherer, call_dynamic_filter
from miles.rollout.rm_hub import (
    COLOCATED_RM_NAMES,
    batched_async_rm,
    parse_reward_weights,
    parse_rm_type_by_stream_view,
    requires_decoded_media,
    rm_may_require_audio,
)
from miles.rollout.sglang_diffusion_rollout import (
    EVAL_PROMPT_DATASET,
    GenerateState,
    apply_shape_strategy,
    build_rollout_generate_payload,
    build_rollout_sampling_params,
    check_generated_num_frames,
    label_generated_video_fps,
    release_eval_sample_media,
    release_generated_outputs,
)
from miles.utils.async_utils import run
from miles.utils.diffusion_data import Dataset as DiffusionDataset
from miles.utils.hash_utils import stable_hash
from miles.utils.http_utils import post
from miles.utils.misc import load_function
from miles.utils.output_store import record_dropped_samples, store_refs_of
from miles.utils.ray_utils import Box
from miles.utils.tracking_utils import logs_rollout_media
from miles.utils.trainer_config import compute_trainer_configs
from miles.utils.types import Sample

__all__ = ["TrainerRolloutRuntime", "generate_rollout", "set_trainer_rollout_runtime"]

logger = logging.getLogger(__name__)


@dataclass
class TrainerRolloutRuntime:
    """Process-local handles installed by RolloutManager for trainer-side denoising."""

    actors: list[Any]
    dp_size: int
    sp_size: int
    offload_engines: Callable[[], Any]
    onload_engines: Callable[[], Any]


_RUNTIME: TrainerRolloutRuntime | None = None


def set_trainer_rollout_runtime(runtime: TrainerRolloutRuntime) -> None:
    """Bind the FSDP actor handles and engine sleep/wake hooks inside the RolloutManager process."""
    global _RUNTIME
    _RUNTIME = runtime


def _require_runtime() -> TrainerRolloutRuntime:
    if _RUNTIME is None or not _RUNTIME.actors:
        raise RuntimeError(
            "Trainer rollout runtime was not initialized on RolloutManager; "
            "ensure create_training_models registers actor handles before generate/eval"
        )
    return _RUNTIME


def _sample_rm_names(args: Namespace, sample: Sample | None) -> set[str]:
    metadata = sample.metadata if sample is not None and isinstance(sample.metadata, dict) else {}
    override = (metadata.get("rm_type") or "").strip()
    weights_by_view = getattr(args, "reward_weights_by_stream_view", None)
    if override:
        if weights_by_view:
            weights_by_view = parse_rm_type_by_stream_view(override, tuple(weights_by_view))
            return {rm for weights in weights_by_view.values() for rm in weights}
        return set(parse_reward_weights(override))
    if weights_by_view is not None:
        return {rm for weights in weights_by_view.values() for rm in weights}
    raw = (args.rm_type or "").strip()
    return set(parse_reward_weights(raw)) if raw else set()


def _needs_decoded_media(args: Namespace, *, evaluation: bool, samples: list[Sample] | None = None) -> bool:
    if evaluation or args.custom_rm_path is not None:
        return True
    if samples:
        return any(bool(_sample_rm_names(args, sample) - {"none"}) for sample in samples)
    if getattr(args, "reward_weights_by_stream_view", None) is not None:
        return requires_decoded_media(args)
    return bool(_sample_rm_names(args, None) - {"none"}) or not (args.rm_type or "").strip()


def _needs_decoded_audio(
    args: Namespace,
    *,
    evaluation: bool,
    decode_media: bool,
    log_media: bool,
    sample: Sample | None = None,
) -> bool:
    if not decode_media or "audio" not in args.forward_extra_streams:
        return False
    if evaluation or args.custom_rm_path is not None or log_media:
        return True
    return any(rm_may_require_audio(rm) for rm in _sample_rm_names(args, sample))


def _has_colocated_rm(args: Namespace) -> bool:
    return any(getattr(args, f"{name}_reward_colocate", False) for name in COLOCATED_RM_NAMES)


def _build_encode_only_sampling_params(args: Namespace, *, evaluation: bool) -> dict[str, Any]:
    """Build SGLang /rollout/generate static fields for 0-step encode (noise + conditioning + uncut schedule)."""
    # Always start from rollout=True so SGLang emits initial noise, denoising_env, and uncut schedule even for eval.
    params = build_rollout_sampling_params(args, evaluation=False)
    if evaluation and args.diffusion_eval_num_steps is not None:
        params["num_inference_steps"] = int(args.diffusion_eval_num_steps)
    params.update(
        {
            "rollout": True,
            "rollout_sde_type": "ode",
            "rollout_log_prob_no_const": True,
            "rollout_debug_mode": False,
            "rollout_return_denoising_env": True,
            "rollout_return_dit_trajectory": True,
            "rollout_return_generated_output": False,
            "rollout_return_step_indices": [0],
            "rollout_stop_step_index": -1,
        }
    )
    if args.forward_extra_streams:
        params["rollout_extra_streams"] = list(args.forward_extra_streams)
        params["rollout_extra_stream_sde_args"] = {
            stream: {"rollout_sde_type": "ode", "rollout_log_prob_no_const": True}
            for stream in args.forward_extra_streams
        }
    else:
        params.pop("rollout_extra_stream_sde_args", None)
    return params


async def _encode_microgroup_via_sglang(
    args: Namespace,
    microgroup: list[Sample],
    encode_sampling_params: dict[str, Any],
    *,
    evaluation: bool,
) -> tuple[list[Sample], list[int] | None, list[int] | None, int | None]:
    """Run SGLang 0-step encode for one microgroup and return the trainer's step-strategy controls."""
    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/rollout/generate"

    if not evaluation and state.step_strategy_fn is not None:
        sde_indices, return_indices, stop_index = state.step_strategy_fn(
            args,
            microgroup[0],
            int(encode_sampling_params["num_inference_steps"]),
            int(encode_sampling_params["seed"]),
        )
        if args.rollout_return_full_trajectory:
            return_indices = None
    else:
        sde_indices, return_indices, stop_index = None, None, None

    req_params = encode_sampling_params.copy()
    if state.train_pipeline_config_cls is not None:
        sample_params = state.train_pipeline_config_cls.rollout_sample_params(args, microgroup[0])
        if sample_params:
            req_params["extra_sampling_params"] = {
                **req_params.get("extra_sampling_params", {}),
                **sample_params,
            }

    payload = build_rollout_generate_payload(req_params, microgroup[0].prompt, num_outputs_per_prompt=len(microgroup))

    st = hooks.StageTimer()
    async with state.semaphore:
        with state.dp_rank_context() as _:
            if args.rollout_fetch_in_parser:
                with st.stage("generate"):
                    router_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
                    i = state.next_parser_idx()
                    queued = state.parser_inflight[i]
                    state.parser_inflight[i] += 1
                    parser, pending = state.response_parsers[i], microgroup
                    try:
                        microgroup = await asyncio.to_thread(
                            lambda: ray.get(parser.fetch_and_apply.remote(pending, router_url, payload))
                        )
                    finally:
                        state.parser_inflight[i] -= 1
            else:
                with st.stage("generate"):
                    raw = await post(url, payload, raw=True)
                with st.stage("deserialize"):
                    i = state.next_parser_idx()
                    queued = state.parser_inflight[i]
                    state.parser_inflight[i] += 1
                    parser, pending = state.response_parsers[i], microgroup
                    try:
                        microgroup = await asyncio.to_thread(lambda: ray.get(parser.apply_raw.remote(pending, raw)))
                    finally:
                        state.parser_inflight[i] -= 1

    for idx, sample in enumerate(microgroup):
        sample.parser_max_queue_depth = float(queued)
        sample.seed = int(encode_sampling_params["seed"]) + idx
        if sde_indices is not None:
            md = sample.train_metadata or {}
            md["sde_step_indices"] = list(sde_indices)
            sample.train_metadata = md
    st.attach(microgroup)
    return microgroup, sde_indices, return_indices, stop_index


async def _encode_group_via_sglang(
    args: Namespace,
    group: list[Sample],
    base_encode_params: dict[str, Any],
    *,
    evaluation: bool,
) -> tuple[list[Sample], list[tuple[Sample, list[int] | None, list[int] | None, int | None]]]:
    state = GenerateState(args)
    group_params = base_encode_params.copy()

    if evaluation:
        # Eval samples already carry their own per-sample seed in metadata or index; assign deterministic seeds.
        seed_base = int(args.rollout_seed)
    else:
        n_per_prompt = args.n_samples_per_prompt
        group_index = int(group[0].group_index or 0)
        seed_base = (args.rollout_seed + group_index * n_per_prompt) % (2**31)
        if state.shape_strategy_fn is not None:
            apply_shape_strategy(
                args,
                group,
                group_params,
                shape_strategy_fn=state.shape_strategy_fn,
                train_pipeline_config_cls=state.train_pipeline_config_cls,
                seed=stable_hash("resolution", seed_base),
            )

    coros = []
    for idx in range(0, len(group), args.rollout_microgroup_size):
        microgroup = group[idx : min(idx + args.rollout_microgroup_size, len(group))]
        cur_params = group_params.copy()
        if evaluation and microgroup[0].seed is not None:
            cur_params["seed"] = int(microgroup[0].seed)
        else:
            cur_params["seed"] = seed_base + idx
        coros.append(_encode_microgroup_via_sglang(args, microgroup, cur_params, evaluation=evaluation))

    encoded_microgroups = await asyncio.gather(*coros)
    flat_group: list[Sample] = []
    controls: list[tuple[Sample, list[int] | None, list[int] | None, int | None]] = []
    for mg, sde_indices, return_indices, stop_index in encoded_microgroups:
        flat_group.extend(mg)
        for sample in mg:
            controls.append((sample, sde_indices, return_indices, stop_index))
    return flat_group, controls


def _extract_stream_initial_state(
    sample: Sample,
    args: Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Extract initial x0, uncut_sigmas, and uncut_timesteps keyed by modality stream name."""
    primary_stream = args.primary_stream
    if sample.dit_trajectory is None or sample.dit_trajectory.latents is None:
        raise ValueError(f"0-step encode response for sample {sample.index} is missing dit_trajectory.latents")
    if sample.dit_trajectory.uncut_sigmas is None or sample.dit_trajectory.uncut_timesteps is None:
        raise ValueError(
            f"0-step encode response for sample {sample.index} is missing uncut_sigmas/uncut_timesteps; "
            "upgrade sglang-miles to a build supporting rollout_stop_step_index=-1 schedule export"
        )

    def _first_latent(latents: Any) -> Any:
        # Inline path yields a [1, ...] tensor; output_store path yields a 1-element list[StoredTensor].
        return latents[0]

    initial_latents = {primary_stream: _first_latent(sample.dit_trajectory.latents)}
    uncut_sigmas = {primary_stream: sample.dit_trajectory.uncut_sigmas}
    uncut_timesteps = {primary_stream: sample.dit_trajectory.uncut_timesteps}

    for stream_name in args.forward_extra_streams:
        extra = sample.extra_streams.get(stream_name)
        if extra is None or extra.dit_trajectory is None or extra.dit_trajectory.latents is None:
            raise ValueError(
                f"0-step encode response for sample {sample.index} is missing extra stream {stream_name!r}"
            )
        if extra.dit_trajectory.uncut_sigmas is None or extra.dit_trajectory.uncut_timesteps is None:
            raise ValueError(
                f"0-step encode response for sample {sample.index} extra stream {stream_name!r} "
                "is missing uncut_sigmas/uncut_timesteps"
            )
        initial_latents[stream_name] = _first_latent(extra.dit_trajectory.latents)
        uncut_sigmas[stream_name] = extra.dit_trajectory.uncut_sigmas
        uncut_timesteps[stream_name] = extra.dit_trajectory.uncut_timesteps

    return initial_latents, uncut_sigmas, uncut_timesteps


def _apply_trainer_result_to_sample(
    sample: Sample,
    result: TrainerRolloutResult,
    args: Namespace,
) -> None:
    """Write trainer-denoised trajectory and optional decoded media back onto ``sample``."""
    primary_stream = args.primary_stream
    if primary_stream in result.streams:
        primary_data = result.streams[primary_stream]
        sample.dit_trajectory = primary_data.dit_trajectory
        sample.rollout_log_probs = primary_data.rollout_log_probs
        sample.rollout_debug_tensors = primary_data.rollout_debug_tensors
    else:
        # Eval mode does not return trajectory tensors.
        sample.dit_trajectory = None
        sample.rollout_log_probs = None
        sample.rollout_debug_tensors = None

    sample.extra_streams = {
        stream_name: stream_data
        for stream_name, stream_data in result.streams.items()
        if stream_name != primary_stream
    }
    sample.generated_output = result.generated_output
    sample.generated_audio = result.generated_audio
    sample.audio_sample_rate = result.audio_sample_rate
    sample.inference_time_s = float(result.denoise_time_s + result.decode_time_s)


def _task_cost_fn(args: Namespace, train_pipeline_config_cls: type | None) -> Callable[[TrainerRolloutTask], float]:
    from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
    from miles.backends.fsdp_utils.trainer_rollout import task_num_denoise_steps

    has_seq_len = (
        train_pipeline_config_cls is not None
        and train_pipeline_config_cls.train_sequence_length.__func__
        is not TrainPipelineConfig.train_sequence_length.__func__
        and not args.use_output_store
    )

    def _cost(task: TrainerRolloutTask) -> float:
        steps = float(task_num_denoise_steps(task, args.primary_stream))
        if has_seq_len and task.denoising_env.pos_cond_kwargs is not None:
            return steps * float(train_pipeline_config_cls.train_sequence_length(task.denoising_env.pos_cond_kwargs))
        return steps

    return _cost


def _dispatch_trainer_denoise(
    args: Namespace,
    controls: list[tuple[Sample, list[int] | None, list[int] | None, int | None]],
    *,
    evaluation: bool,
    decode_media: bool,
    audio_log_budget: int,
    offload_after: bool,
    train_pipeline_config_cls: type | None,
) -> None:
    if not controls:
        return
    runtime = _require_runtime()
    sample_by_index: dict[int, Sample] = {}
    tasks: list[TrainerRolloutTask] = []
    remaining_audio_log_budget = max(0, int(audio_log_budget))
    for sample, sde_indices, return_indices, stop_index in controls:
        assert sample.index is not None
        assert sample.denoising_env is not None, f"sample {sample.index} missing denoising_env"
        initial_latents, uncut_sigmas, uncut_timesteps = _extract_stream_initial_state(sample, args)
        sample_by_index[sample.index] = sample
        sample_decode_audio = _needs_decoded_audio(
            args,
            evaluation=evaluation,
            decode_media=decode_media,
            log_media=remaining_audio_log_budget > 0,
            sample=sample,
        )
        if remaining_audio_log_budget > 0 and decode_media:
            remaining_audio_log_budget -= 1
        tasks.append(
            TrainerRolloutTask(
                sample_index=sample.index,
                seed=int(sample.seed or 0),
                initial_latents=initial_latents,
                uncut_sigmas=uncut_sigmas,
                uncut_timesteps=uncut_timesteps,
                denoising_env=sample.denoising_env,
                sde_step_indices=sde_indices,
                return_step_indices=return_indices,
                stop_step_index=stop_index,
                evaluation=evaluation,
                decode_media=decode_media,
                decode_audio=sample_decode_audio,
                height=sample.height if sample.height is not None else args.diffusion_height,
                width=sample.width if sample.width is not None else args.diffusion_width,
                num_frames=sample.num_frames if sample.num_frames is not None else args.diffusion_output_num_frames,
            )
        )

    dp_shards = shard_trainer_rollout_tasks(
        tasks,
        dp_size=runtime.dp_size,
        primary_stream=args.primary_stream,
        cost_fn=_task_cost_fn(args, train_pipeline_config_cls),
    )
    # Put shards once in Plasma so every rank in an SP group reads its DP shard without redundant copies.
    # Box prevents Ray from auto-dereferencing fallback_ref on ranks whose local_tasks is non-empty.
    shard_refs = [ray.put(shard) for shard in dp_shards]
    fallback_box = Box(ray.put(tasks[0]) if tasks else ray.put(None))

    raw_outputs = ray.get(
        [
            actor.rollout_denoise.remote(
                shard_refs,
                fallback_box,
                offload_after=offload_after,
            )
            for actor in runtime.actors
        ]
    )

    received = 0
    for rank_results in raw_outputs:
        if rank_results is None:
            continue
        for result in rank_results:
            _apply_trainer_result_to_sample(sample_by_index[result.sample_index], result, args)
            received += 1
    if received != len(tasks):
        raise RuntimeError(f"Trainer rollout returned {received} results for {len(tasks)} tasks")


def _release_inline_generated_outputs(args: Namespace, state: GenerateState, samples: list[Sample]) -> None:
    """Drop inline CPU media tensors after RM scoring except the first ``media_outputs_left`` kept for logging."""
    if args.save_debug_rollout_data is not None:
        return
    for sample in samples:
        if not isinstance(sample.generated_output, torch.Tensor) and not isinstance(
            sample.generated_audio, torch.Tensor
        ):
            continue
        if state.media_outputs_left > 0:
            state.media_outputs_left -= 1
            continue
        sample.generated_output = None
        sample.generated_audio = None


async def _score_groups(
    args: Namespace,
    state: GenerateState,
    groups: list[list[Sample]],
    *,
    evaluation: bool,
) -> None:
    """Run rm_hub on denoised groups (preserving microgroup vs group_rm semantics) and release media."""
    for group in groups:
        check_generated_num_frames(group, state.train_pipeline_config_cls)
        label_generated_video_fps(group, args.video_fps, state.train_pipeline_config_cls)
        if args.group_rm and not evaluation:
            rewards = await batched_async_rm(args, group)
            for sample, reward in zip(group, rewards, strict=True):
                sample.reward = reward
                hooks.record_trajectory(sample)
            await release_generated_outputs(state, group)
            _release_inline_generated_outputs(args, state, group)
        else:
            st = hooks.StageTimer()
            with st.stage("reward"):
                rewards = await batched_async_rm(args, group)
            st.attach(group)
            for sample, reward in zip(group, rewards, strict=True):
                sample.reward = reward
                hooks.record_trajectory(sample)
            if evaluation:
                for sample in group:
                    release_eval_sample_media(args, sample)
            else:
                await release_generated_outputs(state, group)
                _release_inline_generated_outputs(args, state, group)


async def generate_rollout_async(
    args: Namespace,
    rollout_id: int,
    data_source: Callable[[int], list[list[Sample]]],
) -> RolloutFnTrainOutput:
    """Round-level lockstep trainer rollout: Encode (SGLang 0-step) -> Trainer Denoise (+ Decode) -> RM -> Filter."""
    assert args.rollout_global_dataset
    runtime = _require_runtime()
    state = GenerateState(args)
    state.media_outputs_left = args.wandb_log_num_images if logs_rollout_media(args, rollout_id) else 0

    dynamic_filter = (
        load_function(args.dynamic_sampling_filter_path) if args.dynamic_sampling_filter_path is not None else None
    )
    metric_gatherer = MetricGatherer()
    target_data_size = args.rollout_batch_size
    assert (
        args.over_sampling_batch_size == args.rollout_batch_size
    ), "Now we don't support over sampling, please set --over_sampling_batch_size equal to --rollout_batch_size"

    encode_params = _build_encode_only_sampling_params(args, evaluation=False)
    has_multiple_train_groups = len(compute_trainer_configs(args)) > 1
    base_offload_trainer = dynamic_filter is not None or _has_colocated_rm(args) or has_multiple_train_groups

    kept_groups: list[list[Sample]] = []
    do_print = True
    pbar = tqdm(total=target_data_size * args.n_samples_per_prompt, desc="Trainer rollout generation")

    while len(kept_groups) < target_data_size:
        needed_groups = target_data_size - len(kept_groups)
        raw_groups = data_source(needed_groups)

        # Stage 1: SGLang 0-step encode (text / reference conditioning + initial noise + uncut schedule).
        if args.offload_rollout:
            runtime.onload_engines()
        encoded_pairs = await asyncio.gather(
            *[_encode_group_via_sglang(args, group, encode_params, evaluation=False) for group in raw_groups]
        )
        round_groups = [pair[0] for pair in encoded_pairs]
        round_controls = [ctrl for pair in encoded_pairs for ctrl in pair[1]]
        round_samples = [ctrl[0] for ctrl in round_controls]
        decode_media = _needs_decoded_media(args, evaluation=False, samples=round_samples)
        # Sleep DiT before waking VAE so peak GPU memory stays max(DiT, VAE) rather than DiT + VAE.
        must_offload_trainer = base_offload_trainer or decode_media

        # Free SGLang GPU memory before waking FSDP actor weights under --colocate.
        if args.offload_rollout:
            runtime.offload_engines()

        # Stage 2: FSDP trainer lockstep denoise (+ optional VAE decode).
        await asyncio.to_thread(
            _dispatch_trainer_denoise,
            args,
            round_controls,
            evaluation=False,
            decode_media=decode_media,
            audio_log_budget=state.media_outputs_left,
            offload_after=must_offload_trainer,
            train_pipeline_config_cls=state.train_pipeline_config_cls,
        )

        # Stage 3: Reward model (unchanged rm_hub) + dynamic filter.
        await _score_groups(args, state, round_groups, evaluation=False)

        for group in round_groups:
            if do_print:
                sample = group[0]
                logger.info(
                    "First trainer rollout sample prompt: %s, reward: %s",
                    [str(sample.prompt)],
                    sample.reward,
                )
                do_print = False
            assert len(group) == args.n_samples_per_prompt
            dynamic_filter_output = call_dynamic_filter(dynamic_filter, args, group)
            if not dynamic_filter_output.keep:
                metric_gatherer.on_dynamic_filter_drop(reason=dynamic_filter_output.reason)
                record_dropped_samples(group)
                continue
            if len(kept_groups) < target_data_size:
                kept_groups.append(group)
                pbar.update(args.n_samples_per_prompt)
            else:
                record_dropped_samples(group)

    pbar.close()
    assert len(kept_groups) == target_data_size, f"Got {len(kept_groups)} groups, expected {target_data_size}"
    kept_groups = sorted(kept_groups, key=lambda group: group[0].index)
    state.reset()
    if args.rollout_sample_filter_path is not None:
        filter_func = load_function(args.rollout_sample_filter_path)
        filter_func(args, kept_groups)

    return RolloutFnTrainOutput(samples=kept_groups, metrics=metric_gatherer.collect())


async def eval_rollout_async(args: Namespace, rollout_id: int) -> RolloutFnEvalOutput:
    """Online evaluation routed through SGLang 0-step encode + FSDP trainer ODE denoise + decode + RM."""
    assert not args.group_rm, "Group RM is not supported for eval rollout"
    runtime = _require_runtime()
    state = GenerateState(args)
    encode_params = _build_encode_only_sampling_params(args, evaluation=True)

    results: dict[str, dict[str, list[Any]]] = {}
    for dataset_config in args.eval_datasets:
        cache_key = dataset_config.cache_key + (args.hf_checkpoint,)
        if cache_key not in EVAL_PROMPT_DATASET:
            EVAL_PROMPT_DATASET[cache_key] = DiffusionDataset(
                path=dataset_config.path,
                prompt_key=dataset_config.input_key,
                metadata_key=dataset_config.metadata_key,
            )
        dataset = EVAL_PROMPT_DATASET[cache_key]

        eval_groups: list[list[Sample]] = []
        sample_index = 0
        for prompt_sample in dataset.samples:
            for j in range(dataset_config.n_samples_per_eval_prompt):
                sample = copy.deepcopy(prompt_sample)
                sample.index = sample_index
                sample.seed = int(args.rollout_seed) + j
                sample_index += 1
                sample.metadata = dataset_config.inject_metadata(sample.metadata)
                eval_groups.append([sample])

        if not eval_groups:
            results[dataset_config.name] = {"rewards": [], "samples": []}
            continue

        if args.offload_rollout:
            runtime.onload_engines()
        encoded_pairs = await asyncio.gather(
            *[_encode_group_via_sglang(args, group, encode_params, evaluation=True) for group in eval_groups]
        )
        round_groups = [pair[0] for pair in encoded_pairs]
        round_controls = [ctrl for pair in encoded_pairs for ctrl in pair[1]]

        if args.offload_rollout:
            runtime.offload_engines()

        try:
            await asyncio.to_thread(
                _dispatch_trainer_denoise,
                args,
                round_controls,
                evaluation=True,
                decode_media=True,
                audio_log_budget=len(round_controls),
                offload_after=True,
                train_pipeline_config_cls=state.train_pipeline_config_cls,
            )
        finally:
            # Eval samples are never sent to train(); always release any 0-step encode output-store refs.
            if args.use_output_store and state.output_store is not None:
                eval_store_refs = list(store_refs_of(round_groups).values())
                if eval_store_refs:
                    await asyncio.to_thread(state.output_store.delete_many, eval_store_refs)
            for group in round_groups:
                for sample in group:
                    sample.denoising_env = None
                    sample.rollout_store_ref = None

        await _score_groups(args, state, round_groups, evaluation=True)
        samples = sorted((group[0] for group in round_groups), key=lambda s: s.index)
        reward_key = args.eval_reward_key
        results[dataset_config.name] = {
            "rewards": [s.reward if not reward_key else s.reward[reward_key] for s in samples],
            "samples": samples,
        }

    state.reset()
    return RolloutFnEvalOutput(data=results)


def generate_rollout(
    args: Namespace,
    rollout_id: int,
    data_source: Any,
    evaluation: bool = False,
) -> RolloutFnTrainOutput | RolloutFnEvalOutput:
    assert args.rollout_global_dataset
    if evaluation:
        return run(eval_rollout_async(args, rollout_id))
    return run(generate_rollout_async(args, rollout_id, data_source.get_samples))
