import asyncio
import copy
import inspect
import logging
import operator
from argparse import Namespace
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any, ClassVar

import msgspec
import numpy as np
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from tqdm import tqdm

from miles.dashboard import hooks
from miles.rollout.base_types import RolloutFnEvalOutput, RolloutFnTrainOutput
from miles.rollout.filter_hub.base_types import MetricGatherer, call_dynamic_filter
from miles.rollout.shape_strategy_hub import RolloutShape
from miles.utils.arguments import uses_trainer_rollout
from miles.utils.async_utils import run
from miles.utils.diffusion_data import Dataset as DiffusionDataset
from miles.utils.diffusion_rollout_response import (
    RolloutImageResponseParserActor,
    generated_output_num_frames,
    read_generated_outputs,
)
from miles.utils.eval_config import EvalDatasetConfig
from miles.utils.hash_utils import stable_hash
from miles.utils.http_utils import post
from miles.utils.misc import SingletonMeta, load_function
from miles.utils.output_store import StoredTensor, StoredTensorReader, connect_output_store, record_dropped_samples
from miles.utils.tracking_utils import logs_rollout_media
from miles.utils.types import Sample

from .rm_hub import batched_async_rm, requires_decoded_media

__all__ = ["generate_rollout"]

logger = logging.getLogger(__name__)


def build_rollout_sampling_params(
    args: Namespace, *, extra_sampling_params: dict[str, Any] | None = None, evaluation: bool = False
) -> dict[str, Any]:
    """Build static fields in JSON body for ``POST /rollout/generate`` (``RolloutImageRequest``)."""
    neg = args.diffusion_negative_prompt
    eval_steps = args.diffusion_eval_num_steps
    num_steps = eval_steps if evaluation and eval_steps is not None else args.diffusion_num_steps

    sampling_params: dict[str, Any] = {
        "generator_device": args.diffusion_generator_device,
        "width": args.diffusion_width,
        "height": args.diffusion_height,
        "num_inference_steps": num_steps,
        "guidance_scale": args.diffusion_guidance_scale,
        "true_cfg_scale": args.diffusion_true_cfg_scale,
        "rollout_video_dtype": args.rollout_video_dtype,
    }

    if neg is not None:
        sampling_params["negative_prompt"] = neg

    if evaluation:
        sampling_params["rollout"] = False
    else:
        sampling_params.update(
            {
                "rollout": True,
                "rollout_sde_type": args.diffusion_sde_type[args.primary_stream],
                "rollout_noise_level": args.diffusion_noise_level[args.primary_stream],
                "rollout_log_prob_no_const": args.diffusion_log_prob_no_const[args.primary_stream],
                "rollout_debug_mode": args.diffusion_debug_mode,
                "rollout_return_denoising_env": True,
                "rollout_return_dit_trajectory": True,
            }
        )
        if args.forward_extra_streams:
            sampling_params["rollout_extra_streams"] = args.forward_extra_streams
        if args.rollout_extra_stream_sde_args:
            sampling_params["rollout_extra_stream_sde_args"] = args.rollout_extra_stream_sde_args
        if args.use_output_store:
            sampling_params["rollout_return_outputs_via_store"] = True
        if not requires_decoded_media(args):
            # No reward reads the decoded media, so the engine skips the VAE decode of training rollouts.
            sampling_params["rollout_return_generated_output"] = False

    if args.diffusion_output_num_frames is not None:
        sampling_params["num_frames"] = int(args.diffusion_output_num_frames)

    if args.video_fps is not None:
        sampling_params["fps"] = args.video_fps

    extra_sampling_params = dict(extra_sampling_params or {})
    extra_sampling_params["quality"] = args.diffusion_quality
    if args.diffusion_guidance_scale_2 is not None:
        extra_sampling_params["guidance_scale_2"] = float(args.diffusion_guidance_scale_2)

    if args.train_pipeline_config_path:
        load_function(args.train_pipeline_config_path).apply_rollout_sampling_params(
            args, sampling_params, extra_sampling_params
        )

    if extra_sampling_params:
        sampling_params["extra_sampling_params"] = extra_sampling_params

    return sampling_params


def build_rollout_generate_payload(
    sampling_params: dict[str, Any],
    prompt: str,
    *,
    num_outputs_per_prompt: int = 1,
) -> dict[str, Any]:
    """Build full JSON payload for ``POST /rollout/generate`` (``RolloutImageRequest``)."""
    sampling_params["prompt"] = prompt
    sampling_params["num_outputs_per_prompt"] = num_outputs_per_prompt
    return sampling_params


class GenerateState(metaclass=SingletonMeta):
    """Global state for sglang-diffusion image rollout."""

    _trainer_rollout_runtime: ClassVar[Any] = None

    @classmethod
    def set_trainer_rollout_runtime(cls, runtime: Any) -> None:
        """Bind FSDP actor handles and engine sleep/wake hooks inside the RolloutManager process."""
        cls._trainer_rollout_runtime = runtime

    @classmethod
    def require_trainer_rollout_runtime(cls) -> Any:
        runtime = cls._trainer_rollout_runtime
        if runtime is None or not runtime.actors:
            raise RuntimeError(
                "Trainer rollout runtime was not initialized on RolloutManager; "
                "ensure create_training_models registers actor handles before generate/eval"
            )
        return runtime

    def __init__(self, args: Namespace) -> None:
        self.args = args

        self.semaphore = asyncio.Semaphore(
            args.sglang_server_concurrency * args.rollout_num_gpus // args.rollout_num_gpus_per_engine
        )
        self.sampling_params = build_rollout_sampling_params(args)
        self.step_strategy_fn = (
            load_function(args.diffusion_step_strategy_path) if args.diffusion_step_strategy_path else None
        )
        self.shape_strategy_fn = (
            load_function(args.diffusion_shape_strategy_path) if args.diffusion_shape_strategy_path else None
        )
        self.train_pipeline_config_cls = (
            load_function(args.train_pipeline_config_path) if args.train_pipeline_config_path else None
        )
        self.dp_counts = [0] * args.sglang_dp_size
        self.dp_rank = 0
        self.node_id = ray.get_runtime_context().get_node_id()
        self.response_parsers = [
            RolloutImageResponseParserActor.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=self.node_id, soft=False)
            ).remote()
            for _ in range(args.rollout_parser_num_workers)
        ]
        self._parser_rr = 0
        self.parser_inflight = [0] * args.rollout_parser_num_workers
        self.output_store = connect_output_store(args) if args.use_output_store else None
        self.output_reader = StoredTensorReader(self.output_store) if args.use_output_store else None
        # outputs of the running rollout still to keep for its media logging
        self.media_outputs_left = 0

        self.reset()

    def next_parser_idx(self) -> int:
        i = self._parser_rr % len(self.response_parsers)
        self._parser_rr += 1
        return i

    @contextmanager
    def dp_rank_context(self):
        candidates = [i for i, count in enumerate(self.dp_counts) if count == min(self.dp_counts)]
        dp_rank = int(np.random.choice(candidates))
        self.dp_counts[dp_rank] += 1
        self.dp_rank = dp_rank
        try:
            yield dp_rank
        finally:
            self.dp_counts[dp_rank] -= 1
            assert self.dp_counts[dp_rank] >= 0

    def reset(self) -> None:
        self.remaining_batch_size = 0
        self.pendings = set()
        self.aborted = False

    def submit_generate_tasks(self, samples: list[list[Sample]]) -> None:
        for group in samples:
            self.pendings.add(
                asyncio.create_task(
                    generate_and_rm_group(
                        self.args,
                        group,
                        sampling_params=self.sampling_params.copy(),
                        evaluation=False,
                    )
                )
            )
        self.remaining_batch_size += len(samples)


def check_extra_stream_sde_args(args: Namespace, samples: list[Sample]) -> None:
    """Reject a response whose extra stream was not rolled out with the settings the request gave it.

    An engine without per-stream settings ignores the request field and echoes nothing; Flow-GRPO would score the
    stream with settings the engine never used. Only this module's generate function runs the check: a custom one,
    like a replayed dump, does not.
    """
    for sample in samples:
        for stream_name, sde_args in args.rollout_extra_stream_sde_args.items():
            # A stream the engine did not roll out at all is the Flow-GRPO converter's error to report.
            if stream_name not in sample.extra_streams:
                continue
            echoed = sample.extra_streams[stream_name].rollout_sde_kernel
            # An ode stream steps without noise, so the engine may report any noise level for it.
            compared = [
                key for key in sde_args if key != "rollout_noise_level" or sde_args["rollout_sde_type"] != "ode"
            ]
            if echoed is None or any(echoed.get(key) != sde_args[key] for key in compared):
                raise ValueError(
                    f"stream {stream_name!r} was rolled out with {echoed}, not {sde_args} "
                    f"(sample_index={sample.index}); the engine must apply and echo rollout_extra_stream_sde_args"
                )


async def fetch_and_parse_microgroup(
    args: Namespace,
    state: GenerateState,
    microgroup: list[Sample],
    payload: dict[str, Any],
) -> list[Sample]:
    """POST ``payload`` to the SGLang router and parse the response through the Ray parser pool."""
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/rollout/generate"
    st = hooks.StageTimer()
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
            # .remote() copies the ~1GB body into plasma in the calling thread; keep it off the event loop
            parser, pending = state.response_parsers[i], microgroup
            try:
                microgroup = await asyncio.to_thread(lambda: ray.get(parser.apply_raw.remote(pending, raw)))
            finally:
                state.parser_inflight[i] -= 1
    for sample in microgroup:
        sample.parser_max_queue_depth = float(queued)
    st.attach(microgroup)
    return microgroup


async def generate_microgroup(
    args: Namespace, microgroup: list[Sample], sampling_params: dict[str, Any], *, evaluation: bool = False
) -> list[Sample]:
    """Generate using traditional SGLang router with token-based workflow"""

    state = GenerateState(args)

    # Prepare payload for sglang-diffusion server
    # SGL-D TODO: support seed list for multiple samples in one request
    # currently only support assigning the first seed, SGL-D generates samples with seed, seed+1, seed+2, ...
    if not evaluation and state.step_strategy_fn is not None:
        sde_indices, return_indices, stop_index = state.step_strategy_fn(
            args,
            microgroup[0],
            int(sampling_params["num_inference_steps"]),
            int(sampling_params["seed"]),
        )
        if args.rollout_return_full_trajectory:
            return_indices = None  # None asks the engine for every step
        sampling_params["rollout_sde_step_indices"] = sde_indices
        sampling_params["rollout_return_step_indices"] = return_indices
        sampling_params["rollout_stop_step_index"] = stop_index
    else:
        sde_indices = None

    if state.train_pipeline_config_cls is not None:
        sample_params = state.train_pipeline_config_cls.rollout_sample_params(args, microgroup[0])
        if sample_params:
            # A new dict: every concurrent request shares the static one.
            sampling_params["extra_sampling_params"] = {
                **sampling_params.get("extra_sampling_params", {}),
                **sample_params,
            }

    payload = build_rollout_generate_payload(
        sampling_params, microgroup[0].prompt, num_outputs_per_prompt=len(microgroup)
    )
    microgroup = await fetch_and_parse_microgroup(args, state, microgroup, payload)
    if not evaluation:
        check_extra_stream_sde_args(args, microgroup)

    # Stash the SDE/training step indices on each sample so _train_core can
    # slice the full-length trajectory & rollout_log_probs down to the window.
    if sde_indices is not None:
        for sample in microgroup:
            md = sample.train_metadata or {}
            md["sde_step_indices"] = list(sde_indices)
            sample.train_metadata = md

    if not evaluation:
        # TODO: get real seeds from SGL-D
        for idx, sample in enumerate(microgroup):
            sample.seed = sampling_params["seed"] + idx

    return microgroup


async def release_generated_outputs(state: GenerateState, samples: list[Sample]) -> None:
    """Delete the stored outputs of scored samples from the store, first reading the few media logging keeps.

    The samples' outputs become ``None``, except the kept ones, which become tensors; a waveform follows its
    sample's output. The rollout's release deletes whatever a failed delete leaves.
    """
    # The engine stores a response's outputs together: where the output is stored, so is the waveform, if any.
    stored_samples = [sample for sample in samples if isinstance(sample.generated_output, StoredTensor)]
    if not stored_samples:
        return
    # taken before the read is awaited, so concurrent microgroups keep at most --wandb-log-num-images in all
    media_samples = stored_samples[: state.media_outputs_left]
    state.media_outputs_left -= len(media_samples)
    waveform_samples = [sample for sample in media_samples if sample.generated_audio is not None]
    media_tensors, media_waveforms = [], []
    if media_samples:
        media_outputs = [sample.generated_output for sample in media_samples]
        stored_waveforms = [sample.generated_audio for sample in waveform_samples]
        try:
            media_tensors = await asyncio.to_thread(read_generated_outputs, state.output_reader, media_outputs)
            if stored_waveforms:
                # not read_generated_outputs: a waveform has no video layout to normalize
                media_waveforms = await asyncio.to_thread(state.output_reader.read, stored_waveforms)
        except Exception:
            logger.warning(
                "Failed to read %d outputs kept for media; they are not logged", len(media_samples), exc_info=True
            )
            media_samples, waveform_samples, media_tensors = [], [], []
    output_refs = []
    for sample in stored_samples:
        ref = sample.generated_output.ref
        output_fields = {sample.generated_output.field}
        if sample.generated_audio is not None:
            output_fields.add(sample.generated_audio.field)
        output_refs.append(
            msgspec.structs.replace(ref, fields=tuple(spec for spec in ref.fields if spec.name in output_fields))
        )
    try:
        await asyncio.to_thread(state.output_store.delete_many, output_refs)
    except Exception:
        logger.warning(
            "Failed to delete %d scored outputs; the rollout's release deletes them", len(output_refs), exc_info=True
        )
    for sample in stored_samples:
        sample.generated_output = None
        sample.generated_audio = None
    for sample, tensor in zip(media_samples, media_tensors, strict=True):
        sample.generated_output = tensor
    for sample, waveform in zip(waveform_samples, media_waveforms, strict=True):
        sample.generated_audio = waveform


async def generate_and_rm_microgroup(
    args: Namespace,
    microgroup: list[Sample],
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> list[Sample]:

    state = GenerateState(args)

    # generate
    async with state.semaphore:
        with state.dp_rank_context() as _:
            if args.custom_generate_function_path is not None:
                custom_generate_func = load_function(args.custom_generate_function_path)
                if "evaluation" in inspect.signature(custom_generate_func).parameters:
                    microgroup = await custom_generate_func(args, microgroup, sampling_params, evaluation=evaluation)
                else:
                    microgroup = await custom_generate_func(args, microgroup, sampling_params)
            else:
                microgroup = await generate_microgroup(args, microgroup, sampling_params, evaluation=evaluation)
    # Before any reward releases the decoded media; an engine that skips the decode leaves nothing to check.
    check_generated_num_frames(microgroup, state.train_pipeline_config_cls)
    label_generated_video_fps(microgroup, args.video_fps, state.train_pipeline_config_cls)

    # for the rm that need the whole group, we will not do the rm here
    if args.group_rm:
        return microgroup

    # calculate the reward for the microgroup
    st = hooks.StageTimer()
    with st.stage("reward"):
        rewards = await batched_async_rm(args, microgroup)
    st.attach(microgroup)
    for sample, reward in zip(microgroup, rewards, strict=True):
        sample.reward = reward
        hooks.record_trajectory(sample)
    await release_generated_outputs(state, microgroup)
    return microgroup


def apply_shape_strategy(
    args: Namespace,
    group: list[Sample],
    sampling_params: dict[str, Any],
    *,
    shape_strategy_fn: Callable[[Namespace, Sample, int], tuple[int, ...]],
    train_pipeline_config_cls: type,
    seed: int,
) -> RolloutShape:
    """Draw one shape for the prompt group and apply it to ``sampling_params`` and every sample.

    The strategy returns ``(height, width)``, or ``(height, width, num_frames)`` to set a video's length too. The
    family's config checks each and writes it onto the request: ``check_rollout_resolution`` /
    ``apply_rollout_resolution`` (height and width by default, H3's ``target``), ``check_rollout_num_frames`` /
    ``apply_rollout_num_frames`` (num_frames by default, H3's ``target.duration_seconds``). A family that trains at
    one resolution may still draw lengths: the run's own canvas is then no draw, neither checked, written nor labeled,
    and any other canvas fails.
    """
    source = f"shape strategy {shape_strategy_fn.__name__}"
    drawn = tuple(shape_strategy_fn(args, group[0], seed))
    if len(drawn) not in (2, 3):
        raise ValueError(f"{source} returned {drawn!r}; a shape is (height, width) or (height, width, num_frames)")
    # operator.index rejects floats like 512.9 while accepting numpy integers; a None length keeps the run's.
    height, width = (operator.index(side) for side in drawn[:2])
    num_frames = None if len(drawn) == 2 or drawn[2] is None else operator.index(drawn[2])
    shape = RolloutShape(height, width, num_frames)
    draws_canvas = train_pipeline_config_cls.supports_mixed_resolution
    # Both checks before either write, so a rejected draw leaves the request as it was.
    if draws_canvas:
        train_pipeline_config_cls.check_rollout_resolution(height, width, source=source)
    elif (height, width) != (args.diffusion_height, args.diffusion_width):
        raise ValueError(
            f"{source} returned {height}x{width}, but {train_pipeline_config_cls.__name__} trains at the run's "
            f"{args.diffusion_height}x{args.diffusion_width} (supports_mixed_resolution=False)"
        )
    if num_frames is not None:
        if not train_pipeline_config_cls.supports_mixed_num_frames:
            raise ValueError(
                f"{source} returned {num_frames} frames, but {train_pipeline_config_cls.__name__} trains at one "
                "frame count (supports_mixed_num_frames=False)"
            )
        train_pipeline_config_cls.check_rollout_num_frames(num_frames, source=source)
    if draws_canvas:
        train_pipeline_config_cls.apply_rollout_resolution(sampling_params, height, width)
    if num_frames is not None:
        train_pipeline_config_cls.apply_rollout_num_frames(sampling_params, num_frames)
    labeled_canvas = (height, width) if draws_canvas else (None, None)
    for sample in group:
        sample.height, sample.width = labeled_canvas
        sample.num_frames = num_frames
    return shape


def check_generated_num_frames(microgroup: list[Sample], train_pipeline_config_cls: type) -> None:
    """Fail if a sample came back with another frame count than its drawn ``num_frames`` renders to."""
    for sample in microgroup:
        if sample.num_frames is None or sample.generated_output is None:
            continue
        expected = train_pipeline_config_cls.rendered_num_frames(sample.num_frames)
        rendered = generated_output_num_frames(sample.generated_output.shape)
        if rendered != expected:
            raise ValueError(
                f"rollout returned {rendered} frames for a {sample.num_frames}-frame request, which renders "
                f"{expected} (prompt {str(sample.prompt)[:60]!r}); the shape strategy and the engine disagree"
            )


def label_generated_video_fps(
    microgroup: list[Sample], video_fps: float | None, train_pipeline_config_cls: type
) -> None:
    """Give each generated video the fps it plays at, which rewards that read it by time and saved media use."""
    for sample in microgroup:
        if sample.generated_output is None:
            continue
        num_frames = generated_output_num_frames(sample.generated_output.shape)
        if num_frames == 1:
            continue
        if video_fps is None:
            raise ValueError(
                f"rollout returned a {num_frames}-frame video, but its fps is unknown: "
                f"{train_pipeline_config_cls.__name__} declares no default_video_fps and --video-fps is unset"
            )
        sample.video_fps = video_fps


async def generate_and_rm_group(
    args: Namespace, group: list[Sample], sampling_params: dict[str, Any], evaluation: bool = False
) -> list[Sample]:
    state = GenerateState(args)

    # N-spaced base so sgl-d's seed→[seed+0..seed+N-1] expansion stays disjoint
    # per (rollout, prompt-group); group_index is monotonic across the run.
    n_per_prompt = args.n_samples_per_prompt
    group_index = int(group[0].group_index or 0)
    seed_base = (args.rollout_seed + group_index * n_per_prompt) % (2**31)

    # Before the per-microgroup copies below, so every microgroup of this group agrees.
    # A separate seed, so the resolution draw is independent of the SDE window.
    if not evaluation and state.shape_strategy_fn is not None:
        apply_shape_strategy(
            args,
            group,
            sampling_params,
            shape_strategy_fn=state.shape_strategy_fn,
            train_pipeline_config_cls=state.train_pipeline_config_cls,
            # #390's salt, kept so that weighted_resolution draws what its weighted_buckets drew
            seed=stable_hash("resolution", seed_base),
        )

    tasks = []
    for idx in range(0, len(group), args.rollout_microgroup_size):
        microgroup = group[idx : min(idx + args.rollout_microgroup_size, len(group))]
        current_sampling_params = sampling_params.copy()
        current_sampling_params["seed"] = seed_base + idx
        tasks.append(
            asyncio.create_task(
                generate_and_rm_microgroup(args, microgroup, current_sampling_params, evaluation=evaluation)
            )
        )

    microgroups = await asyncio.gather(*tasks)
    group = [sample for microgroup in microgroups for sample in microgroup]

    # for the rm that need the whole group, we will do the rm here
    if args.group_rm:
        rewards = await batched_async_rm(args, group)
        for sample, reward in zip(group, rewards, strict=False):
            sample.reward = reward
        await release_generated_outputs(state, group)

    return group


async def generate_rollout_async(
    args: Namespace, rollout_id: int, data_source: Callable[[int], list[list[Sample]]]
) -> RolloutFnTrainOutput:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_source: the data source to fetch

    Returns:
        tuple[RolloutFnTrainOutput, list[list[Sample]]]:
            - data: a list of groups of samples generated by the rollout, length equals `rollout_batch_size`
            - aborted_samples: any partial groups collected during abort when partial_rollout is enabled
    """
    assert args.rollout_global_dataset

    state = GenerateState(args)
    state.media_outputs_left = args.wandb_log_num_images if logs_rollout_media(args, rollout_id) else 0

    # instantiate data filters
    dynamic_filter = (
        load_function(args.dynamic_sampling_filter_path) if args.dynamic_sampling_filter_path is not None else None
    )

    metric_gatherer = MetricGatherer()

    # target_data_size is the total number of valid samples to get
    target_data_size = args.rollout_batch_size

    # TODO: oversampling and abort
    assert (
        args.over_sampling_batch_size == args.rollout_batch_size
    ), "Now we don't support over sampling, please set --over_sampling_batch_size equal to --rollout_batch_size"

    data = []
    do_print = True
    pbar = tqdm(total=target_data_size * args.n_samples_per_prompt, desc="Rollout generation")
    while len(data) < target_data_size:
        while state.remaining_batch_size < target_data_size:
            # get samples from the buffer and submit the generation requests.
            samples = data_source(args.over_sampling_batch_size)
            state.submit_generate_tasks(samples)

        # wait for the generation to finish
        done, state.pendings = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            group: list[Sample] = task.result()

            if do_print:
                sample = group[0][0] if isinstance(group[0], list) else group[0]
                logger.info(
                    f"First rollout sample prompt: {[str(sample.prompt)]}, reward: {sample.reward}",
                )
                do_print = False

            assert len(group) == args.n_samples_per_prompt
            dynamic_filter_output = call_dynamic_filter(dynamic_filter, args, group)
            if not dynamic_filter_output.keep:
                metric_gatherer.on_dynamic_filter_drop(reason=dynamic_filter_output.reason)
                record_dropped_samples(group)
                state.remaining_batch_size -= 1
                continue

            # add the samples to the data
            # NOTE: here we have not stored all the unused samples back to the data buffer.
            if len(data) < target_data_size:
                data.append(group)
                pbar.update(args.n_samples_per_prompt)
            else:
                record_dropped_samples(group)

    pbar.close()
    sample = data[-1][0][0] if isinstance(data[-1][0], list) else data[-1][0]
    logger.info(
        f"Finish rollout, prompt: {[str(sample.prompt)]}, reward: {sample.reward}",
    )

    # TODO: oversampling and abort
    # there are still some unfinished requests, abort them
    # aborted_samples = await abort(args, rollout_id)

    assert len(data) == args.rollout_batch_size, f"Got {len(data)} samples, expected {args.rollout_batch_size}"
    data = sorted(data, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index)

    # Groups still generating were fetched to replace dropped ones; their objects are released with the rollout.
    if state.pendings:
        for group in await asyncio.gather(*state.pendings):
            record_dropped_samples(group)
    # reset the global state to prevent effects on the next rollout or eval.
    state.reset()
    if args.rollout_sample_filter_path is not None:
        filter_func = load_function(args.rollout_sample_filter_path)
        filter_func(args, data)

    return RolloutFnTrainOutput(samples=data, metrics=metric_gatherer.collect())


EVAL_PROMPT_DATASET = {}


def release_eval_sample_media(args: Namespace, sample: Sample) -> None:
    """Drop a scored eval sample's media, which only image logging, saved eval media and debug dumps still read."""
    if args.save_debug_rollout_data is not None or args.save_eval_media_dir is not None:
        return
    if sample.index < args.wandb_log_num_images:
        return
    sample.generated_output = None
    sample.generated_audio = None


# eval only
async def eval_rollout(args: Namespace, rollout_id: int) -> tuple[dict[str, dict[str, list[Any]]], list[list[Sample]]]:
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    coros = []
    for dataset_config in args.eval_datasets:
        coros.append(eval_rollout_single_dataset(args, rollout_id, dataset_config))
    results_list = await asyncio.gather(*coros)
    results = {}
    for r in results_list:
        results.update(r)
    return RolloutFnEvalOutput(data=results), []


async def eval_rollout_single_dataset(
    args: Namespace, rollout_id: int, dataset_config: EvalDatasetConfig
) -> dict[str, dict[str, list[Any]]]:
    """An example to implement the eval_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        dataset_config: configuration of the dataset
    """
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    global EVAL_PROMPT_DATASET

    cache_key = dataset_config.cache_key + (args.hf_checkpoint,)
    if cache_key not in EVAL_PROMPT_DATASET:
        EVAL_PROMPT_DATASET[cache_key] = DiffusionDataset(
            path=dataset_config.path,
            prompt_key=dataset_config.input_key,
            metadata_key=dataset_config.metadata_key,
        )
    dataset = EVAL_PROMPT_DATASET[cache_key]

    tasks = []
    # do multiple samples for eval prompts
    sample_index = 0
    base_sampling_params = build_rollout_sampling_params(args, evaluation=True)
    for _i, prompt_sample in enumerate(dataset.samples):
        for j in range(dataset_config.n_samples_per_eval_prompt):
            # use the same prompt for multiple samples
            sample = copy.deepcopy(prompt_sample)
            sample.index = sample_index
            sample_index += 1
            sample.metadata = dataset_config.inject_metadata(sample.metadata)
            # Per-task dict so concurrent ``create_task`` calls never share one mutating mapping.
            # Train sets this inside ``generate_and_rm_group``; eval only needs ``rollout_microgroup_seed`` for images.
            sampling_params = base_sampling_params.copy()
            sampling_params["seed"] = args.rollout_seed + j
            tasks.append(
                asyncio.create_task(
                    generate_and_rm_microgroup(
                        args,
                        [sample],
                        sampling_params=sampling_params,
                        evaluation=True,
                    )
                )
            )

    data = []
    do_print = True
    pbar = tqdm(total=len(tasks), desc=f"Eval {dataset_config.name}", disable=not do_print)
    for coro in asyncio.as_completed(tasks):
        completed = await coro
        rows = completed if isinstance(completed, list) else [completed]
        if do_print:
            row = rows[0]
            logger.info(
                "eval_rollout_single_dataset example data, prompt: " f"{[str(row.prompt)]} " f"reward={row.reward}"
            )
            do_print = False
        for row in rows:
            release_eval_sample_media(args, row)
        data.extend(rows)
        pbar.update(1)
    pbar.close()

    data.sort(key=lambda sample: sample.index)

    reward_key = args.eval_reward_key
    return {
        dataset_config.name: {
            "rewards": [sample.reward if not reward_key else sample.reward[reward_key] for sample in data],
            "samples": data,
        }
    }


def generate_rollout(
    args: Namespace, rollout_id: int, data_source: Any, evaluation: bool = False
) -> RolloutFnTrainOutput | RolloutFnEvalOutput:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_buffer: the data buffer to store the generated samples
        evaluation: bool, whether the rollout is for evaluation or not

    Returns:
        list[list[Sample]]: a list of list of samples generated by the rollout
    """
    assert args.rollout_global_dataset
    if uses_trainer_rollout(args):
        from miles.rollout.trainer_diffusion_rollout import generate_rollout as generate_trainer_rollout

        return generate_trainer_rollout(args, rollout_id, data_source, evaluation=evaluation)
    if evaluation:
        output, _ = run(eval_rollout(args, rollout_id))
        return output

    output = run(generate_rollout_async(args, rollout_id, data_source.get_samples))
    # data_source.add_samples(aborted_samples)
    return output
