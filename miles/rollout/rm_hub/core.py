"""Shared building blocks for asynchronous reward actor pools."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from miles.ray.utils import COLOCATED_REWARD_GPU
from miles.utils.diffusion_rollout_response import read_generated_outputs
from miles.utils.logging_utils import configure_logger
from miles.utils.output_store import StoredTensor, StoredTensorReader, connect_output_store
from miles.utils.types import GeneratedMedia

logger = logging.getLogger(__name__)


def bundle_deal_order(
    bundle_indices: list[int],
    gpu_ids: list[int],
    num_gpus_per_node: int,
    num_gpus_per_engine: int,
) -> list[int]:
    """Order bundles for reward actors: those without a rollout engine's own claim first, spread across GPUs."""
    span = min(num_gpus_per_engine, num_gpus_per_node)
    covered = len(bundle_indices) // span * span

    def key(item: tuple[int, int, int]) -> tuple[int, int, int, int]:
        position, _bundle_index, gpu_id = item
        if position >= covered:
            return (0, -1, gpu_id, position)
        position_in_actor = position % span
        # an engine declares its claim on the first bundle of its span, so deal those last
        if position_in_actor == 0:
            return (1, 0, gpu_id, position)
        return (0, position_in_actor, gpu_id, position)

    slots = zip(range(len(bundle_indices)), bundle_indices, gpu_ids, strict=True)
    return [bundle_index for _, bundle_index, _ in sorted(slots, key=key)]


class ColocatedRewardSlots:
    """Deal placement-group bundles to colocated reward pools, one long-lived actor per bundle.

    Owned by ``RolloutManager`` and shared by every colocated pool.
    """

    def __init__(self, order: list[int]) -> None:
        self._order = order
        self._owners: dict[int, str] = {}
        self._pool_names: set[str] = set()

    @property
    def remaining(self) -> int:
        return len(self._order) - len(self._owners)

    def allocate(self, name: str, num_workers: int) -> list[int]:
        if name in self._pool_names:
            raise RuntimeError(f"--{name}-reward-colocate: {name} already owns reward slots")
        if num_workers > self.remaining:
            raise RuntimeError(
                f"--{name}-reward-colocate: {num_workers} slots requested, but only "
                f"{self.remaining}/{len(self._order)} remain ({self}). "
                f"Reduce --{name}-num-workers or run the pool on dedicated GPUs."
            )
        start = len(self._owners)
        slots = list(self._order[start : start + num_workers])
        self._owners.update({slot: name for slot in slots})
        self._pool_names.add(name)
        return slots

    def __str__(self) -> str:
        return ", ".join(f"bundle {bundle}: {self._owners.get(bundle)}" for bundle in sorted(self._order))


def record_reward_queue_depth(samples, name: str, max_queue_depth: int) -> None:
    """Store the backlog per pool so the perf log shows which reward lags when several score one batch."""
    for sample in samples:
        depths = sample.reward_max_queue_depth or {}
        depths[name] = float(max_queue_depth)
        sample.reward_max_queue_depth = depths


class _StoredOutputRewardActor:
    """A reward actor that reads the stored outputs it is given from the output store, then scores them."""

    def __init__(self, *, scorer_cls, scorer_kwargs: dict, args) -> None:
        # like the train and rollout actors, so the reader's registrations are logged
        configure_logger()
        self._scorer = scorer_cls(**scorer_kwargs)
        self._reader = StoredTensorReader(connect_output_store(args))

    def score_batch(self, outputs: list[GeneratedMedia], prompts: list[str]) -> list[float]:
        # eval outputs arrive inline
        stored_visuals = [output.visual for output in outputs if isinstance(output.visual, StoredTensor)]
        if stored_visuals:
            visuals = iter(read_generated_outputs(self._reader, stored_visuals))
            outputs = [
                replace(output, visual=next(visuals)) if isinstance(output.visual, StoredTensor) else output
                for output in outputs
            ]
        stored_audios = [output.audio for output in outputs if isinstance(output.audio, StoredTensor)]
        if stored_audios:
            # not read_generated_outputs: a waveform has no video layout to normalize
            audios = iter(self._reader.read(stored_audios))
            outputs = [
                replace(output, audio=next(audios)) if isinstance(output.audio, StoredTensor) else output
                for output in outputs
            ]
        extra_stream_names = sorted(
            {
                name
                for output in outputs
                for name, val in output.extra_media.items()
                if isinstance(val, StoredTensor)
            }
        )
        for name in extra_stream_names:
            stored_vals = [
                output.extra_media[name]
                for output in outputs
                if isinstance(output.extra_media.get(name), StoredTensor)
            ]
            if not stored_vals:
                continue
            loaded = iter(self._reader.read(stored_vals))
            outputs = [
                replace(output, extra_media={**output.extra_media, name: next(loaded)})
                if isinstance(output.extra_media.get(name), StoredTensor)
                else output
                for output in outputs
            ]
        return self._scorer.score_batch(outputs, prompts)


class AsyncRewardActorPool:
    """Round-robin pool for Ray reward actors exposing ``score_batch(outputs, prompts)``.

    The actor class declares ``required_media``, the `GeneratedMedia` fields it scores; the pool checks each sample
    has them and sends no other field. Actors receive float tensors and quantise to uint8 themselves. With the output
    store on they are given stored tensors and read them first.
    Colocated pools take one slot per rollout bundle from the manager's
    ``slots``; standalone pools are default-scheduled at ``num_gpus_per_worker``, which
    only lands on GPUs outside every placement group.
    """

    def __init__(
        self,
        *,
        args,
        actor_cls,
        actor_kwargs: dict,
        num_workers: int,
        batch_size: int,
        num_gpus_per_worker: float,
        colocate: bool,
        name: str,
        actor_max_concurrency: int = 1,
        placement_group=None,
        slots: ColocatedRewardSlots | None = None,
    ) -> None:
        if colocate:
            if placement_group is None or slots is None:
                raise RuntimeError(f"--{name}-reward-colocate: the {name} pool was not seated by RolloutManager.")
            pg, _, _ = placement_group
            strategies = [
                PlacementGroupSchedulingStrategy(placement_group=pg, placement_group_bundle_index=bundle)
                for bundle in slots.allocate(name, num_workers)
            ]
            num_gpus_per_worker = COLOCATED_REWARD_GPU
        else:
            strategies = ["DEFAULT"] * num_workers
        required_media = frozenset(actor_cls.required_media)
        if not required_media or not all(isinstance(s, str) and s for s in required_media):
            raise TypeError(
                f"{actor_cls.__name__}.required_media must be a non-empty set of stream names; "
                f"got {set(required_media)}"
            )
        self._required_media = required_media
        self._requires_visual = "visual" in required_media
        self._requires_audio = "audio" in required_media
        self._required_extra = required_media - {"visual", "audio"}
        self._name = name
        if args.use_output_store:
            actor_kwargs = {"scorer_cls": actor_cls, "scorer_kwargs": actor_kwargs, "args": args}
            actor_cls = _StoredOutputRewardActor

        self._actors = [
            ray.remote(actor_cls)
            .options(
                num_cpus=num_gpus_per_worker,
                num_gpus=num_gpus_per_worker,
                scheduling_strategy=strategy,
                max_concurrency=actor_max_concurrency,
            )
            .remote(**actor_kwargs)
            for strategy in strategies
        ]
        self._batch_size = batch_size
        self._round_robin_index = 0
        self._inflight = [0] * num_workers
        logger.info(
            "Initialized %s actor pool with %d workers, %.3f GPUs/worker, batch_size=%d.",
            name,
            num_workers,
            num_gpus_per_worker,
            batch_size,
        )

    def _next_actor_idx(self) -> int:
        i = self._round_robin_index % len(self._actors)
        self._round_robin_index += 1
        return i

    async def score(self, outputs: list[GeneratedMedia], prompts: list[str]) -> tuple[list[float], int]:
        """Score samples in batches; also report the deepest dispatch-time backlog this call saw."""
        outputs = [self._only_required_fields(output) for output in outputs]
        refs, idxs, max_queue_depth = [], [], 0
        for start in range(0, len(outputs), self._batch_size):
            end = start + self._batch_size
            i = self._next_actor_idx()
            max_queue_depth = max(max_queue_depth, self._inflight[i])
            self._inflight[i] += 1
            idxs.append(i)
            refs.append(self._actors[i].score_batch.remote(outputs[start:end], prompts[start:end]))

        loop = asyncio.get_running_loop()
        try:
            chunked_scores = await loop.run_in_executor(None, ray.get, refs)
        finally:
            for i in idxs:
                self._inflight[i] -= 1
        return [float(score) for chunk in chunked_scores for score in chunk], max_queue_depth

    def _only_required_fields(self, output: GeneratedMedia) -> GeneratedMedia:
        """``output`` without the fields this pool's scorer does not require, so they neither cross Ray nor are read
        from the store."""
        for stream_name in sorted(self._required_media):
            if output.get_stream(stream_name) is None:
                raise ValueError(f"the {self._name} reward requires {stream_name}, but a sample generated none")
        extra_media = {k: output.extra_media[k] for k in self._required_extra if k in output.extra_media}
        extra_media_metadata = {
            k: output.extra_media_metadata[k] for k in self._required_extra if k in output.extra_media_metadata
        }
        return replace(
            output,
            visual=output.visual if self._requires_visual else None,
            audio=output.audio if self._requires_audio else None,
            extra_media=extra_media,
            extra_media_metadata=extra_media_metadata,
        )
