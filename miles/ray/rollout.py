import functools
import itertools
import logging
import multiprocessing
import random
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import ray
import torch
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS

from miles.backends.sglang_diffusion_utils.sglang_diffusion_engine import SGLangDiffusionEngine
from miles.ray.data_conversion_hub import resolve_conversion
from miles.rollout.base_types import call_rollout_fn
from miles.rollout.rm_hub import create_colocated_reward_pools, group_zscore_view_rewards
from miles.rollout.rm_hub.core import ColocatedRewardSlots, bundle_deal_order
from miles.rollout.sft_rollout import SftEncodePool
from miles.utils import tracking_utils
from miles.utils.arguments import rollout_merges_lora
from miles.utils.health_monitor import RolloutHealthMonitor
from miles.utils.http_utils import _wrap_ipv6, find_available_port, get_host_info, init_http_client
from miles.utils.iter_utils import group_by
from miles.utils.logging_utils import configure_logger
from miles.utils.metric_checker import MetricChecker
from miles.utils.metric_utils import compute_rollout_step, compute_statistics, dict_add_prefix
from miles.utils.misc import load_function
from miles.utils.output_store import connect_output_store, store_refs_of, sweep_output_store, take_dropped_refs
from miles.utils.ray_utils import Box
from miles.utils.timer import timer
from miles.utils.tracking_utils import init_tracking
from miles.utils.train_data_utils import (
    TrainDataDPSplitter,
    balance_microbatches_by_cost,
    reorder_train_pairs_for_tiling,
)
from miles.utils.train_metric_utils import log_perf_data_raw
from miles.utils.trainer_config import compute_trainer_args, compute_trainer_configs
from miles.utils.types import Sample

from .utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST, ROLLOUT_ENGINE_GPU, Lock

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


@ray.remote
class RolloutManager:
    """The class to run rollout and convert rollout data to training data."""

    def __init__(self, args, pg):
        configure_logger()

        logger.info("RolloutManager init start")
        self.args = args
        self.pg = pg
        from miles.dashboard import hooks

        hooks.register_rollout_manager(args)
        if not args.train_only:
            logger.info("RolloutManager: starting router...")
            _start_router(args)
        logger.info("RolloutManager: router started, init tracking...")
        # TODO make args immutable
        init_tracking(args, primary=False, router_addr=f"http://{args.sglang_router_ip}:{args.sglang_router_port}")
        logger.info("RolloutManager: init http client...")
        init_http_client(args)
        self._output_store = connect_output_store(args) if args.use_output_store else None
        # Each rollout's stored objects, trained or dropped, until its release.
        self._unreleased_store_refs: dict[int, dict[str, Any]] = {}
        self._undeleted_store_refs: dict[str, Any] = {}
        logger.info("RolloutManager: loading data source...")

        data_source_cls = load_function(self.args.data_source_path)
        self.data_source = data_source_cls(args)
        logger.info("RolloutManager: data source loaded, loading rollout functions...")

        self.generate_rollout = load_function(self.args.rollout_function_path)
        self.eval_generate_rollout = load_function(self.args.eval_function_path)
        self.custom_reward_post_process_func = (
            load_function(self.args.custom_reward_post_process_path)
            if self.args.custom_reward_post_process_path is not None
            else None
        )
        self.conversion = resolve_conversion(self.args)
        self.train_data_dp_splitter = TrainDataDPSplitter()
        self.balance_microbatches = (
            _microbatch_balancer(self.args) if self.args.train_balance_microbatches_by_length else None
        )
        logger.info(f"import {self.args.rollout_function_path} as generate_rollout function.")
        logger.info(f"import {self.args.eval_function_path} as eval_generate_rollout function.")

        logger.info("RolloutManager rollout_num_gpus=%s", self.args.rollout_num_gpus)

        if self.args.train_only:
            self.all_rollout_engines = []
            self.num_new_engines = 0
            logger.info("RolloutManager using no sglang engines (train_only).")
        else:
            num_gpu_per_engine = min(args.rollout_num_gpus_per_engine, args.num_gpus_per_node)
            num_engines = args.rollout_num_gpus // num_gpu_per_engine
            self.all_rollout_engines = [None] * num_engines
            self.num_new_engines = init_rollout_engines(args, pg, self.all_rollout_engines)
            logger.info("RolloutManager started %s rollout engines", len(self.all_rollout_engines))
        # pools outlive every rollout call, so the manager seats them and the rm functions find them as singletons
        _, bundle_indices, gpu_ids = pg
        self.reward_slots = ColocatedRewardSlots(
            bundle_deal_order(bundle_indices, gpu_ids, args.num_gpus_per_node, args.rollout_num_gpus_per_engine)
        )
        self.reward_pools = create_colocated_reward_pools(args, pg, self.reward_slots)
        logger.info("RolloutManager colocated reward slots: %s", self.reward_slots)
        self.encode_pool = SftEncodePool(args, pg) if args.loss_type == "sft_loss" else None
        logger.info("RolloutManager: creating lock...")
        self.nodes_per_engine = max(1, args.rollout_num_gpus_per_engine // args.num_gpus_per_node)
        self.rollout_engine_lock = Lock.options(num_cpus=1, num_gpus=0).remote()
        self.rollout_id = -1
        self._engines_offloaded = False
        self._media_threads: list[threading.Thread] = []
        self._metric_checker = MetricChecker.maybe_create(args)
        self._health_monitor = None
        if self.args.use_fault_tolerance:
            self._health_monitor = RolloutHealthMonitor(self, args)
            self._health_monitor.start()  # Start the monitor thread (in paused state)
            self._ci_fault_injection_pending = self.args.ci_test  # Flag for CI fault injection
        logger.info("RolloutManager init done")

    def _try_ci_fault_injection(self):
        """Try to inject fault during generate (when health monitor is running)."""
        if not self._ci_fault_injection_pending:
            return

        # Only inject fault once
        self._ci_fault_injection_pending = False

        if self.all_rollout_engines and self.all_rollout_engines[0]:
            logger.info("CI Fault Injection: Simulating crash on engine 0 during generate")
            try:
                # This will cause the ray actor to exit
                self.all_rollout_engines[0].simulate_crash.remote()
                # Wait for health monitor to detect the crash and mark engine as None
                # health_check_interval + health_check_timeout + buffer
                wait_time = self.args.rollout_health_check_interval + self.args.rollout_health_check_timeout + 5
                logger.info(f"CI Fault Injection: Waiting {wait_time}s for health monitor to detect crash")
                time.sleep(wait_time)
            except Exception as e:
                logger.warning(f"CI Fault Injection failed: {e}")

    def dispose(self):
        from miles.dashboard import hooks

        # A media thread still encoding or uploading would lose the last eval's files.
        for thread in self._media_threads:
            thread.join()
        hooks.detach_and_flush()
        if self._metric_checker is not None:
            self._metric_checker.dispose()
        if self._health_monitor is not None:
            self._health_monitor.stop()
        if self._output_store is not None:
            self._output_store.close()
            if left := sweep_output_store(self.args):
                logger.warning("Swept %s output store keys the run left behind", left)

    def release(self, rollout_id: int) -> None:
        """Delete the stored objects of ``rollout_id`` once its train, their only reader, is done."""
        self._undeleted_store_refs.update(self._unreleased_store_refs.pop(rollout_id, {}))
        if not self._undeleted_store_refs:
            return
        try:
            self._output_store.delete_many(list(self._undeleted_store_refs.values()))
        except Exception:
            logger.warning(
                "Output store delete failed after rollout %s; keeping %d objects for the next release",
                rollout_id,
                len(self._undeleted_store_refs),
                exc_info=True,
            )
            return
        self._undeleted_store_refs.clear()

    # TODO maybe rename "rollout_engines" and "all_rollout_engines" later
    @property
    def rollout_engines(self):
        # when doing multi-node serving, we will only send request to node-0 for each engine.
        return self.all_rollout_engines[:: self.nodes_per_engine]

    def get_rollout_engines_and_lock(self):
        return self.rollout_engines, self.rollout_engine_lock, self.num_new_engines

    def get_num_rollout_per_epoch(self):
        assert self.args.rollout_global_dataset
        return len(self.data_source.dataset) // self.args.rollout_batch_size

    def generate(self, rollout_id, train_in_flight=None):
        """`train_in_flight`: refs of the train step this generate overlaps; colocated SFT encoders wait for them."""
        from miles.dashboard import hooks

        start_time = time.time()
        self.rollout_id = rollout_id
        if self.encode_pool is not None:
            self.encode_pool.train_in_flight = train_in_flight
        hooks.set_rollout_id(rollout_id)
        self.health_monitoring_resume()
        logger.info("RolloutManager generate start: rollout_id=%s", rollout_id)

        if self.args.ci_test and self.args.use_fault_tolerance and rollout_id >= 2:
            self._try_ci_fault_injection()

        with timer("rollout"):
            data, metrics = self._get_rollout_data(rollout_id=rollout_id)
        with timer("save_debug_dump"):
            self._save_debug_rollout_data(data, rollout_id=rollout_id, evaluation=False)
        _log_rollout_data(rollout_id, self.args, data, metrics, time.time() - start_time)
        with timer("convert_train_pairs"):
            data = self._convert_samples_to_train_data(data)
        log_perf_data_raw(rollout_id, self.args, is_primary_rank=True)
        logger.info("RolloutManager generate done: rollout_id=%s", rollout_id)
        dp_size = self.train_parallel_config["dp_size"]
        shards = self.train_data_dp_splitter.split_by_dp(data, dp_size, mode=self.args.train_dp_split_mode)
        if self.balance_microbatches is not None:
            balanced = self.balance_microbatches([shard["train_data"] for shard in shards])
            shards = [{**shard, "train_data": train_data} for shard, train_data in zip(shards, balanced, strict=True)]
        if self.args.micro_batch_size_sample is not None:
            shards = [
                {
                    **shard,
                    "train_data": reorder_train_pairs_for_tiling(
                        shard["train_data"],
                        num_optim_steps_per_rollout=self.args.num_steps_per_rollout,
                        sample_microbatch=self.args.micro_batch_size_sample,
                        tstep_microbatch=self.args.micro_batch_size_tstep,
                        iter_order=self.args.diffusion_train_iter_order,
                    ),
                }
                for shard in shards
            ]
        return [Box(ray.put(shard)) for shard in shards]

    def eval(self, rollout_id):
        if self.args.train_only:
            # if debug train only, we don't generate evaluation data
            return
        self.health_monitoring_resume()

        result = call_rollout_fn(self.eval_generate_rollout, self.args, rollout_id, self.data_source, evaluation=True)
        data = result.data
        self._save_debug_rollout_data(data, rollout_id=rollout_id, evaluation=True)
        metrics = _log_eval_rollout_data(rollout_id, self.args, data, result.metrics)
        max_images = self.args.wandb_log_num_images
        save_dir = self.args.save_eval_media_dir
        if max_images > 0 or save_dir is not None:
            self._log_images_async(
                {
                    f"eval_media/{name}_images": payload["samples"]
                    for name, payload in data.items()
                    if payload.get("samples")
                },
                max_images=max_images,
                step_key="eval/step",
                step_value=compute_rollout_step(self.args, rollout_id),
                reward_key=self.args.eval_reward_key,
                save_dir=None if save_dir is None else f"{save_dir}/eval_{rollout_id}",
            )
        if self._metric_checker is not None:
            self._metric_checker.on_eval(metrics)

    def save(self, rollout_id):
        self.data_source.save(rollout_id)

    def load(self, rollout_id=None):
        self.data_source.load(rollout_id)

    def offload(self):
        if self._engines_offloaded:
            return []
        self.health_monitoring_pause()
        drop_weights = self.args.update_weight_target_modules if self.args.offload_rollout_drop_weights else None
        with timer("rollout_offload"):
            result = ray.get(
                [
                    engine.release_memory_occupation.remote(drop_weights)
                    for engine in self.rollout_engines
                    if engine is not None
                ]
            )
        self._engines_offloaded = True
        return result

    def onload(self, tags: list[str] | None = None):
        if not self._engines_offloaded:
            return []
        with timer("rollout_onload"):
            result = ray.get(
                [
                    engine.resume_memory_occupation.remote(tags=tags)
                    for engine in self.rollout_engines
                    if engine is not None
                ]
            )
        self._engines_offloaded = False
        return result

    def set_trainer_rollout_actors(self, actors: list[Any], *, dp_size: int, sp_size: int) -> None:
        from miles.rollout.trainer_diffusion_rollout import TrainerRolloutRuntime, set_trainer_rollout_runtime

        set_trainer_rollout_runtime(
            TrainerRolloutRuntime(
                actors=actors,
                dp_size=dp_size,
                sp_size=sp_size,
                offload_engines=self.offload,
                onload_engines=self.onload_weights,
            )
        )

    def onload_weights(self):
        self.onload(tags=[GPU_MEMORY_TYPE_WEIGHTS])

    def recover_rollout_engines(self):
        """Restart any dead rollout engines and update num_new_engines for update_weights detection."""
        self.health_monitoring_pause()
        if self.rollout_id == -1:
            return self.rollout_engines, self.rollout_engine_lock, self.num_new_engines

        dead_indices = [i for i, engine in enumerate(self.all_rollout_engines) if engine is None]
        self.num_new_engines = init_rollout_engines(self.args, self.pg, self.all_rollout_engines)
        logger.info(f"Recovered {self.num_new_engines} dead rollout engines")
        assert self.num_new_engines == len(dead_indices), "num_new_engines does not match dead_indices length"
        if self.args.offload_rollout and dead_indices:
            new_engines = [self.all_rollout_engines[i] for i in dead_indices]
            ray.get([engine.release_memory_occupation.remote() for engine in new_engines])
            ray.get([engine.resume_memory_occupation.remote(tags=[GPU_MEMORY_TYPE_WEIGHTS]) for engine in new_engines])

        return self.rollout_engines, self.rollout_engine_lock, self.num_new_engines

    def clear_num_new_engines(self):
        # when fault tolerance is not enabled, we need to manually clear num_new_engines after update_weights
        self.num_new_engines = 0

    def health_monitoring_pause(self) -> None:
        if self._health_monitor is not None:
            self._health_monitor.pause()

    def health_monitoring_resume(self) -> None:
        if self._health_monitor is not None:
            self._health_monitor.resume()

    def check_weights(self, action: str):
        return ray.get([engine.check_weights.remote(action=action) for engine in self.rollout_engines])

    def _get_rollout_data(self, rollout_id):
        if self.args.load_debug_rollout_data:
            data = torch.load(
                self.args.load_debug_rollout_data.format(rollout_id=rollout_id),
                weights_only=False,
            )["samples"]
            data = [Sample.from_dict(sample) for sample in data]
            if (ratio := self.args.load_debug_rollout_data_subsample) is not None:
                original_num_rows = len(data)
                rough_subsample_num_rows = int(original_num_rows * ratio)
                data = data[: rough_subsample_num_rows // 2] + data[-rough_subsample_num_rows // 2 :]
                logger.info(
                    f"Subsample loaded debug rollout data using {ratio=} and change num rows {original_num_rows} -> {len(data)}"
                )
            metrics = None
        else:
            data = call_rollout_fn(self.generate_rollout, self.args, rollout_id, self.data_source, evaluation=False)
            metrics = data.metrics
            data = data.samples
            # flatten the data if it is a list of lists
            while isinstance(data[0], list):
                data = list(itertools.chain.from_iterable(data))
            self._unreleased_store_refs[rollout_id] = store_refs_of(data) | take_dropped_refs()

            global_batch_size = self.args.global_batch_size
            if len(data) % global_batch_size != 0:
                trim_len = (len(data) // global_batch_size) * global_batch_size
                if trim_len == 0:
                    raise ValueError(f"Not enough samples {len(data)} for global_batch_size {global_batch_size}")
                origin_data_length = len(data)
                data = data[:trim_len]
                logger.info(f"trim number of samples from {origin_data_length} to {trim_len}")
            logger.info(f"Final collected {len(data)} samples from rollout to train")

        return data, metrics

    def _save_debug_rollout_data(self, data, rollout_id, evaluation: bool):
        # TODO to be refactored (originally Buffer._set_data)
        if (path_template := self.args.save_debug_rollout_data) is not None:
            path = Path(path_template.format(rollout_id=("eval_" if evaluation else "") + str(rollout_id)))
            logger.info(f"Save debug rollout data to {path}")
            path.parent.mkdir(parents=True, exist_ok=True)

            # TODO may improve the format
            if evaluation:
                dump_data = dict(
                    samples=[sample.to_dict() for dataset_name, info in data.items() for sample in info["samples"]]
                )
            else:
                dump_data = dict(
                    samples=[sample.to_dict() for sample in data],
                )

            torch.save(dict(rollout_id=rollout_id, **dump_data), path)

    def _post_process_rewards(
        self, samples: list[Sample] | list[list[Sample]]
    ) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
        # list[list[Sample]] is for custom reward post process function
        stream_view_names = tuple(self.args.reward_weights_by_stream_view)
        if self.custom_reward_post_process_func is not None:
            view_rewards_by_stream_view, rewards_by_stream_view = self.custom_reward_post_process_func(
                self.args, samples
            )
            expected_views = set(stream_view_names)
            if (
                not isinstance(view_rewards_by_stream_view, Mapping)
                or not isinstance(rewards_by_stream_view, Mapping)
                or set(view_rewards_by_stream_view) != expected_views
                or set(rewards_by_stream_view) != expected_views
            ):
                raise ValueError(
                    "--custom-reward-post-process-path must return (view_rewards, rewards) dicts keyed by active "
                    f"stream views {list(stream_view_names)}, got view_rewards={list(view_rewards_by_stream_view) if isinstance(view_rewards_by_stream_view, Mapping) else type(view_rewards_by_stream_view).__name__} "
                    f"and rewards={list(rewards_by_stream_view) if isinstance(rewards_by_stream_view, Mapping) else type(rewards_by_stream_view).__name__}"
                )
            return view_rewards_by_stream_view, rewards_by_stream_view
        # the reward each view's loss consumes before GRPO normalizes it: the raw weighted sum, or under group_zscore
        # the weighted sum of item z-scores
        view_rewards_by_stream_view: dict[str, list[float]] = {}
        rewards_by_stream_view: dict[str, list[float]] = {}
        for stream_view_name in stream_view_names:
            if self.args.rm_item_normalization == "group_zscore":
                view_rewards = group_zscore_view_rewards(self.args, samples, stream_view_name)
            else:
                view_rewards = [sample.get_reward_value(self.args, stream_view_name) for sample in samples]
            rewards_flat = torch.tensor(view_rewards, dtype=torch.float)
            rewards = rewards_flat.view(-1, self.args.n_samples_per_prompt)
            mean = rewards_flat.mean() if self.args.globalize_reward_mean else rewards.mean(dim=-1, keepdim=True)
            rewards = rewards - mean
            if self.args.grpo_std_normalization:
                std = rewards_flat.std() if self.args.globalize_reward_std else rewards.std(dim=-1, keepdim=True)
                # matches flow_grpo's `+ 1e-4` in both stat_tracking branches
                rewards = rewards / (std + 1e-4)
            view_rewards_by_stream_view[stream_view_name] = view_rewards
            rewards_by_stream_view[stream_view_name] = rewards.flatten().tolist()
        return view_rewards_by_stream_view, rewards_by_stream_view

    def _convert_samples_to_train_data(self, samples: list[Sample] | list[list[Sample]]):
        """
        Convert inference generated samples to training data.
        """
        # A full override replaces reward post-processing as well, so it returns from here
        if self.conversion.kind == "full":
            return self.conversion.fn(self.args, samples)

        view_rewards, rewards = self._post_process_rewards(samples)
        item_zscored = self.args.rm_item_normalization == "group_zscore"
        # raw_* is the reward curve people read, so it stays the raw weighted sum when the loss consumes z-scores
        raw_rewards = (
            {view: [sample.get_reward_value(self.args, view) for sample in samples] for view in view_rewards}
            if item_zscored
            else view_rewards
        )

        reward_stats: dict[str, Any] = {}
        is_multi_stream_view = len(raw_rewards) > 1
        for stream_view_name, stream_view_raw_rewards in raw_rewards.items():
            stream_view_rewards = rewards[stream_view_name]
            assert len(stream_view_raw_rewards) == len(samples) and len(stream_view_rewards) == len(samples)
            prefix = f"rollout/reward/{stream_view_name}/" if is_multi_stream_view else "rollout/reward/"
            if item_zscored:
                reward_stats.update(
                    _reward_stats_dict(
                        torch.tensor(view_rewards[stream_view_name], dtype=torch.float), f"{prefix}item_zscored_"
                    )
                )
            stream_view_prefix = f"{stream_view_name}/" if is_multi_stream_view else ""
            tag = f"reward stats:{stream_view_name}" if is_multi_stream_view else "reward stats"
            raw_t = torch.tensor(stream_view_raw_rewards, dtype=torch.float)
            norm_t = torch.tensor(stream_view_rewards, dtype=torch.float)
            reward_stats.update(
                _compute_shape_metrics(samples, stream_view_raw_rewards, stream_view_prefix=stream_view_prefix)
            )
            reward_stats.update(_reward_stats_dict(raw_t, f"{prefix}raw_"))
            reward_stats.update(_reward_stats_dict(norm_t, f"{prefix}norm_"))
            # Per-prompt (group) stats — meaningful for GRPO-style algorithms.
            if self.args.advantage_estimator == "grpo" and self.args.n_samples_per_prompt > 1:
                groups_raw = raw_t.view(-1, self.args.n_samples_per_prompt)
                reward_stats[f"{prefix}group_mean_avg"] = float(groups_raw.mean(dim=-1).mean())
                if groups_raw.shape[-1] > 1:
                    reward_stats[f"{prefix}group_std_avg"] = float(groups_raw.std(dim=-1, unbiased=False).mean())
            print(
                f"[{tag}] raw mean={raw_t.mean():.4f} std={raw_t.std():.4f} "
                f"min={raw_t.min():.4f} max={raw_t.max():.4f} | "
                f"normalized mean={norm_t.mean():.4f} std={norm_t.std():.4f} "
                f"min={norm_t.min():.4f} max={norm_t.max():.4f}",
                flush=True,
            )

        for key in sorted({key for sample in samples if isinstance(sample.reward, Mapping) for key in sample.reward}):
            values = [
                float(sample.reward[key])
                for sample in samples
                if isinstance(sample.reward, Mapping) and key in sample.reward
            ]
            reward_stats[f"rollout/reward/{key}_mean"] = float(np.mean(values))

        reward_stats["rollout/step"] = compute_rollout_step(self.args, self.rollout_id)
        tracking_utils.log(self.args, reward_stats, step_key="rollout/step")

        if tracking_utils.logs_rollout_media(self.args, self.rollout_id):
            # with the output store on, only the samples the rollout kept for media hold a tensor
            self._log_images_async(
                {
                    "rollout_media/sample_images": [
                        sample for sample in samples if isinstance(sample.generated_output, torch.Tensor)
                    ]
                },
                max_images=self.args.wandb_log_num_images,
                step_key="rollout/step",
                step_value=compute_rollout_step(self.args, self.rollout_id),
                reward_key=self.args.reward_key,
            )

        return self.conversion.fn(self.args, samples, rewards, view_rewards)

    def _log_images_async(self, *args, **kwargs) -> None:
        # mp4 encode + wandb upload take ~1min per log round; keep them off the train barrier
        thread = threading.Thread(target=self._log_images, args=args, kwargs=kwargs, daemon=True)
        thread.start()
        self._media_threads.append(thread)

    def _log_images(
        self,
        media_key_to_samples: dict[str, list[Sample]],
        *,
        max_images: int,
        step_key: str,
        step_value: int,
        reward_key: str | None,
        save_dir: str | None = None,
    ) -> None:
        """Log per-key sample image grids under their own media namespace.

        Caller decides whether to invoke (gating like ``--wandb-log-num-images``
        > 0 or rollout-side interval lives at the call site, not here). wandb
        media panels do not honor ``step_metric`` (they slide on the internal
        commit step), so panels pile up over a run — keeping them in their
        own namespace at least groups them in one UI section.

        With ``save_dir``, every sample's file is kept there, next to an ``index.jsonl`` of captions.
        """
        import json
        import os
        import tempfile

        import wandb

        with tempfile.TemporaryDirectory() as tmpdir:
            media_dir = save_dir or tmpdir
            os.makedirs(media_dir, exist_ok=True)
            log_dict: dict = {}
            index_rows = []
            for media_key, samples in media_key_to_samples.items():
                media = []
                for sample_index, s in enumerate(samples if save_dir else samples[:max_images]):
                    t = s.generated_output
                    if t is None or t.ndim != 4:
                        continue
                    reward = s.reward[reward_key] if reward_key else s.reward
                    caption = f"{str(s.prompt)[:160]} | reward={reward}"
                    stem = os.path.join(media_dir, f"{media_key.replace('/', '_')}_{sample_index}")
                    path = write_sample_media(s, stem)
                    index_rows.append(
                        {"file": os.path.basename(path), "prompt": s.prompt, "seed": s.seed, "reward": reward}
                    )
                    if sample_index >= max_images:
                        continue
                    if path.endswith(".mp4"):
                        media.append(wandb.Video(path, caption=caption, format="mp4", fps=s.video_fps))
                    else:
                        media.append(wandb.Image(path, caption=caption))
                if media:
                    log_dict[media_key] = media
            if save_dir is not None:
                with open(os.path.join(save_dir, "index.jsonl"), "w") as f:
                    f.writelines(json.dumps(row) + "\n" for row in index_rows)
            if not log_dict:
                return
            log_dict[step_key] = step_value
            tracking_utils.log(self.args, log_dict, step_key=step_key, is_media=True)

    def set_train_parallel_config(self, config: dict):
        self.train_parallel_config = config


def write_sample_media(sample: Sample, stem: str) -> str:
    """Write ``sample.generated_output`` as ``stem.mp4`` at its ``video_fps`` (with its audio track, if any) or
    ``stem.png``."""
    import imageio

    # generated_output is [C, F, H, W]; rescale to uint8 once.
    arr = sample.generated_output.float().cpu().numpy()
    if arr.max() <= 1.0 + 1e-3:
        arr = arr * 255.0
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[1] == 1:
        path = f"{stem}.png"
        imageio.imwrite(path, arr[:, 0, :, :].transpose(1, 2, 0))
        return path
    path = f"{stem}.mp4"
    frames = [arr[:, f, :, :].transpose(1, 2, 0) for f in range(arr.shape[1])]
    video_path = path if sample.generated_audio is None else f"{stem}.video.mp4"
    imageio.mimsave(video_path, frames, fps=sample.video_fps, codec="libx264", format="FFMPEG")
    if sample.generated_audio is not None:
        _mux_audio(video_path, sample.generated_audio, sample.audio_sample_rate, path)
        Path(video_path).unlink()
    return path


def _mux_audio(video_path: str, audio: torch.Tensor, sample_rate: int, path: str) -> None:
    import subprocess

    import imageio_ffmpeg

    # [C, L] waveform as interleaved float32 PCM on stdin.
    pcm = audio.float().clamp(-1, 1).t().contiguous().numpy().tobytes()
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-i",
            video_path,
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(audio.shape[0]),
            "-i",
            "pipe:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            path,
        ],
        input=pcm,
        check=True,
    )


def _microbatch_balancer(args) -> Callable[[list[list[dict]]], list[list[dict]]]:
    """balance_microbatches_by_cost by the family's train sequence length, over the optimizer steps of the train group
    that steps most often.

    Every other group's step must be a run of that group's steps: DMD2's critic steps --dmd2-critic-steps-per-rollout
    times and its student once, on the critic's last step, so keeping each critic step's samples keeps the student's.
    """
    num_steps = [
        compute_trainer_args(args, trainer).num_steps_per_rollout for trainer in compute_trainer_configs(args)
    ]
    finest = max(num_steps)
    if any(finest % steps for steps in num_steps):
        raise ValueError(
            f"--train-balance-microbatches-by-length needs the train groups' optimizer steps per rollout to nest, "
            f"got {num_steps}"
        )
    train_sequence_length = load_function(args.train_pipeline_config_path).train_sequence_length
    return functools.partial(
        balance_microbatches_by_cost,
        num_optim_steps_per_rollout=finest,
        micro_batch_size=args.micro_batch_size,
        cost=lambda pair: train_sequence_length(pair["denoising_env"].pos_cond_kwargs),
    )


def init_rollout_engines(args, pg, all_rollout_engines):
    if args.train_only:
        return 0

    num_gpu_per_engine = min(args.rollout_num_gpus_per_engine, args.num_gpus_per_node)
    num_engines = args.rollout_num_gpus // num_gpu_per_engine
    assert len(all_rollout_engines) == num_engines

    pg, reordered_bundle_indices, reordered_gpu_ids = pg

    # use diffusion SGLang rollout engines for miles diffusion
    RolloutRayActor = ray.remote(SGLangDiffusionEngine)

    rollout_engines = []
    for i in range(num_engines):
        if all_rollout_engines[i] is not None:
            continue

        num_gpus = ROLLOUT_ENGINE_GPU
        num_cpus = num_gpus

        # Get the base GPU ID from placement group
        base_gpu_id = int(reordered_gpu_ids[i * num_gpu_per_engine])

        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=pg,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=reordered_bundle_indices[i * num_gpu_per_engine],
        )

        env_vars = {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST} | {
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
            "SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK": "true",
            "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "true",
            "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "true",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "false",
        }
        if rollout_merges_lora(args):
            # Merge in the train forward dtype, not fp32, to cut train/rollout consistency error.
            env_vars["SGLANG_DIFFUSION_LORA_MERGE_FP32"] = "1" if args.diffusion_forward_dtype == "fp32" else "0"

        rollout_engine = RolloutRayActor.options(
            num_cpus=num_cpus,
            num_gpus=num_gpus,
            scheduling_strategy=scheduling_strategy,
            runtime_env={
                "env_vars": env_vars,
            },
        ).remote(args, rank=i, base_gpu_id=base_gpu_id)

        rollout_engines.append((i, rollout_engine))
        all_rollout_engines[i] = rollout_engine

    num_new_engines = len(rollout_engines)

    if num_new_engines == 0:
        return num_new_engines

    addr_and_ports = _allocate_rollout_engine_addr_and_ports_normal(
        args=args, num_engines=num_engines, rollout_engines=rollout_engines
    )

    # TODO: don't ray.get here to overlap train actor init with rollout engine init.
    # somehow if we don't sync here, the --debug-rollout-only mode will crash.
    init_handles = [engine.init.remote(**(addr_and_ports[rank])) for rank, engine in rollout_engines]
    ray.get(init_handles)

    return num_new_engines


def _allocate_rollout_engine_addr_and_ports_normal(*, args, num_engines, rollout_engines):
    # get ports
    # there are 4 ports we need to allocate
    # 1. server port
    # 2. nccl port
    # 3. dist_init_addr port
    # 4. other ports for dp_attention, which is of size 4 + dp_size
    num_engines_per_node = max(
        1, min(args.num_gpus_per_node, args.rollout_num_gpus) // args.rollout_num_gpus_per_engine
    )
    addr_and_ports = [{} for _ in range(num_engines)]

    visited_nodes = set()
    for rank, engine in rollout_engines:
        if rank // num_engines_per_node in visited_nodes:
            continue
        visited_nodes.add(rank // num_engines_per_node)
        # TODO: currently when restarting engines, we will set port for all engines on this node starting with this rank.
        # e.g. for 8 gpus, if we are restarting engine on gpu 3, we will set port for engine 3,4,5,6,7 on this node.
        num_engines_on_this_node = num_engines_per_node - (rank % num_engines_per_node)

        def get_addr_and_ports(engine):
            # use small ports to prevent ephemeral port between 32768 and 65536.
            # also, ray uses port 10002-19999, thus we avoid near-10002 to avoid racing condition.
            # Mooncake's transfer engine binds its RPC and TCP ports at random in 15000-17000 (one client
            # per engine, rollout manager and trainer with --use-output-store), and sglang-d binds its
            # offline-job broker on port + 1, so the engine ports start above that range.
            start_port = 17001

            def port(consecutive=1):
                nonlocal start_port
                _, port = ray.get(
                    engine._get_current_node_ip_and_free_port.remote(
                        start_port=start_port,
                        consecutive=consecutive,
                    )
                )
                start_port = port + consecutive
                return port

            def addr():
                addr, _ = ray.get(engine._get_current_node_ip_and_free_port.remote())
                return addr

            return addr, port

        get_addr, get_port = get_addr_and_ports(engine)

        for i in range(num_engines_on_this_node):
            current_rank = rank + i
            addr_and_ports[current_rank]["host"] = get_addr()
            addr_and_ports[current_rank]["port"] = get_port()
            addr_and_ports[current_rank]["nccl_port"] = get_port()

        if args.rollout_num_gpus_per_engine > args.num_gpus_per_node:
            num_node_per_engine = args.rollout_num_gpus_per_engine // args.num_gpus_per_node
            if rank % num_node_per_engine == 0:
                # this is the first node in the engine, we need to allocate the dist_init_addr port
                dist_init_addr = f"{_wrap_ipv6(get_addr())}:{get_port(30 + args.sglang_dp_size)}"
                for i in range(num_node_per_engine):
                    addr_and_ports[rank + i]["dist_init_addr"] = dist_init_addr
                    addr_and_ports[rank + i]["node_rank"] = i
        else:
            for i in range(num_engines_on_this_node):
                addr_and_ports[rank + i]["dist_init_addr"] = f"{get_addr()}:{get_port(30 + args.sglang_dp_size)}"

    for i, _ in rollout_engines:
        for key in ["port", "nccl_port", "dist_init_addr"]:
            assert key in addr_and_ports[i], f"Engine {i} {key} is not set."
        logger.info(f"Ports for engine {i}: {addr_and_ports[i]}")

    return addr_and_ports


def _start_router(args):
    """start sgl router and miles router"""
    if args.sglang_router_ip is not None:
        return

    args.sglang_router_ip = _wrap_ipv6(get_host_info()[1])
    if args.sglang_router_port is None:
        args.sglang_router_port = find_available_port(random.randint(3000, 4000))

    if args.use_miles_router:
        from miles.router.router import run_router

        router_args = args
    else:
        raise RuntimeError("Miles-diffusion only supports miles router for now")

    process = multiprocessing.Process(
        target=run_router,
        args=(router_args,),
    )
    process.daemon = True  # Set the process as a daemon
    process.start()
    # Wait 3 seconds
    time.sleep(3)
    assert process.is_alive()
    logger.info(f"Router launched at {args.sglang_router_ip}:{args.sglang_router_port}")


def _log_eval_rollout_data(rollout_id, args, data, extra_metrics: dict[str, Any] | None = None):
    if args.custom_eval_rollout_log_function_path is not None:
        custom_log_func = load_function(args.custom_eval_rollout_log_function_path)
        if custom_log_func(rollout_id, args, data, extra_metrics):
            return

    log_dict = extra_metrics or {}
    stream_view_names = tuple(args.reward_weights_by_stream_view)
    for key in data.keys():
        rewards = data[key]["rewards"]
        if rewards and not isinstance(rewards[0], Mapping):
            log_dict[f"eval/{key}"] = sum(rewards) / len(rewards)
        elif rewards and len(stream_view_names) == 1:
            sole_view = stream_view_names[0]
            log_dict[f"eval/{key}"] = sum(float(r[sole_view]) for r in rewards) / len(rewards)
        if (samples := data[key].get("samples")) is not None:
            log_dict |= dict_add_prefix(compute_metrics_from_samples(args, samples), f"eval/{key}/")
            for name in sorted(
                {name for sample in samples if isinstance(sample.reward, Mapping) for name in sample.reward}
            ):
                values = [
                    float(sample.reward[name])
                    for sample in samples
                    if isinstance(sample.reward, Mapping) and name in sample.reward
                ]
                log_dict[f"eval/{key}/{name}"] = sum(values) / len(values)
    logger.info(f"eval {rollout_id}: {log_dict}")

    step = compute_rollout_step(args, rollout_id)
    log_dict["eval/step"] = step
    tracking_utils.log(args, log_dict, step_key="eval/step")

    return log_dict


def _log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    if args.custom_rollout_log_function_path is not None:
        custom_log_func = load_function(args.custom_rollout_log_function_path)
        if custom_log_func(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
            return

    if args.load_debug_rollout_data:
        return

    log_dict = {**(rollout_extra_metrics or {})}
    log_dict |= dict_add_prefix(compute_metrics_from_samples(args, samples), "rollout/")
    log_dict |= dict_add_prefix(compute_perf_metrics_from_samples(args, samples, rollout_time), "perf/")
    logger.info(f"perf {rollout_id}: {log_dict}")
    step = compute_rollout_step(args, rollout_id)
    log_dict["rollout/step"] = step
    tracking_utils.log(args, log_dict, step_key="rollout/step")


def compute_metrics_from_samples(args, samples):
    log_dict = {}
    log_dict |= _compute_zero_std_metrics(args, samples)
    return log_dict


def _compute_shape_metrics(
    samples: list[Sample],
    raw_rewards: list[float],
    *,
    stream_view_prefix: str = "",
) -> dict[str, float]:
    """Per-resolution and per-frame-count mean reward and sample count for samples whose shape was drawn."""
    scored = list(zip(samples, raw_rewards, strict=True))
    log_dict: dict[str, float] = {}
    for prefix, label in (
        (
            f"rollout/resolution/{stream_view_prefix}".rstrip("/"),
            lambda s: None if s.height is None or s.width is None else f"{s.height}x{s.width}",
        ),
        (f"rollout/num_frames/{stream_view_prefix}".rstrip("/"), lambda s: s.num_frames),
    ):
        labeled = [(s, r) for s, r in scored if label(s) is not None]
        for value, pairs in group_by(labeled, lambda pair, label=label: label(pair[0])).items():
            rewards = [reward for _, reward in pairs]
            log_dict[f"{prefix}/{value}_reward_mean"] = sum(rewards) / len(rewards)
            log_dict[f"{prefix}/{value}_num_samples"] = len(rewards)
    return log_dict


def _reward_stats_dict(tensor: torch.Tensor, prefix: str) -> dict:
    """Summarize a flat reward tensor to scalar stats under `<prefix>*`."""
    if tensor.numel() == 0:
        return {}
    return {
        f"{prefix}mean": float(tensor.mean()),
        f"{prefix}std": float(tensor.std(unbiased=False)) if tensor.numel() > 1 else 0.0,
        f"{prefix}min": float(tensor.min()),
        f"{prefix}max": float(tensor.max()),
        f"{prefix}median": float(tensor.median()),
        f"{prefix}num_samples": float(tensor.numel()),
    }


def compute_perf_metrics_from_samples(args, samples, rollout_time):
    non_generation_time = [sample.non_generation_time for sample in samples]

    log_dict = {}
    log_dict["rollout_time"] = rollout_time
    if max(non_generation_time) > 0:
        log_dict |= dict_add_prefix(compute_statistics(non_generation_time), "non_generation_time/")

    parser_depths = [s.parser_max_queue_depth for s in samples if s.parser_max_queue_depth is not None]
    if parser_depths:
        log_dict["parser_max_queue_depth"] = max(parser_depths)
    reward_depths = [s.reward_max_queue_depth for s in samples if s.reward_max_queue_depth]
    for name in sorted({name for depths in reward_depths for name in depths}):
        log_dict[f"reward_max_queue_depth_{name}"] = max(depths[name] for depths in reward_depths if name in depths)

    return log_dict


def _compute_zero_std_metrics(args, all_samples: list[Sample]):
    all_sample_groups = group_by(all_samples, lambda sample: sample.group_index)
    target_stream_views = tuple(args.reward_weights_by_stream_view)
    is_multi_stream_view = len(target_stream_views) > 1

    metrics: dict[str, int] = {}
    for stream_view_name in target_stream_views:
        prefix = f"zero_std/{stream_view_name}/count_" if is_multi_stream_view else "zero_std/count_"
        zero_std_values: list[str] = []
        for sample_group in all_sample_groups.values():
            if not sample_group:
                continue
            rewards = [sample.get_reward_value(args, stream_view_name) for sample in sample_group]
            if all(rewards[0] == reward_value for reward_value in rewards):
                zero_std_values.append(str(round(rewards[0], 1)))
        for reward_str, items in group_by(zero_std_values).items():
            metrics[f"{prefix}{reward_str}"] = len(items)
    return metrics
