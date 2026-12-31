import logging
from argparse import Namespace
from contextlib import nullcontext
from typing import Any

import ray
import torch
import torch.distributed as dist

from miles.ray.train_actor import TrainRayActor
from miles.utils import tracking_utils, train_metric_utils
from miles.utils.context_utils import with_defer
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.memory_utils import clear_memory, print_memory
from miles.utils.metric_buffer import MetricBuffer
from miles.utils.metric_utils import compute_rollout_step
from miles.utils.output_store import connect_output_store, materialize_stored_tensors, mooncake_client
from miles.utils.ray_utils import Box
from miles.utils.timer import Timer, inverse_timer, timer
from miles.utils.tracking_utils import init_tracking
from miles.utils.train_data_utils import (
    build_microbatch_schedule,
    check_single_shape,
    validate_same_microbatch_counts_across_train_ranks,
    validate_sample_aligned_windows,
)

from . import checkpoint
from .decoder_hub import create_trainer_decoder
from .device_move import move_model, move_optimizer, sleep_frozen_model, wake_up_frozen_model
from .diffusion_update_weight_utils import (
    DiffusionUpdateWeightFromDistributed,
    DiffusionUpdateWeightFromTensor,
    DiffusionUpdateWeightFromTensorLoRA,
    DiffusionUpdateWeightFromTensorLoRAIPC,
    DiffusionUpdateWeightLoRADistributed,
)
from .ema import EMAOptimizer, reshard_model
from .gradients import average_expert_grads, clip_grad_norm
from .input_dtype_policy import InputDtypes
from .loss_hub import DiffusionLossContext, PreparedBatches, get_loss_hooks
from .lr_scheduler import get_lr_scheduler
from .metrics import new_metric_buffer
from .mixed_precision import parse_dtype_from_str
from .model_loader import eval_mode_context, load_fsdp_models
from .parallel import create_fsdp_parallel_state
from .trainer_rollout import TrainerRolloutResult, run_trainer_rollout_denoise

logger = logging.getLogger(__name__)


def _compute_noise_pred(
    train_pipeline_config: Any,
    input_dtypes: InputDtypes,
    forward_dtype: torch.dtype,
    model: torch.nn.Module,
    batch_in: Any,
) -> dict[str, torch.Tensor]:
    """Single forward boundary shared by training stages and trainer-side rollout denoising."""
    with torch.autocast(
        "cuda",
        dtype=forward_dtype,
        enabled=forward_dtype != torch.float32 and train_pipeline_config.enable_autocast,
    ):
        return train_pipeline_config.compute_noise_pred(
            model=model,
            **batch_in.model_inputs(input_dtypes),
            use_cfg=batch_in.use_cfg,
            cfg_batching=batch_in.cfg_batching,
            guidance_scale=batch_in.guidance_scale,
            true_cfg_scale=batch_in.true_cfg_scale,
        )


def _enable_deterministic_training(args: Namespace) -> None:
    """Train-actor deterministic mode. NCCL/CUBLAS env is set at spawn (actor_group);
    here we set the torch-runtime knobs."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only=False is required: SDPA's deterministic backward is gated on
    # !warnOnly (aten attention_backward.cu), so warn_only=True is a no-op on native.
    torch.use_deterministic_algorithms(True, warn_only=False)


class FSDPTrainRayActor(TrainRayActor):
    """FSDP training actor for diffusion GRPO.

    Loads only the DiT (transformer) from a diffusers pipeline, wraps it with
    FSDP, and trains with a PPO-clipped objective aligned with flow GRPO.
    """

    @with_defer(lambda: Timer().start("train_wait"))
    def init(self, args: Namespace, role: str, with_ref: bool = False) -> int:  # type: ignore[override]
        super().init(args, role, with_ref)

        if args.deterministic_mode:
            _enable_deterministic_training(args)

        self.parallel_state = create_fsdp_parallel_state(args)
        torch.manual_seed(args.seed)

        # Offline dashboard: record Timer phases + (rank 0) NVML GPU util when explicitly enabled.
        from miles.dashboard import hooks

        hooks.register_train_actor(args, role)

        self.train_parallel_config = {
            "dp_size": self.parallel_state.get_mesh("dp").size(),
        }

        if self.args.debug_rollout_only:
            return 0

        if dist.get_rank() == 0:
            init_tracking(args, primary=False)

        if self.args.start_rollout_id is None:
            self.args.start_rollout_id = 0

        # Alive as long as the actor: the store keeps this node's objects in the memory it lends.
        self._output_store_segment = (
            mooncake_client(args, global_segment_size=args.output_store_global_segment_size, local_buffer_size=0)
            if args.use_output_store and self._rank % args.num_gpus_per_node == 0
            else None
        )
        self._output_store = connect_output_store(args) if args.use_output_store else None
        self._forward_dtype = parse_dtype_from_str(args.diffusion_forward_dtype)

        from miles.utils.misc import load_function

        self.train_pipeline_config = load_function(args.train_pipeline_config_path)()
        self.train_pipeline_config.configure(args)
        # The family's boundary dtypes, resolved once; every stage's inputs are cast with them as they are sent.
        self._input_dtypes = InputDtypes.resolve(self.train_pipeline_config.input_dtype_policy, self._forward_dtype)
        self.model_backend = load_function(args.model_backend_path)(self.train_pipeline_config)
        if args.deterministic_mode:
            # flash-attn is opaque to torch's determinism flag; backends patch their own dispatch.
            self.model_backend.enable_deterministic_attention(args.fsdp_attention_backend)
        self.models = load_fsdp_models(
            args,
            self.model_backend,
            self.train_pipeline_config,
            self.parallel_state,
            checkpoint_path=args.hf_checkpoint,
            lora_adapter_paths=args.lora_adapter_paths,
            trainable=True,
            cpu_offload=args.fsdp_cpu_offload,
        )
        self.reference_models = {}
        if args.ref_load is not None:
            self.reference_models = load_fsdp_models(
                args,
                self.model_backend,
                self.train_pipeline_config,
                self.parallel_state,
                checkpoint_path=args.ref_load,
                lora_adapter_paths=args.ref_lora_adapter_paths,
                cpu_offload=args.ref_cpu_offload,
            )
        self.teacher_models = {}
        # A group without --teacher-load runs no teacher: under dmd2, the actor's.
        self.teacher_is_lora_base = args.teacher_from_lora_base and args.teacher_load is not None
        if self.teacher_is_lora_base:
            for module_name, model in self.models.items():
                trained_base_parameter_names = [
                    name
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad and "lora_" not in name
                ]
                assert not trained_base_parameter_names, (
                    f"--teacher-from-lora-base: {module_name} trains its base parameters {trained_base_parameter_names}, "
                    "which the teacher's forward reads"
                )
        elif args.teacher_load is not None:
            self.teacher_models = load_fsdp_models(
                args,
                self.model_backend,
                self.train_pipeline_config,
                self.parallel_state,
                checkpoint_path=args.teacher_load,
                lora_adapter_paths=args.teacher_lora_adapter_paths,
                cpu_offload=args.teacher_cpu_offload,
            )
        # A natively CPU-offloaded model never sleeps: its parameters stay on the host and its buffers on the GPU.
        self.actor_models_to_sleep = [] if args.fsdp_cpu_offload else list(self.models.values())
        self.frozen_models_to_sleep = [
            model
            for models, cpu_offload in (
                (self.reference_models, args.ref_cpu_offload),
                (self.teacher_models, args.teacher_cpu_offload),
            )
            if not cpu_offload
            for model in models.values()
        ]
        # Reference and teacher weights never change, so each sleep points them back at the host copies kept at wake.
        self.frozen_parameter_host_copies_by_model = {model: {} for model in self.frozen_models_to_sleep}

        # Force a sync to ensure sharding is complete and old memory is freed.
        torch.cuda.synchronize()
        clear_memory()

        if len(self.models) == 1:
            self.model = next(iter(self.models.values()))
        else:
            self.model = torch.nn.ModuleDict(self.models)

        self.sde_backends = {
            stream_name: load_function(path)() for stream_name, path in args.sde_step_backend_path.items()
        }
        self.loss_hooks = get_loss_hooks(args, role)

        if args.optimizer == "adam":
            self.optimizer = torch.optim.AdamW(
                (p for p in self.model.parameters() if p.requires_grad),
                lr=args.lr,
                betas=(args.adam_beta1, args.adam_beta2),
                eps=args.adam_eps,
                weight_decay=args.weight_decay,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {args.optimizer}")

        # fp16 policy gradients are small enough to underflow without scaling.
        # ShardedGradScaler keeps the found_inf decision synchronized across
        # FSDP ranks; it is a no-op for bf16/fp32.
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

        self.scaler = ShardedGradScaler(
            enabled=(self._forward_dtype == torch.float16),
        )

        self.lr_scheduler = get_lr_scheduler(args, self.optimizer)
        self.global_step = 0
        self.micro_step = 0

        self.ema_optimizer = None
        if args.use_ema:
            self.ema_optimizer = EMAOptimizer(
                self.model,
                decay=args.ema_decay_init,
                uprate=args.ema_decay_ramp,
                uphold=args.ema_decay_max,
                flat_steps=args.ema_decay_flat_steps,
                keep_previous=args.async_exact_resume,
            )
        checkpoint_payload = checkpoint.load(self)

        # sglang-d now supports /update_weights_from_tensor (PR #20464).
        from miles.utils.arguments import rollout_skips_dit

        if self.args.train_only or rollout_skips_dit(self.args):
            self.weight_updater = None
        elif self.args.use_lora:
            if self.args.colocate:
                if self.args.lora_ipc_weight_sync:
                    updater = DiffusionUpdateWeightFromTensorLoRAIPC
                else:
                    updater = DiffusionUpdateWeightFromTensorLoRA
            else:
                updater = DiffusionUpdateWeightLoRADistributed
            self.weight_updater = updater(self.args, self.models)
        elif self.args.colocate:
            self.weight_updater = DiffusionUpdateWeightFromTensor(self.args, self.models)
        else:
            self.weight_updater = DiffusionUpdateWeightFromDistributed(self.args, self.models)

        checkpoint.finalize_load(self, checkpoint_payload)
        self._actor_weights_on_gpu = True
        self._ema_on_gpu = self.ema_optimizer is not None and not self.args.fsdp_cpu_offload
        self._train_state_on_gpu = True
        self._trainer_decoder = None

        if self.args.offload_train:
            self.sleep()

        return self.args.start_rollout_id

    @timer
    def sleep(self) -> None:
        if not self.args.offload_train:
            return

        print_memory("before sleep DiT")
        self.optimizer.zero_grad(set_to_none=True)

        if self._actor_weights_on_gpu:
            for model in self.actor_models_to_sleep:
                move_model(model, "cpu")
            self._actor_weights_on_gpu = False
        if self._train_state_on_gpu:
            for model in self.frozen_models_to_sleep:
                sleep_frozen_model(model, self.frozen_parameter_host_copies_by_model[model])
            move_optimizer(self.optimizer, "cpu")
            self._train_state_on_gpu = False
        if self._ema_on_gpu and self.ema_optimizer is not None:
            move_optimizer(self.ema_optimizer, "cpu")
            self._ema_on_gpu = False
        clear_memory()
        dist.barrier(group=get_gloo_group())
        print_memory("after sleep DiT")

    @timer
    def wake_up(self) -> None:
        if not self.args.offload_train:
            return

        if not self._actor_weights_on_gpu:
            for model in self.actor_models_to_sleep:
                move_model(model, "cuda")
            self._actor_weights_on_gpu = True
        if not self._train_state_on_gpu:
            for model in self.frozen_models_to_sleep:
                wake_up_frozen_model(model, self.frozen_parameter_host_copies_by_model[model])
            if not self.args.fsdp_cpu_offload:
                move_optimizer(self.optimizer, "cuda")
            self._train_state_on_gpu = True
        if self.ema_optimizer is not None and not self._ema_on_gpu and not self.args.fsdp_cpu_offload:
            move_optimizer(self.ema_optimizer, "cuda")
            self._ema_on_gpu = True
        dist.barrier(group=get_gloo_group())
        print_memory("after wake_up DiT")

    @timer
    def _wake_up_for_rollout(self) -> None:
        """Wake only actor DiT weights (and EMA if `--rollout-weights ema`), leaving optimizer/teacher/ref on CPU."""
        if not self.args.offload_train:
            return
        moved = False
        if not self._actor_weights_on_gpu:
            for model in self.actor_models_to_sleep:
                move_model(model, "cuda")
            self._actor_weights_on_gpu = True
            moved = True
        if (
            self.args.rollout_weights == "ema"
            and self.ema_optimizer is not None
            and not self._ema_on_gpu
            and not self.args.fsdp_cpu_offload
        ):
            move_optimizer(self.ema_optimizer, "cuda")
            self._ema_on_gpu = True
            moved = True
        if moved:
            dist.barrier(group=get_gloo_group())

    @timer
    def _sleep_after_rollout(self) -> None:
        if not self.args.offload_train:
            return
        if self._actor_weights_on_gpu:
            for model in self.actor_models_to_sleep:
                move_model(model, "cpu")
            self._actor_weights_on_gpu = False
        if self._ema_on_gpu and self.ema_optimizer is not None and not self._train_state_on_gpu:
            move_optimizer(self.ema_optimizer, "cpu")
            self._ema_on_gpu = False
        clear_memory()
        dist.barrier(group=get_gloo_group())

    @timer
    def _decode_trainer_rollout_batch(
        self,
        local_tasks: list,
        results: list[TrainerRolloutResult],
        final_latents_by_sample: dict[int, dict[str, torch.Tensor]],
        *,
        device: torch.device,
        clear_cache: bool = True,
    ) -> None:
        """Lazily load and run the family VAE decoder once per batch (CPU -> GPU -> CPU)."""
        task_by_index = {task.sample_index: task for task in local_tasks}
        decode_entries: list[tuple[TrainerRolloutResult, Any, dict[str, torch.Tensor]]] = []
        for result in results:
            task = task_by_index[result.sample_index]
            if task.decode_media:
                decode_entries.append((result, task, final_latents_by_sample[result.sample_index]))
        if not decode_entries:
            return
        if self._trainer_decoder is None:
            self._trainer_decoder = create_trainer_decoder(self.args)
        decoded_outputs = self._trainer_decoder.decode_batch(
            [(task, latents) for _res, task, latents in decode_entries],
            device=device,
            video_dtype=self.args.rollout_video_dtype,
            clear_cache=clear_cache,
        )
        for (result, _task, _latents), (media, elapsed_s) in zip(decode_entries, decoded_outputs, strict=True):
            result.generated_output = media.visual
            result.generated_audio = media.audio
            result.audio_sample_rate = media.audio_sample_rate
            result.decode_time_s = elapsed_s

    @timer
    def rollout_denoise(
        self,
        dp_shard_refs: list[Any],
        fallback_box: Box,
        *,
        offload_after: bool = True,
    ) -> list[TrainerRolloutResult] | None:
        """Denoise this DP group's rollout tasks on the FSDP actor model in strict cross-rank lockstep."""
        dp_rank = self.parallel_state.dp_rank
        sp_rank = self.parallel_state.sp_rank
        local_tasks = ray.get(dp_shard_refs[dp_rank])
        fallback_task = ray.get(fallback_box.inner) if not local_tasks else None
        if self.args.use_output_store:
            materialize_stored_tensors(local_tasks, store=self._output_store)
            if fallback_task is not None:
                materialize_stored_tensors(fallback_task, store=self._output_store)

        device = torch.device("cuda", torch.cuda.current_device())
        self._wake_up_for_rollout()
        ema_ctx = (
            self.ema_optimizer.use_weights(self.model)
            if self.args.rollout_weights == "ema" and self.ema_optimizer is not None
            else nullcontext()
        )
        eval_contexts = [eval_mode_context(model) for model in self.models.values()]
        try:
            with torch.no_grad(), ema_ctx:
                for ctx_mgr in eval_contexts:
                    ctx_mgr.__enter__()
                try:
                    results, final_latents_by_sample = run_trainer_rollout_denoise(
                        local_tasks=local_tasks,
                        fallback_task=fallback_task,
                        args=self.args,
                        models=self.models,
                        train_pipeline_config=self.train_pipeline_config,
                        sde_backends=self.sde_backends,
                        compute_noise_pred_fn=lambda model, batch_in: _compute_noise_pred(
                            self.train_pipeline_config, self._input_dtypes, self._forward_dtype, model, batch_in
                        ),
                        device=device,
                        distributed=True,
                        return_final_latents=True,
                    )
                finally:
                    for ctx_mgr in reversed(eval_contexts):
                        ctx_mgr.__exit__(None, None, None)
        finally:
            if offload_after:
                # Sleep actor DiT BEFORE waking VAE so peak GPU memory is max(DiT, VAE), not DiT + VAE.
                self._sleep_after_rollout()

        # Decode on sp_rank == 0 only (every SP rank holds the same full final latents, avoiding redundant work).
        # When offload_after is False, keep the CUDA caching-allocator pool warm so VAE decode reuses freed
        # FSDP scratch blocks and the next wave / train() avoids expandable-segment unmap/remap overhead.
        any_decode = any(task.decode_media for task in local_tasks)
        try:
            if any_decode and sp_rank == 0:
                self._decode_trainer_rollout_batch(
                    local_tasks,
                    results,
                    final_latents_by_sample,
                    device=device,
                    clear_cache=offload_after,
                )
        finally:
            # Ensure every rank clears the barrier even if a decoding rank raises, so sibling ranks never deadlock.
            dist.barrier(group=get_gloo_group())

        return results if sp_rank == 0 else None

    def save_model(self, rollout_id: int, force_sync: bool = False) -> None:  # type: ignore[override]
        if self.args.save is None:
            return
        checkpoint.save(self, iteration=rollout_id)

    @timer
    def update_weights(self, previous_ema: bool = False) -> None:  # type: ignore[override]
        """Push the rollout weights; ``previous_ema`` pushes the EMA before the latest step (async resume)."""
        if self.args.train_only or self.args.debug_rollout_only:
            return

        if self.weight_updater is None:
            dist.barrier(group=get_gloo_group())
            return

        rollout_engines, rollout_engine_lock, num_new_engines = ray.get(
            self.rollout_manager.get_rollout_engines_and_lock.remote()
        )
        if num_new_engines > 0:
            self.weight_updater.connect_rollout_engines(rollout_engines, rollout_engine_lock)
            dist.barrier(group=get_gloo_group())
            if dist.get_rank() == 0:
                ray.get(self.rollout_manager.clear_num_new_engines.remote())

        rollout_weight_context = (
            self.ema_optimizer.use_weights(self.model, previous=previous_ema)
            if self.args.rollout_weights == "ema"
            else nullcontext()
        )
        with rollout_weight_context:
            self.weight_updater.update_weights()
        clear_memory()

    def _metric_role_tag(self) -> str:
        # Upstream miles tags the train metrics of non-actor trainers, e.g. train/critic-loss.
        return "" if self.role == "actor" else f"{self.role}-"

    def _log_metrics(self, rollout_id: int, log_dict: dict[str, float], step: int) -> None:
        """Emit already-reduced metrics; every DP group computed the same values."""
        if dist.get_rank() != 0:
            return
        log_dict[f"train/{self._metric_role_tag()}lr"] = float(self.optimizer.param_groups[0]["lr"])
        log_dict["train/epoch"] = float(rollout_id)
        log_dict["rollout/step"] = compute_rollout_step(self.args, rollout_id)
        log_dict["train/step"] = float(step)
        tracking_utils.log(self.args, log_dict, step_key="train/step")

        logger.info(
            f"[train step {int(step)}] rollout={rollout_id} "
            + " ".join(
                f"{k}={v:.6e}"
                for k, v in sorted(log_dict.items())
                if k not in ("train/epoch", "rollout/step", "train/step")
            )
        )

    def train(self, rollout_id: int, rollout_data_ref, external_data) -> Any:  # type: ignore[override]
        if self.args.offload_train:
            self.wake_up()

        with inverse_timer("train_wait"), timer("train"):
            rollout_data = ray.get(rollout_data_ref[self.parallel_state.get_mesh("dp").get_local_rank()].inner)
            if self.args.debug_rollout_only:
                return
            if self.args.use_output_store:
                materialize_stored_tensors(rollout_data["train_data"], store=self._output_store)
            external_data = {role: ray.get(box.inner) for role, box in external_data.items()}
            train_output = self._train_core(
                rollout_id=rollout_id, rollout_data=rollout_data, external_data=external_data
            )
            if self.ema_optimizer is not None:
                self.ema_optimizer.step(self.global_step)

        train_metric_utils.log_perf_data_raw(
            rollout_id=rollout_id,
            args=self.args,
            is_primary_rank=dist.get_rank() == 0,
        )
        # Boxed like the rollout shards: the driver's ray.get on this task only waits, the payload stays in the
        # object store until the paired rank of a later group reads it.
        return Box(ray.put(train_output))

    def _train_core(self, rollout_id: int, rollout_data, external_data: dict[str, Any]) -> Any:
        """Run the shared diffusion training loop."""
        device = torch.device("cuda", torch.cuda.current_device())

        train_pairs: list = rollout_data["train_data"]
        if not train_pairs:
            raise ValueError("rollout_data['train_data'] is empty")

        loss_ctx = DiffusionLossContext(
            models=self.models,
            reference_models=self.reference_models,
            train_pipeline_config=self.train_pipeline_config,
            sde_backends=self.sde_backends,
            args=self.args,
            forward_dtype=self._forward_dtype,
            device=device,
            rollout_id=rollout_id,
            dp_rank=self.parallel_state.dp_rank,
            external_data=external_data,
        )
        if self.loss_hooks.train_input is not None:
            train_pairs = self.loss_hooks.train_input(loss_ctx, train_pairs)
        train_output_inputs: list = []  # one list per train call

        num_pairs = len(train_pairs)

        # ------------- Micro-batch schedule -------------
        num_optim_steps_per_rollout = self.args.num_steps_per_rollout
        if num_pairs % num_optim_steps_per_rollout != 0:
            raise ValueError(
                f"num_pairs_shard={num_pairs} not divisible by " f"num_steps_per_rollout={num_optim_steps_per_rollout}"
            )
        num_pairs_per_optim_step = num_pairs // num_optim_steps_per_rollout
        micro_bs = self.args.micro_batch_size
        if micro_bs <= 0:
            raise ValueError(f"micro_batch_size must be positive, got {micro_bs}")
        microbatch_schedule = build_microbatch_schedule(
            num_pairs_per_optim_step=num_pairs_per_optim_step,
            num_optim_steps_per_rollout=num_optim_steps_per_rollout,
            micro_batch_size=micro_bs,
        )
        validate_same_microbatch_counts_across_train_ranks(
            microbatch_schedule=microbatch_schedule,
            parallel_state=self.parallel_state,
        )
        if self.args.loss_type == "nft":
            validate_sample_aligned_windows(
                train_pairs=train_pairs,
                microbatch_schedule=microbatch_schedule,
            )

        # ------------- Recompute old log-probs (impl-consistent PPO ratio) -------------
        # Also for a loss whose hooks ask for the pass: its formula stores there what it reads from these weights.
        recompute_old = self.args.diffusion_recompute_old_log_prob or self.loss_hooks.recompute_old
        if recompute_old:
            with timer("recompute_old_log_prob"), torch.no_grad():
                # write_old_log_prob returns before recording; this is never reduced.
                unused_metrics = new_metric_buffer(
                    self.parallel_state.dp_group,
                    device,
                    self.models,
                    sigma_buckets=self.args.log_loss_sigma_bucket,
                )
                # Skip window 0: its training forward runs on the same pre-update weights and doubles as the recompute.
                # Each later window's micro-batches get the ids and step index of their training forwards.
                microbatch_id = len(microbatch_schedule[0])
                for optim_step_idx, microbatch_ranges in enumerate(microbatch_schedule[1:], 1):
                    legacy_pad_to_len = self._maybe_legacy_window_pad_len(train_pairs, microbatch_ranges)
                    for pair_lo, pair_hi in microbatch_ranges:
                        self._forward_train_pair_batch(
                            loss_ctx,
                            train_pairs[pair_lo:pair_hi],
                            microbatch_id=microbatch_id,
                            optim_step_idx=optim_step_idx,
                            train_output_inputs=train_output_inputs,
                            metrics=unused_metrics,
                            pad_to_len=legacy_pad_to_len,
                            write_old_log_prob=True,
                        )
                        microbatch_id += 1

        # ------------- Forward / Backward -------------
        with timer("actor_train"):
            microbatch_id = 0
            for optim_step_idx, microbatch_ranges in enumerate(microbatch_schedule):
                self.optimizer.zero_grad(set_to_none=True)

                old_log_prob_from_new = recompute_old and optim_step_idx == 0

                num_local_pairs = sum(pair_hi - pair_lo for pair_lo, pair_hi in microbatch_ranges)

                # LEGACY 2D parity: pad cond to the whole-window width. TODO: remove with legacy 2D path.
                legacy_pad_to_len = self._maybe_legacy_window_pad_len(train_pairs, microbatch_ranges)

                metrics = new_metric_buffer(
                    self.parallel_state.dp_group,
                    device,
                    self.models,
                    sigma_buckets=self.args.log_loss_sigma_bucket,
                    num_rollout_steps=self.args.diffusion_num_steps,
                    streams=(self.args.primary_stream, *self.args.forward_extra_streams),
                    stream_views=self.args.stream_views,
                    stream_view_metric_keys=self.loss_hooks.stream_view_metric_keys,
                    resolutions=self.args.diffusion_resolution_bucket_list,
                    num_frames=self.args.diffusion_num_frames_bucket_list,
                )

                for pair_lo, pair_hi in microbatch_ranges:
                    chunk = train_pairs[pair_lo:pair_hi]
                    loss_sum = self._forward_train_pair_batch(
                        loss_ctx,
                        chunk,
                        microbatch_id=microbatch_id,
                        optim_step_idx=optim_step_idx,
                        train_output_inputs=train_output_inputs,
                        metrics=metrics,
                        pad_to_len=legacy_pad_to_len,
                        old_log_prob_from_new=old_log_prob_from_new,
                    )
                    microbatch_id += 1
                    if not self.args.debug_skip_optimizer_step:
                        # ShardedGradScaler keeps fp16 policy grads from underflowing
                        # (required for SD3.5 fp16 forward); no-op for bf16/fp32.
                        self.scaler.scale(loss_sum / float(num_local_pairs)).backward()

                if not self.args.debug_skip_optimizer_step:
                    grad_norm = self._apply_step()
                    metrics.emit_replicated("grad_norm", grad_norm)
                    # Peak since the last reset, so a rollout's first step also covers scoring and wake-up before it.
                    metrics.emit_max("peak_memory_allocated_gb", torch.cuda.max_memory_allocated() / 2**30)
                    # Device-wide, so it also counts the other processes on this GPU (sleeping groups, the engine).
                    free_bytes, total_bytes = torch.cuda.mem_get_info()
                    metrics.emit_max("device_memory_used_gb", (total_bytes - free_bytes) / 2**30)
                    torch.cuda.reset_peak_memory_stats()
                else:
                    self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

                reduced = {f"train/{self._metric_role_tag()}{key}": value for key, value in metrics.reduce().items()}
                self._log_metrics(rollout_id, reduced, step=self.global_step)

        if self.loss_hooks.train_output is not None:
            with torch.no_grad():
                return self.loss_hooks.train_output(loss_ctx, train_pairs, train_output_inputs)

    def _apply_step(self) -> torch.Tensor:
        """Clip the accumulated gradients and take one optimizer step; returns the gradient norm before clipping."""
        self.scaler.unscale_(self.optimizer)
        average_expert_grads(self.model)
        grad_norm = clip_grad_norm(self.model.parameters(), self.args.clip_grad)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.lr_scheduler.step()
        return grad_norm

    def _maybe_legacy_window_pad_len(self, train_pairs: list, microbatch_ranges: list) -> int | None:
        """LEGACY 2D parity: the whole-window max cond seq_len (like the legacy tile path), or
        None unless the legacy --micro-batch-size-sample>1 path is active. TODO: remove with it."""
        if self.args.micro_batch_size_sample is None or self.args.micro_batch_size_sample <= 1:
            return None
        conds = []
        for pair_lo, pair_hi in microbatch_ranges:
            for pair in train_pairs[pair_lo:pair_hi]:
                env = pair["denoising_env"]
                conds.append(env.pos_cond_kwargs)
                if env.neg_cond_kwargs is not None:
                    conds.append(env.neg_cond_kwargs)
        return self.train_pipeline_config.maybe_legacy_window_pad_len(conds)

    def _forward_train_pair_batch(
        self,
        ctx: DiffusionLossContext,
        batch: list,
        *,
        microbatch_id: int,
        optim_step_idx: int,
        train_output_inputs: list,
        metrics: MetricBuffer,
        pad_to_len: int | None = None,
        write_old_log_prob: bool = False,
        old_log_prob_from_new: bool = False,
    ) -> torch.Tensor | None:
        """Run one prepared diffusion micro-batch: number ``microbatch_id`` of the rollout, in optimizer step
        ``optim_step_idx``."""
        check_single_shape(batch)
        prepared_batches = self.loss_hooks.prepare(
            ctx, batch, microbatch_id=microbatch_id, optim_step_idx=optim_step_idx, pad_to_len=pad_to_len
        )
        if not isinstance(prepared_batches, PreparedBatches):
            raise TypeError(
                f"the prepare hook (--custom-prepare-train-batch-path) must return PreparedBatches, "
                f"got {type(prepared_batches).__name__}"
            )
        prepared = prepared_batches.actor

        def _forward(model, batch_in) -> dict[str, torch.Tensor]:
            return _compute_noise_pred(
                self.train_pipeline_config, self._input_dtypes, self._forward_dtype, model, batch_in
            )

        # The frozen teacher runs before the training forward, so its gather never overlaps the activations.
        teacher_pred = None
        teacher_batch = prepared_batches.teacher
        if teacher_batch is not None and self.teacher_is_lora_base:
            teacher = self.models[teacher_batch.component_name]
            # adapters off, eval mode: the forward of the teacher --teacher-load would load
            with torch.no_grad(), teacher.disable_adapter(), eval_mode_context(teacher):
                teacher_pred = _forward(teacher, teacher_batch)
                # PEFT re-enables adapter gradients on exit; reshard first so that lands on the shards, not gathered copies.
                reshard_model(teacher)
        elif teacher_batch is not None:
            if teacher_batch.component_name not in self.teacher_models:
                raise ValueError("the prepared batches ask for a teacher forward, which needs --teacher-load")
            teacher = self.teacher_models[teacher_batch.component_name]
            with torch.no_grad():
                teacher_pred = _forward(teacher, teacher_batch)
            # A no-grad forward leaves FSDP's root parameters gathered; sleep must move the shards.
            reshard_model(teacher)

        actor_forward_pred = None
        actor_forward_batch = prepared_batches.actor_forward
        if actor_forward_batch is not None:
            with torch.no_grad():
                actor_forward_pred = _forward(actor_forward_batch.model, actor_forward_batch)

        new_pred = _forward(prepared.model, prepared)

        # pi_old: the latest EMA, also when an async batch was sampled with the EMA before it.
        old_pred = None
        if self.args.loss_type == "nft":
            with torch.no_grad(), self.ema_optimizer.use_weights(prepared.model):
                old_pred = _forward(prepared.model, prepared)

        # KL or MSE reference; ART's recompute pass stores the actor's prediction alone.
        ref_pred = None
        ref_mode = "none" if write_old_log_prob and self.args.loss_type == "art" else self.args.ref_mode
        if ref_mode == "ref":
            with torch.no_grad():
                ref_pred = _forward(self.reference_models[prepared.component_name], prepared)
        elif ref_mode == "lora_base":
            with torch.no_grad(), prepared.model.disable_adapter():
                ref_pred = _forward(prepared.model, prepared)
                # PEFT re-enables adapter gradients on exit; reshard first so that lands on the shards, not gathered copies.
                reshard_model(prepared.model)

        return self.loss_hooks.formula(
            ctx,
            batch,
            prepared,
            new_pred=new_pred,
            old_pred=old_pred,
            ref_pred=ref_pred,
            teacher_pred=teacher_pred,
            teacher_batch=teacher_batch,
            actor_forward_pred=actor_forward_pred,
            actor_forward_batch=actor_forward_batch,
            metrics=metrics,
            optim_step_idx=optim_step_idx,
            train_output_inputs=train_output_inputs,
            write_old_log_prob=write_old_log_prob,
            old_log_prob_from_new=old_log_prob_from_new,
        )
