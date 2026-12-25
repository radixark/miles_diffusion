"""One-rollout overlap.

Each batch is sampled while the previous one trains, so it comes from the rollout weights before the
latest step: the EMA under NFT (--rollout-weights ema), the actor under Flow-GRPO policy_loss. Resume
discards the prefetch. With --async-exact-resume it resamples its first batch from the checkpointed
previous EMA, matching an uninterrupted run; otherwise it samples that batch from the loaded EMA.
"""

import sys
import time

import ray

from miles.utils import tracking_utils
from miles.utils.metric_utils import compute_rollout_step
from miles.utils.misc import should_run_periodic_action


def train_loop(args, actor_model, rollout_manager, num_rollout_per_epoch):
    if args.start_rollout_id >= args.num_rollout:
        return

    actor_model.update_weights(previous_ema=args.async_exact_resume)
    current_batch = ray.get(rollout_manager.generate.remote(args.start_rollout_id))
    if args.async_exact_resume:
        actor_model.update_weights()

    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        is_last_rollout = rollout_id == args.num_rollout - 1
        save_checkpoint = should_run_periodic_action(
            rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
        )
        # This serial actor saves the current cursor before the next generate advances it.
        cursor_save = (
            rollout_manager.save.remote(rollout_id) if save_checkpoint and args.rollout_global_dataset else None
        )
        next_batch_future = None if is_last_rollout else rollout_manager.generate.remote(rollout_id + 1)

        ray.get(actor_model.async_train(rollout_id, current_batch))

        # Measure the exposed generation wait before checkpoint I/O can hide it.
        drain_start = time.monotonic()
        if next_batch_future is not None:
            current_batch = ray.get(next_batch_future)
        drain_wait = time.monotonic() - drain_start
        ray.get(rollout_manager.release.remote(rollout_id))

        if save_checkpoint:
            if cursor_save is not None:
                ray.get(cursor_save)
            actor_model.save_model(rollout_id, force_sync=is_last_rollout)

        # No generation is in flight while the engines install the new weights.
        actor_model.update_weights()
        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))
        tracking_utils.log(
            args,
            {"perf/drain_wait_time": drain_wait, "rollout/step": compute_rollout_step(args, rollout_id)},
            step_key="rollout/step",
        )


def train(args):
    from miles.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
    from miles.utils.logging_utils import configure_logger
    from miles.utils.tracking_utils import init_tracking

    configure_logger()
    if args.colocate or args.offload_train or args.offload_rollout:
        raise ValueError("async training requires separate resident train/rollout GPU pools")
    from miles.plugins.registry import ALGORITHM_REGISTRY

    algo_plugin = ALGORITHM_REGISTRY.get(args.loss_type)
    trainer_configs = algo_plugin.get_trainer_configs(args)
    sync_roles = [config.role for config in trainer_configs if config.syncs_weights_to_rollout]
    if not algo_plugin.supports_async_overlap or len(trainer_configs) != 1 or len(sync_roles) != 1:
        raise ValueError(
            f"async training requires a single-role algorithm with supports_async_overlap=True and one rollout-syncing "
            f"role; got --loss-type {args.loss_type!r}"
        )

    pgs = create_placement_groups(args)
    init_tracking(args)
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])
    actor_model = create_training_models(args, pgs, rollout_manager)[sync_roles[0]]

    eval_only = args.num_rollout == 0
    eval_before_training = args.start_rollout_id == 0 and not args.skip_eval_before_train
    if args.eval_interval is not None and (eval_only or eval_before_training):
        actor_model.update_weights()
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    train_loop(args, actor_model, rollout_manager, num_rollout_per_epoch)
    ray.get(rollout_manager.dispose.remote())


if __name__ == "__main__":
    from miles.utils.arguments import parse_args

    sys.stdout.reconfigure(line_buffering=True)
    train(parse_args())
