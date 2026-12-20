import logging
import sys

import ray

from miles.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from miles.utils.arguments import parse_args
from miles.utils.logging_utils import configure_logger
from miles.utils.misc import should_run_periodic_action
from miles.utils.tracking_utils import init_tracking


def train(args):
    configure_logger()
    logger = logging.getLogger(__name__)
    # allocate the GPUs
    logger.info("train: creating placement groups")
    pgs = create_placement_groups(args)
    logger.info("train: placement groups ready")
    init_tracking(args)

    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    logger.info("train: creating rollout manager")
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])
    logger.info("train: rollout manager ready")

    logger.info("train: creating training model")
    train_groups = create_training_models(args, pgs, rollout_manager)
    actor_model = train_groups["actor"]
    logger.info("train: training model ready")

    if args.offload_rollout:
        ray.get(rollout_manager.onload_weights.remote())

    # always update weight first so that sglang has the loaded weights from training.
    actor_model.update_weights()

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    # train loop.
    # note that for async training, one can change the position of the sync operation(ray.get).
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        logger.info(f"train: rollout {rollout_id} generate start")
        if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
            ray.get(rollout_manager.eval.remote(rollout_id))

        # generating rollout data
        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))
        logger.info(f"train: rollout {rollout_id} generate done")

        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())

        should_save = should_run_periodic_action(
            rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
        )
        train_outputs = {}
        if args.loss_type == "dmd2" and args.dmd2_backward_simulation == "trainer" and not args.debug_rollout_only:
            logger.info(f"train: rollout {rollout_id} actor simulate start")
            train_outputs["simulation"] = ray.get(actor_model.async_simulate(rollout_id, rollout_data_ref))
            logger.info(f"train: rollout {rollout_id} actor simulate done")
            if args.offload_train:
                actor_model.offload()
        for role, train_group in train_groups.items():
            logger.info(f"train: rollout {rollout_id} {role} train start")
            # Each rank returns a Box around its output's ObjectRef; the driver keeps the boxes (not the payload)
            # and hands them to the later groups, as RolloutManager.generate does for the shards.
            train_outputs[role] = ray.get(train_group.async_train(rollout_id, rollout_data_ref, train_outputs))
            logger.info(f"train: rollout {rollout_id} {role} train done")
            if should_save:
                train_group.save_model(rollout_id, force_sync=rollout_id == args.num_rollout - 1)
            # Its outputs already sit in the object store, so a group sleeps before the next one wakes.
            if args.offload_train:
                train_group.offload()
        ray.get(rollout_manager.release.remote(rollout_id))

        if should_save and args.rollout_global_dataset:
            ray.get(rollout_manager.save.remote(rollout_id))
        if not args.offload_train:
            for train_group in train_groups.values():
                train_group.clear_memory()
        if args.offload_rollout:
            ray.get(rollout_manager.onload_weights.remote())
        actor_model.update_weights()

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))

    ray.get(rollout_manager.dispose.remote())


if __name__ == "__main__":
    # Ensure stdout is line-buffered so nohup logs show progress immediately.
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    train(args)
