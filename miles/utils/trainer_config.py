import copy
from argparse import Namespace
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TrainerConfig:
    role: str
    overrides: dict[str, Any] = field(default_factory=dict)
    syncs_weights_to_rollout: bool = True


def compute_trainer_configs(args: Namespace) -> list[TrainerConfig]:
    from miles.plugins.registry import ALGORITHM_REGISTRY

    return list(ALGORITHM_REGISTRY.get(args.loss_type).get_trainer_configs(args))


def compute_trainer_args(args: Namespace, trainer: TrainerConfig) -> Namespace:
    ans = copy.deepcopy(args)
    for key, value in trainer.overrides.items():
        assert key in vars(ans), f"trainer {trainer.role!r} overrides {key!r}, which the argument parser does not know"
        setattr(ans, key, value)
    return ans
