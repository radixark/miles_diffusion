from datetime import timedelta
from weakref import WeakKeyDictionary

import torch.distributed as dist

_GLOO_GROUPS: WeakKeyDictionary[dist.ProcessGroup, dist.ProcessGroup] = WeakKeyDictionary()


def group_timeout(group: dist.ProcessGroup) -> timedelta | None:
    """Return ``group``'s configured timeout, or ``None`` when no backend exposes options."""
    for device in getattr(group, "_device_types", ()):
        options = getattr(group._get_backend(device), "options", None)
        timeout = getattr(options, "_timeout", None)
        if timeout is not None:
            return timeout
    return None


def init_gloo_group(timeout: timedelta | None = None):
    """Initialize Gloo group for distributed communication."""
    if not dist.is_initialized():
        raise RuntimeError("Default process group has not been initialized. Call init_process_group() first.")
    world = dist.group.WORLD
    group = _GLOO_GROUPS.get(world)
    if group is None:
        if timeout is None:
            timeout = group_timeout(world)
        group = dist.new_group(backend="gloo", timeout=timeout)
        _GLOO_GROUPS[world] = group
    return group


def get_gloo_group():
    """Get the Gloo group for distributed communication."""
    group = _GLOO_GROUPS.get(dist.group.WORLD) if dist.is_initialized() else None
    if group is None:
        raise RuntimeError("Gloo group has not been initialized. Call init_gloo_group() first.")
    return group
