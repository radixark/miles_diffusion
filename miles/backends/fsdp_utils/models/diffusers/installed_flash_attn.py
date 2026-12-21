"""The flash-attn packages installed in the image, as the attention kernel of a diffusers model.

``--fsdp-attention-backend _flash_3`` / ``_flash_4`` on ``DiffusersModelBackend``. diffusers reaches a flash kernel
that has a backward only through its hub backends: such a backend calls the ``kernel_fn`` slot of its registry entry,
and diffusers fetches the entry's functions from the Hub while one of its slots is empty. md fills every slot first,
``kernel_fn`` with a call to the installed package's ``flash_attn_func``, so the trainer runs the version the image
ships and downloads nothing. diffusers' own ``_flash_3`` is a forward-only custom op over the same kernel, which no
training run can use.
"""

from __future__ import annotations

import importlib
import inspect
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

# --fsdp-attention-backend value -> (installed module providing flash_attn_func, diffusers hub backend that calls it)
INSTALLED_FLASH_ATTN = {
    "_flash_3": ("flash_attn_interface", "_flash_3_hub"),
    "_flash_4": ("flash_attn.cute", "flash_4_hub"),
}
# --fsdp-attention-backend value -> the keyword that makes its flash_attn_func return (out, lse)
FLASH_ATTN_FUNC_RETURN_LSE_KEYWORD = {"_flash_3": "return_attn_probs", "_flash_4": "return_lse"}


def installed_flash_attn_takes_deterministic(backend: str) -> bool:
    """Whether the package behind ``backend`` is installed and its ``flash_attn_func`` accepts ``deterministic``."""
    module_name, _ = INSTALLED_FLASH_ATTN[backend]
    try:
        flash_attn_func = importlib.import_module(module_name).flash_attn_func
    except ImportError:
        return False
    return "deterministic" in inspect.signature(flash_attn_func).parameters


def select_installed_flash_attn(model: torch.nn.Module, backend: str, *, deterministic: bool) -> None:
    """Run every attention processor of ``model`` on the installed flash-attn package ``backend`` names.

    Args:
        model: a diffusers model.
        backend: a key of INSTALLED_FLASH_ATTN.
        deterministic: the package's own keyword for a deterministic backward; torch's flag does not reach it.
    """
    import diffusers.models.attention_dispatch as attention_dispatch

    module_name, diffusers_backend = INSTALLED_FLASH_ATTN[backend]
    flash_attn_func = importlib.import_module(module_name).flash_attn_func

    def kernel(*args, **kwargs):
        # diffusers' _flash_3_hub passes its own deterministic=False
        kwargs["deterministic"] = deterministic
        return flash_attn_func(*args, **kwargs)

    registry_entry = attention_dispatch._HUB_KERNELS_REGISTRY[diffusers_backend]
    registry_entry.kernel_fn = kernel
    # Only diffusers' own context parallelism calls these two, and md does not use it.
    registry_entry.wrapped_forward_fn = registry_entry.wrapped_backward_fn = _diffusers_context_parallel_unsupported
    model.set_attention_backend(diffusers_backend)

    # diffusers skips a processor that has no _attention_backend attribute, without a word.
    skipped = [
        name
        for name, processor in model.attn_processors.items()
        if getattr(processor, "_attention_backend", None) != diffusers_backend
    ]
    if skipped:
        raise RuntimeError(
            f"--fsdp-attention-backend {backend}: {len(skipped)} attention processors of {type(model).__name__} "
            f"did not switch to the installed flash kernel, e.g. {skipped[:3]}"
        )
    logger.info(
        "%s: %d attention processors on %s (%s.flash_attn_func through diffusers' %s, deterministic=%s)",
        type(model).__name__,
        len(model.attn_processors),
        backend,
        module_name,
        diffusers_backend,
        deterministic,
    )


def _diffusers_context_parallel_unsupported(*args, **kwargs):
    raise NotImplementedError("md serves diffusers' plain attention path with the installed flash kernel only.")
