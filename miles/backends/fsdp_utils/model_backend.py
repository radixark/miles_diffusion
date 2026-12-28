"""Model backend: owns model-side behavior for the FSDP trainer.

Selected via ``--model-backend-path`` (miles custom-function style); the
family config declares the default. Four concerns, all properties of the
concrete modeling rather than of the training loop:

  - ``load_component``: checkpoint -> model components
  - ``enable_gradient_checkpointing``: how this model turns on grad ckpt
  - ``fsdp_parallel_plan``: FSDP wrapping and parameter precision policy
  - ``sequence_parallel_plan`` / ``install_sequence_parallel_attention``:
    the model's SP declaration and attention integration

``MilesModelBackend`` loads native model packages (``models/native/<family>/``); set
``TrainPipelineConfig.model_package`` to the package import path.
``DiffusersModelBackend`` adapts the diffusers protocol for HF checkpoints.
"""

from __future__ import annotations

import abc
import importlib
import json
import logging
import os
from dataclasses import replace
from itertools import chain
from pathlib import Path
from types import ModuleType

import torch
from diffusers import DiffusionPipeline
from diffusers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFETENSORS_WEIGHTS_NAME

from .models.diffusers.installed_flash_attn import INSTALLED_FLASH_ATTN, select_installed_flash_attn
from .models.parallel_plan import FSDPParallelPlan
from .sequence_parallel.diffusers_dispatch import install_diffusers_usp_patch
from .sequence_parallel.plan import MILES_SP_PLAN_ATTR, SequenceParallelPlan

logger = logging.getLogger(__name__)


def diffusers_weight_files(checkpoint_path: str, component: str) -> list[Path] | None:
    """The safetensors files ``from_pretrained`` reads a component from with no variant, or None for other weights.

    The ones the component's index lists, else its single file; a Hub id is resolved to its snapshot first.
    """
    stem = SAFETENSORS_WEIGHTS_NAME.removesuffix(".safetensors")
    is_local = os.path.isdir(checkpoint_path)
    if not is_local:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError, RepositoryNotFoundError

        patterns = [f"{component}/{SAFETENSORS_WEIGHTS_NAME}*", f"{component}/{stem}-*.safetensors"]
        try:
            checkpoint_path = snapshot_download(checkpoint_path, allow_patterns=patterns)
        except (HFValidationError, LocalEntryNotFoundError, RepositoryNotFoundError):
            # Not a folder, and no repo the Hub or the offline cache resolves: load_component says so.
            return None
    folder = Path(checkpoint_path) / component
    index = folder / SAFE_WEIGHTS_INDEX_NAME
    if index.is_file():
        names = set(json.loads(index.read_text())["weight_map"].values())
    elif is_local and (Path(checkpoint_path) / SAFETENSORS_WEIGHTS_NAME).is_file():
        # In a local folder from_pretrained takes a single weights file at the root before the component's.
        return None
    else:
        names = {SAFETENSORS_WEIGHTS_NAME}
    files = [folder / name for name in sorted(names)]
    return files if all(file.is_file() for file in files) else None


class BaseModelBackend(abc.ABC):
    """Contract consumed by the FSDP actor for model-family integration."""

    def __init__(self, train_pipeline_config):
        self.config = train_pipeline_config

    @abc.abstractmethod
    def enable_deterministic_attention(self, backend: str | None) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def load_component(
        self,
        component: str,
        *,
        checkpoint_path: str,
        master_dtype: torch.dtype,
        materialize_weights: bool,
    ) -> torch.nn.Module:
        raise NotImplementedError

    def safetensors_files(self, component: str, *, checkpoint_path: str) -> list[Path] | None:
        """Local safetensors files every rank can read its shards of the component from; None: rank 0 loads it.

        They hold exactly what ``load_component`` loads, and such a backend gives every tensor its final dtype when
        it builds without weights: the file values are cast into those dtypes, no rank loads a model to copy from.
        """
        return None

    def checkpoint_name(self, name: str) -> str:
        """The name in ``safetensors_files`` of the model's state dict entry ``name``, one to one; by default the same."""
        return name

    @property
    def native_lora(self) -> ModuleType | None:
        """The family's own LoRA module (``models/package.py``); None where PEFT wraps the model."""
        return None

    @abc.abstractmethod
    def enable_gradient_checkpointing(self, model: torch.nn.Module) -> None:
        raise NotImplementedError

    def enable_attention_output_cache(self, model: torch.nn.Module, *, max_nbytes: int) -> None:
        """Under gradient checkpointing, let each training forward of ``model`` keep up to ``max_nbytes`` of its
        blocks' attention outputs for their recomputation. Implemented by a family that declares
        ``attention_output_cache_backends``."""
        raise NotImplementedError(f"{type(self).__name__} has no attention output cache")

    @abc.abstractmethod
    def fsdp_parallel_plan(self, model: torch.nn.Module) -> FSDPParallelPlan:
        raise NotImplementedError

    @abc.abstractmethod
    def set_attention_backend(self, model: torch.nn.Module, backend: str) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def sequence_parallel_plan(self, model: torch.nn.Module) -> SequenceParallelPlan:
        raise NotImplementedError

    @abc.abstractmethod
    def install_sequence_parallel_attention(self, model: torch.nn.Module, parallel_state) -> None:
        raise NotImplementedError


class MilesModelBackend(BaseModelBackend):
    """Load native model families via the standardized ``models/native/<family>/`` package."""

    def __init__(self, train_pipeline_config):
        super().__init__(train_pipeline_config)
        pkg_path = getattr(train_pipeline_config, "model_package", None)
        if not pkg_path:
            raise ValueError(
                f"{type(train_pipeline_config).__name__} uses MilesModelBackend but "
                f"declares no model_package; set model_package to e.g. "
                f"'miles.backends.fsdp_utils.models.native.<family>'"
            )
        from .models.package import load_model_package

        self._pkg = load_model_package(pkg_path)

    def enable_deterministic_attention(self, backend: str | None) -> None:
        """Deterministic-mode hook: flash kernels need per-backend patching; native/math need none."""
        name = "" if backend is None else backend.lower()
        if "flash" in name or name.startswith("fa"):
            from .models.deterministic_attention import patch_modeling_flash_attention_deterministic

            patch_modeling_flash_attention_deterministic(self._pkg.modeling, name)

    def load_component(
        self,
        component: str,
        *,
        checkpoint_path: str,
        master_dtype: torch.dtype,
        materialize_weights: bool,
    ) -> torch.nn.Module:
        return self._pkg.loading.load_component(
            component,
            checkpoint_path=checkpoint_path,
            master_dtype=master_dtype,
            materialize_weights=materialize_weights,
        )

    def safetensors_files(self, component: str, *, checkpoint_path: str) -> list[Path] | None:
        files = getattr(self._pkg.loading, "safetensors_files", None)
        return None if files is None else files(component, checkpoint_path=checkpoint_path)

    def checkpoint_name(self, name: str) -> str:
        checkpoint_name = getattr(self._pkg.loading, "checkpoint_name", None)
        return name if checkpoint_name is None else checkpoint_name(name)

    @property
    def native_lora(self) -> ModuleType | None:
        return self._pkg.lora

    def enable_gradient_checkpointing(self, model: torch.nn.Module) -> None:
        self._pkg.modeling.enable_gradient_checkpointing(model)

    def enable_attention_output_cache(self, model: torch.nn.Module, *, max_nbytes: int) -> None:
        self._pkg.modeling.enable_attention_output_cache(model, max_nbytes=max_nbytes)

    def fsdp_parallel_plan(self, model: torch.nn.Module) -> FSDPParallelPlan:
        plan = self._pkg.parallel_plan.FSDP_PARALLEL_PLAN
        if self.native_lora is not None and any("lora_" in name for name, _ in model.named_parameters()):
            # The adapters train and merge in float32.
            plan = replace(plan, param_dtype_patterns={**plan.param_dtype_patterns, "*.lora_*": "fp32"})
        return plan

    def set_attention_backend(self, model: torch.nn.Module, backend: str) -> None:
        self._pkg.attention.set_attention_backend(model, backend)

    def sequence_parallel_plan(self, model: torch.nn.Module) -> SequenceParallelPlan:
        return self._pkg.parallel_plan.sequence_parallel_plan(model)

    def install_sequence_parallel_attention(self, model: torch.nn.Module, parallel_state) -> None:
        install = getattr(self._pkg.parallel_plan, "install_sequence_parallel_attention", None)
        if install is None:
            raise NotImplementedError(
                f"{self._pkg.root.__name__}.parallel_plan does not provide " f"install_sequence_parallel_attention"
            )
        install(model, parallel_state)


class DiffusersModelBackend(BaseModelBackend):
    """Load trainable components from a diffusers pipeline checkpoint."""

    def __init__(self, train_pipeline_config):
        super().__init__(train_pipeline_config)
        self._deterministic_attention = False

    def set_attention_backend(self, model: torch.nn.Module, backend: str) -> None:
        if backend in INSTALLED_FLASH_ATTN:
            select_installed_flash_attn(model, backend, deterministic=self._deterministic_attention)
            return
        model.set_attention_backend(backend)

    def enable_gradient_checkpointing(self, model: torch.nn.Module) -> None:
        model.enable_gradient_checkpointing()

    def fsdp_parallel_plan(self, model: torch.nn.Module) -> FSDPParallelPlan:
        if self.config is not None and self.config.model_family is not None:
            from .models.diffusers import load_fsdp_parallel_plan

            plan = load_fsdp_parallel_plan(self.config.model_family)
        else:
            plan = FSDPParallelPlan()
        if plan.no_split_modules is not None:
            return plan
        no_split_modules = getattr(model, "_no_split_modules", None)
        if not no_split_modules:
            raise ValueError(f"{model.__class__.__name__} declares no _no_split_modules for FSDP wrapping")
        return replace(plan, no_split_modules=tuple(no_split_modules))

    def install_sequence_parallel_attention(self, model: torch.nn.Module, parallel_state) -> None:
        install_diffusers_usp_patch(model, parallel_state)

    def enable_deterministic_attention(self, backend: str | None) -> None:
        # Native/SDPA determinism is handled by torch.use_deterministic_algorithms; unsupported
        # opaque kernels are rejected by argument validation before actor startup. The installed flash
        # kernel takes the flag when a model selects it (set_attention_backend).
        self._deterministic_attention = True

    def load_component(
        self,
        component: str,
        *,
        checkpoint_path: str,
        master_dtype: torch.dtype,
        materialize_weights: bool,
    ) -> torch.nn.Module:
        model_cls = self._resolve_component_class(checkpoint_path, component)
        kwargs = {
            "subfolder": component,
            "torch_dtype": master_dtype,
            "low_cpu_mem_usage": materialize_weights,
        }

        # A build without weights loads with low_cpu_mem_usage=False so the ambient meta-device context keeps
        # the parameters on meta; diffusers forbids that combination when the class pins modules to fp32, so the
        # pin is off for the call and applied afterwards.
        keep_in_fp32 = getattr(model_cls, "_keep_in_fp32_modules", None)
        if not materialize_weights and keep_in_fp32 is not None:
            model_cls._keep_in_fp32_modules = None
        try:
            model = model_cls.from_pretrained(checkpoint_path, **kwargs)
        finally:
            if not materialize_weights and keep_in_fp32 is not None:
                model_cls._keep_in_fp32_modules = keep_in_fp32
        if not materialize_weights:
            self._cast_state_as_a_load_does(model, master_dtype, keep_in_fp32 or [])
        return model

    @staticmethod
    def _cast_state_as_a_load_does(model: torch.nn.Module, master_dtype: torch.dtype, keep_in_fp32: list[str]) -> None:
        """Give every floating tensor of the state dict the dtype a load with weights gives it.

        diffusers casts each one to the master dtype, or to fp32 under the class's pin
        (``load_model_dict_into_meta``). A build without weights has the constructor's dtypes, and every rank may
        be built that way, so no rank's loaded model is there to copy them from.
        """
        saved = set(model.state_dict())
        for name, tensor in chain(model.named_parameters(), model.named_buffers()):
            if name in saved and tensor.is_floating_point():
                pinned = any(module in name.split(".") for module in keep_in_fp32)
                tensor.data = tensor.data.to(torch.float32 if pinned else master_dtype)

    def safetensors_files(self, component: str, *, checkpoint_path: str) -> list[Path] | None:
        return diffusers_weight_files(checkpoint_path, component)

    @classmethod
    def _resolve_component_class(cls, checkpoint_path: str, component: str):
        """Resolve ``component``'s class from ``model_index.json``.

        Components load individually via ``cls.from_pretrained(subfolder=...)`` rather
        than through ``DiffusionPipeline.from_pretrained`` with the siblings passed as
        ``None``: pipelines that declare a component optional with a ``None`` default
        (e.g. ``WanPipeline.transformer``/``transformer_2``) drop it from
        ``expected_modules``, so the ``None`` is silently ignored and the sibling is
        loaded from disk anyway — on every rank, and with ``low_cpu_mem_usage=False``
        it also trips diffusers' ``_keep_in_fp32_modules`` guard.
        """
        config = DiffusionPipeline.load_config(checkpoint_path)
        if component not in config:
            raise ValueError(f"pipeline {checkpoint_path} has no component {component!r}")
        component_cls = cls._component_class(config[component])
        if component_cls is None:
            raise ValueError(
                f"cannot resolve the class for component {component!r} of {checkpoint_path} "
                f"from spec {config[component]!r}; remote-code components are not supported"
            )
        return component_cls

    @staticmethod
    def _component_class(spec):
        # Classic pipelines write ``[library, class_name]``; modular ones append a
        # loading-spec dict (H3's MiniMaxH3ModularPipeline). Nothing else is valid.
        if not isinstance(spec, (list, tuple)) or len(spec) not in (2, 3):
            return None
        library, class_name = spec[0], spec[1]
        if not library or not class_name:
            return None
        try:
            module = importlib.import_module(library)
        except ImportError:
            try:
                module = importlib.import_module(f"diffusers.pipelines.{library}")
            except ImportError:
                return None
        return getattr(module, class_name, None)

    def sequence_parallel_plan(self, model: torch.nn.Module) -> SequenceParallelPlan:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        plan = getattr(base, MILES_SP_PLAN_ATTR, None)
        if plan is not None:
            if not isinstance(plan, SequenceParallelPlan):
                raise TypeError(
                    f"{base.__class__.__name__}.{MILES_SP_PLAN_ATTR} must be a SequenceParallelPlan, "
                    f"got {type(plan).__name__}"
                )
            return plan

        boundaries = getattr(base, "_cp_plan", None)
        if not boundaries:
            raise ValueError(f"{base.__class__.__name__} declares no _cp_plan; sequence parallelism unavailable")
        plan = SequenceParallelPlan(
            boundaries=boundaries,
            num_attention_heads=base.config.num_attention_heads,
        )
        setattr(base, MILES_SP_PLAN_ATTR, plan)
        return plan
