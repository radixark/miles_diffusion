"""Model package protocol consumed by ``MilesModelBackend``.

Each native model family is a Python package under ``models/native/<family>/`` with:

  - ``loading`` — checkpoint resolution and ``load_component(component,
    checkpoint_path=..., master_dtype=..., materialize_weights=...)``;
    distributed rank selection stays outside the package. Optional
    ``safetensors_files(component, checkpoint_path=...)``: the files every
    rank reads its own shards from, as ``BaseModelBackend.safetensors_files``,
    and ``checkpoint_name(name)`` if they name a tensor otherwise than the model
  - ``modeling`` — ``enable_gradient_checkpointing``,
    optional ``flash_attention_entrypoints`` / ``required_flash_kernel_label``,
    optional ``enable_attention_output_cache``
  - ``parallel_plan`` — ``FSDP_PARALLEL_PLAN``, ``sequence_parallel_plan``
    (and optional ``install_sequence_parallel_attention``)
  - ``attention`` — ``set_attention_backend``
  - optional ``lora`` — ``add_lora``, ``init_lora`` and ``lora_disabled``, for a
    model whose weights PEFT cannot wrap

``geometry`` and other train-forward helpers are family-specific and consumed by
the family ``TrainPipelineConfig``, not by the backend loader.
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from types import ModuleType


@dataclass(frozen=True)
class ModelPackage:
    root: ModuleType
    loading: ModuleType
    modeling: ModuleType
    parallel_plan: ModuleType
    attention: ModuleType
    lora: ModuleType | None


def load_model_package(package_path: str) -> ModelPackage:
    root = importlib.import_module(package_path)
    return ModelPackage(
        root=root,
        loading=importlib.import_module(f"{package_path}.loading"),
        modeling=importlib.import_module(f"{package_path}.modeling"),
        parallel_plan=importlib.import_module(f"{package_path}.parallel_plan"),
        attention=importlib.import_module(f"{package_path}.attention"),
        lora=(
            importlib.import_module(f"{package_path}.lora")
            if importlib.util.find_spec(f"{package_path}.lora") is not None
            else None
        ),
    )
