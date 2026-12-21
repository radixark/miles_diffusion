"""Self-built (non-diffusers) modeling for FSDP training.

Onboarding a model family:

- **Diffusers checkpoint** (has ``model_index.json``):
  ``DiffusersModelBackend`` loads it; add
  ``models/diffusers/<family>/parallel_plan.py`` for its FSDP precision plan.
  ``models/diffusers/installed_flash_attn.py`` is not a family: it runs diffusers' hub flash
  attention backends on the flash-attn packages installed in the image.

- **Native modeling** (the model's own code, the official library's or ours,
  whatever layout its checkpoint has): add a package ``models/native/<family>/``
  with at least:

  - ``loading.py`` — checkpoint resolution/materialization and ``load_component``
  - ``modeling.py`` — ``enable_gradient_checkpointing``,
    optional ``flash_attention_entrypoints`` /
    ``required_flash_kernel_label`` for deterministic flash patching,
    optional ``enable_attention_output_cache``
  - ``parallel_plan.py`` — ``FSDP_PARALLEL_PLAN``,
    ``sequence_parallel_plan``
  - ``attention.py`` — ``set_attention_backend``

  Point ``configs/<family>.py`` at::

      model_backend_path = "...model_backend.MilesModelBackend"
      model_package = "...models.native.<family>"

  Model-specific forward semantics live on the family config
  (``compute_noise_pred`` override), not in the trainer.

  See ``models/native/ltx/`` (wraps the official library) and
  ``models/native/h3/`` (carries the DiT itself).
"""
