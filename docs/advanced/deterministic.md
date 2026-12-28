---
title: Deterministic Training
description: What --deterministic-mode and --rollout-deterministic-mode cover, which attention backends the former accepts, and what they deliberately do not fix.
---

`--deterministic-mode` configures the **training actor's** forward and backward for repeatable execution with the same
hardware, topology, software stack, and inputs. However, some argument gates are still incomplete, so configurations
that do not support deterministic execution may still pass validation. The rollout engines have their own flag,
[`--rollout-deterministic-mode`](#rollout-engines).

## What it turns on

### At actor spawn (`miles/ray/actor_group.py`)

```bash
NCCL_DETERMINISTIC=1
CUBLAS_WORKSPACE_CONFIG=:4096:8
```

NCCL reads its variable at `init_process_group`, which runs in the base actor's `init` before the
deterministic setup below, and cuBLAS at the first matmul — so both go into the spawn environment rather
than being set from Python. Both are `setdefault`, so an
explicit value in `--train-env-vars` wins.

`:4096:8` rather than `:16:8`: both are deterministic, but the larger workspace keeps cuBLASLt
from being workspace-limited. Costs roughly 32 MiB per handle.

### In the actor (`miles/backends/fsdp_utils/actor.py`)

```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=False)
```

`warn_only=False` is load-bearing: SDPA's deterministic backward is gated on `!warnOnly` inside
`aten`'s `attention_backward.cu`, so `warn_only=True` would silently be a no-op on the native
backend — the most common one.

## Rollout engines

sglang-d has no deterministic switch of its own, so `--rollout-deterministic-mode` applies the training side's
settings to the rollout engines. It is independent of `--deterministic-mode`: turning it on changes the engines' kernel choices (no
cuDNN autotuning, a fixed cuBLAS workspace), and so can change rollout outputs bit for bit, which existing
`--deterministic-mode` recipes and their e2e standards do not opt into.

- **At engine spawn** (`miles/ray/rollout.py`): the same two variables as the train actors (the shared
`DETERMINISTIC_SPAWN_ENV_VARS` in `miles/ray/utils.py`), plus `MILES_ROLLOUT_DETERMINISTIC=1`.
- **In every sglang-d scheduler process** (one per engine GPU, `miles/backends/sglang_diffusion_utils/sglang_diffusion_engine.py`):
the same three torch knobs as the train actor, set before the model is built. The engine spawns its schedulers with
fresh imports, so a flag set in the parent would not reach them: miles wraps sglang-d's scheduler bootstrap (the hook
rollout patch groups already use), and the wrapper sets the knobs when it sees `MILES_ROLLOUT_DETERMINISTIC=1`.

Like on the training side, this governs torch-native ops only. A custom sglang-d kernel (attention, fused norms, a
model's own Triton kernels) is opaque to it and must be deterministic on its own. With `warn_only=False`, a
torch op in a model's sglang-d forward that has no deterministic implementation fails the engine.

## Attention is the hard part

`torch.use_deterministic_algorithms` only governs torch-native ops. A custom attention kernel is
opaque to it and would run nondeterministically **without any warning**, so backends are
classified explicitly:


| `--fsdp-attention-backend`             | How determinism is obtained                                                                     |
| -------------------------------------- | ----------------------------------------------------------------------------------------------- |
| unset, `*native*`, `*math*` (SDPA)     | torch's global flag covers it. `math` backends are deterministic by construction.               |
| `_flash_3`, `_flash_4` (installed)     | miles passes `deterministic=True` to the installed package's `flash_attn_func`.                 |


Any other backend is **rejected**. The check runs **driver-side, before any actor launches**
(`validate_attention_args`), so a misconfiguration fails in seconds instead of after a multi-node startup.

`_flash_3` / `_flash_4` are also rejected when the installed package's `flash_attn_func` has no `deterministic`
parameter (driver-side, same check). Native model packages (LTX, MiniMax H3) additionally check their own kernel at actor init
and fail with a message listing which kernels were patched.

### How the installed flash kernel gets the flag

For diffusers-backed families, `_flash_3` / `_flash_4` run diffusers' `_flash_3_hub` / `flash_4_hub` backends on the
flash-attn package installed in the image: the function miles puts in the backend's `kernel_fn` slot calls the
package's `flash_attn_func` with `deterministic=True`.

## What it does not cover

- **Rollout engines.** `--deterministic-mode` leaves them untouched; use `--rollout-deterministic-mode` (above). Even
then, sglang-d kernels outside torch's dispatch are sglang-d's responsibility.
- **Train/rollout agreement.** Determinism removes run-to-run variance; it does not make the two
forwards equal. That is a precision problem — see [Dtype Control](dtype-control.md).

## Cost

Real but usually acceptable: `cudnn.benchmark=False` gives up kernel autotuning, deterministic
kernels are chosen over faster nondeterministic ones, and cuBLAS reserves ~32 MiB per handle.
Recipes that need reproducibility more than throughput keep it on permanently.

## In CI

The e2e suite is built on this flag. Each test under `tests/e2e/short/` runs a real recipe with
`--deterministic-mode` for its registered short run (currently two or four rollouts) and compares every registered
metric series — reward statistics, old/new log-probs, grad norm — **bit for bit** against a standard committed under
`tests/ci/fixtures/e2e_standards/` (strict unless the test registers a per-metric tolerance).
Determinism is what makes strict comparison viable: a tolerance wide enough to absorb run-to-run
noise would also absorb small regressions. Standards are re-recorded by the PR author
(`python tests/ci/e2e_metrics_registry.py record --test <test-file>`, or the `record-e2e-standards` workflow, which
uploads the result as an artifact) and never committed by CI.

Because reward metrics are compared too, the CI recipes also pin the engine side — e.g.
`--sglang-dit-precision fp16` — matching the
"what it does not cover" list: bit-stable curves need both halves.

## Related

- [Dtype Control](dtype-control.md) — the other half of train/rollout numeric agreement.

