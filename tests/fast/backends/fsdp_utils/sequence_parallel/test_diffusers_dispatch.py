from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=["fsdp"])

from types import SimpleNamespace

import torch

from miles.backends.fsdp_utils.sequence_parallel import diffusers_dispatch


def test_both_usp_stages_get_the_models_own_attention_and_the_ring_backend(monkeypatch):
    """A ring stage that gathers keys and values attends with `local_attention_fn`: without it the run's
    `--fsdp-attention-backend` is dropped for torch's default kernel, silently."""
    attention_calls = []

    def dispatch_attention_fn(query, key, value, backend=None, parallel_config=None):
        attention_calls.append((backend, parallel_config))
        return query

    module = SimpleNamespace(dispatch_attention_fn=dispatch_attention_fn)
    diffusers_dispatch._wrap_dispatch(module)
    usp_calls = []

    def usp_attention(query, key, value, ulysses_group, ring_group, local_attention_fn, ring_backend):
        usp_calls.append((ulysses_group, ring_group, ring_backend))
        return local_attention_fn(query, key, value)

    monkeypatch.setattr(diffusers_dispatch, "usp_attention", usp_attention)
    parallel_config = diffusers_dispatch._USPDispatchConfig(
        SimpleNamespace(ulysses_group="ulysses", ring_group="ring")
    )
    query = torch.zeros(1, 2, 4, 8)

    module.dispatch_attention_fn(query, query, query, backend="_native_cudnn", parallel_config=parallel_config)

    assert usp_calls == [("ulysses", "ring", "_native_cudnn")]
    assert attention_calls == [("_native_cudnn", None)]
