"""Four-rank worker for USP parity against full-sequence SDPA.

This is launched by ``test_attention_parity.py`` rather than discovered as a
standalone CI test. Every rank constructs the same full Q/K/V reference, then
runs USP from its sequence shard and compares its local output and input grads.
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.nn.attention import SDPBackend, sdpa_kernel

from miles.backends.fsdp_utils.parallel import build_sp_groups
from miles.backends.fsdp_utils.sequence_parallel import attention
from miles.backends.fsdp_utils.sequence_parallel.attention import shard_sequence, usp_attention


SP_SIZE = 4
SHAPE = (2, 128, 8, 64)  # [batch, global sequence, heads, head dim]; --sequence-length replaces the second
DTYPE = torch.bfloat16

# These bounds compare production-dtype Ring attention against the same
# full-sequence flash-SDPA reference. The observed error is at most one bf16
# quantization step for this input band; the bounds leave only a small margin.
# Pure Ulysses is a lossless permutation around per-head attention, so both its
# forward and dQ/dK/dV are required to remain bitwise identical.
# Gathered keys and values (--ring-algorithm gather) run one kernel call per
# member over the whole sequence: the forward and dQ are bitwise identical too,
# and dK/dV keep the bound, being sums of the members' contributions in the
# production dtype.
TOLERANCES = {
    2: {"forward": (8e-3, 1e-3), "backward": (8e-3, 2.5e-4)},
    1: {"forward": (8e-3, 1e-3), "backward": (8e-3, 2.5e-4)},
}


_SDPA_BACKENDS = {None: SDPBackend.FLASH_ATTENTION, "_native_cudnn": SDPBackend.CUDNN_ATTENTION}
_REFERENCE_BACKEND = None


def _sdpa(query, key, value):
    scale = query.shape[-1] ** -0.5
    with sdpa_kernel(_SDPA_BACKENDS[_REFERENCE_BACKEND]):
        output = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )
    return output.transpose(1, 2).contiguous()


def _make_full_inputs(device, sequence_length):
    shape = (SHAPE[0], sequence_length, *SHAPE[2:])
    generator = torch.Generator(device=device).manual_seed(20260721)
    query = torch.randn(shape, device=device, dtype=DTYPE, generator=generator) * 0.5
    key = torch.randn(shape, device=device, dtype=DTYPE, generator=generator) * 0.5
    value = torch.randn(shape, device=device, dtype=DTYPE, generator=generator) * 0.5
    grad_output = torch.randn(shape, device=device, dtype=DTYPE, generator=generator) * 0.1
    for tensor in (query, key, value, grad_output):
        dist.broadcast(tensor, src=0)
    return query, key, value, grad_output


def _create_usp_groups(ulysses_degree):
    sp_mesh = init_device_mesh("cuda", (SP_SIZE,), mesh_dim_names=("sp",))
    ring_degree = SP_SIZE // ulysses_degree
    return build_sp_groups(sp_mesh, ring_degree, ulysses_degree)


def _run_reference(query, key, value, grad_output):
    query = query.detach().clone().requires_grad_(True)
    key = key.detach().clone().requires_grad_(True)
    value = value.detach().clone().requires_grad_(True)
    output = _sdpa(query, key, value)
    output.backward(grad_output)
    return output.detach(), (query.grad.detach(), key.grad.detach(), value.grad.detach())


def _run_usp(query, key, value, grad_output, ulysses_group, ring_group, ring_backend, ring_algorithm):
    query, key, value = (_local_shard(x).detach().clone().requires_grad_(True) for x in (query, key, value))
    local_grad_output = _local_shard(grad_output)

    output = usp_attention(
        query,
        key,
        value,
        ulysses_group=ulysses_group,
        ring_group=ring_group,
        local_attention_fn=_sdpa,
        ring_backend=ring_backend,
        ring_algorithm=ring_algorithm,
    )
    output.backward(local_grad_output)
    return output.detach(), (query.grad.detach(), key.grad.detach(), value.grad.detach())


def _local_shard(tensor):
    return shard_sequence(tensor, dist.get_rank(), SP_SIZE, dim=1).contiguous()


def _global_stats(actual, expected):
    difference = (actual.float() - expected.float()).abs()
    max_abs = difference.max()
    normalized = max_abs / expected.float().abs().max().clamp_min(1e-12)
    mismatches = torch.count_nonzero(actual != expected).to(torch.int64)
    total = torch.tensor(actual.numel(), device=actual.device, dtype=torch.int64)
    dist.all_reduce(max_abs, op=dist.ReduceOp.MAX)
    dist.all_reduce(normalized, op=dist.ReduceOp.MAX)
    dist.all_reduce(mismatches, op=dist.ReduceOp.SUM)
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    return max_abs.item(), normalized.item(), mismatches.item(), total.item()


def _assert_bitwise(name, actual, expected):
    max_abs, normalized, mismatches, total = _global_stats(actual, expected)
    if dist.get_rank() == 0:
        print(
            f"{name}: bitwise={mismatches == 0} mismatches={mismatches}/{total} "
            f"max_abs={max_abs:.3e} normalized={normalized:.3e}",
            flush=True,
        )
    assert mismatches == 0, f"{name} must be bitwise identical; {mismatches}/{total} values differ"


def _assert_close(name, actual, expected, *, rtol, atol):
    max_abs, normalized, mismatches, total = _global_stats(actual, expected)
    if dist.get_rank() == 0:
        print(
            f"{name}: bitwise={mismatches == 0} mismatches={mismatches}/{total} "
            f"max_abs={max_abs:.3e} normalized={normalized:.3e} rtol={rtol:.1e} atol={atol:.1e}",
            flush=True,
        )
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _fail_on_gathering(*_):
    raise AssertionError("a rotating ring stage gathered its keys and values")


def _enable_deterministic_mode():
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ulysses-degree", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--ring-backend", choices=("_native_cudnn",), default=None)
    parser.add_argument("--deterministic", action="store_true")
    # A length the four ranks cannot split evenly: the first shards hold one more row.
    parser.add_argument("--sequence-length", type=int, default=SHAPE[1])
    parser.add_argument("--ring-algorithm", choices=attention.RING_ALGORITHMS, default="rotate")
    args = parser.parse_args()
    ring_stage = args.ulysses_degree < SP_SIZE
    gathered = ring_stage and args.ring_algorithm == "gather"
    if not gathered:
        attention._gathered_key_value_attention = _fail_on_gathering

    if args.deterministic:
        _enable_deterministic_mode()
    if args.ring_backend is not None:
        # reference must run the same local kernel family as the ring op under test
        global _REFERENCE_BACKEND
        _REFERENCE_BACKEND = args.ring_backend
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    assert dist.get_world_size() == SP_SIZE

    ulysses_group, ring_group = _create_usp_groups(args.ulysses_degree)
    full_inputs = _make_full_inputs(device, args.sequence_length)
    usp_args = (ulysses_group, ring_group, args.ring_backend, args.ring_algorithm)
    kernel_tag = "" if args.ring_backend is None else "-cudnn"
    topology = f"sp4-u{args.ulysses_degree}r{SP_SIZE // args.ulysses_degree}{kernel_tag}"

    if ring_stage and not gathered and args.sequence_length % SP_SIZE:
        # the run chose to rotate, so members of unequal length are refused, on every rank
        try:
            _run_usp(*full_inputs, *usp_args)
        except ValueError as error:
            assert "--ring-algorithm gather" in str(error), error
        else:
            raise AssertionError("a rotating ring stage attended members of unequal length")
        dist.barrier()
        if dist.get_rank() == 0:
            print(f"{topology} refuses unequal lengths: PASS", flush=True)
        dist.destroy_process_group()
        return

    if args.deterministic:
        output_1, grads_1 = _run_usp(*full_inputs, *usp_args)
        output_2, grads_2 = _run_usp(*full_inputs, *usp_args)
        _assert_bitwise(f"{topology} deterministic forward", output_1, output_2)
        for name, actual, expected in zip(("dQ", "dK", "dV"), grads_1, grads_2, strict=True):
            _assert_bitwise(f"{topology} deterministic {name}", actual, expected)
        dist.barrier()
        if dist.get_rank() == 0:
            print(f"{topology} deterministic: PASS", flush=True)
        dist.destroy_process_group()
        return

    reference_output, reference_grads = _run_reference(*full_inputs)
    usp_output, usp_grads = _run_usp(*full_inputs, *usp_args)
    local_reference_output = _local_shard(reference_output)
    if args.ulysses_degree == SP_SIZE or gathered:
        _assert_bitwise(f"{topology} forward", usp_output, local_reference_output)
    else:
        rtol, atol = TOLERANCES[args.ulysses_degree]["forward"]
        _assert_close(f"{topology} forward", usp_output, local_reference_output, rtol=rtol, atol=atol)

    for name, actual, expected in zip(("dQ", "dK", "dV"), usp_grads, reference_grads, strict=True):
        local_expected = _local_shard(expected)
        if args.ulysses_degree == SP_SIZE or (gathered and name == "dQ"):
            _assert_bitwise(f"{topology} {name}", actual, local_expected)
        else:
            rtol, atol = TOLERANCES[args.ulysses_degree]["backward"]
            _assert_close(f"{topology} {name}", actual, local_expected, rtol=rtol, atol=atol)

    dist.barrier()
    if dist.get_rank() == 0:
        print(f"{topology}: PASS", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
