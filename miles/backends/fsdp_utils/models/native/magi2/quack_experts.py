"""BF16 grouped projections for MAGI-2 Base on Blackwell. Imported only when requested."""

import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import arith
from quack.activation import _maxnumf, _minnumf
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.math import unpack
from quack.epilogue.ops import Scalar
from quack.gemm_config import GemmConfig
from quack.gemm_interface import gemm
from triton.language.extra.cuda import libdevice


@triton.jit
def _build_gate(table, HIDDEN: tl.constexpr):
    # All possible gate outputs after the BF16 projection. Match _activation's FP32 operations.
    index = tl.program_id(0) * 256 + tl.arange(0, 256)
    raw = index.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    gate = tl.minimum(raw, 7.0)
    sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-1.702 * gate))
    tl.store(table + index, gate * sigmoid if HIDDEN else sigmoid)


@gemm_epilogue(outputs=("hidden",), mode="acc_pair", vectorize=False, ops={"table": Scalar("table", dtype=Int64)})
def _gate_up(acc, table):
    # Quack interleaves the two halves when reading B. Both projections must round before the activation.
    gate, up = unpack(acc)
    gate = Float32(BFloat16(gate))
    up = Float32(BFloat16(up))
    ptr = cute.make_ptr(Float32, table, cute.AddressSpace.gmem, assumed_align=4)
    values = cute.make_tensor(ptr, cute.make_layout(65536))
    bits = Int32(arith.bitcast(Int32.mlir_type, gate.ir_value()))
    hidden = values[(bits >> 16) & 65535]
    value = _maxnumf(_minnumf(up, 7.0), -7.0) + 1.0
    return {"D": acc, "hidden": hidden * value}


_GATE_CONFIG = GemmConfig(
    tile_m=128, tile_n=256, cluster_m=1, cluster_n=1, pingpong=False, device_capacity=10, is_dynamic_persistent=False
)


def gate_table(rows, hidden):
    table = rows.new_empty(65536, dtype=torch.float32)
    _build_gate[(256,)](table, hidden, enable_fp_fusion=False, enable_reflect_ftz=False)
    return table


def activated(rows, weight, offsets, *, retain=False):
    """Optionally save the interleaved BF16 gate/up pairs in the same epilogue that produces the activation."""
    if torch.cuda.get_device_capability(rows.device)[0] != 10:
        raise ValueError("Fused MAGI-2 expert projections require SM100 or SM103")
    table = gate_table(rows, True)
    hidden = rows.new_empty(len(rows), 2048)
    # concat_layout interleaves the columns of B. The raw D output has the same order.
    pairs = rows.new_empty(len(rows), 4096) if retain else None
    _gate_up(
        rows,
        weight.mT,
        None,
        table=table.data_ptr(),
        out={"hidden": hidden, "D": pairs} if retain else {"hidden": hidden},
        store_d=retain,
        cu_seqlens_m=offsets,
        config=_GATE_CONFIG,
        tuned=False,
        dynamic_scheduler=False,
        concat_layout=("B",),
    )
    return hidden, pairs


def project(rows, weight, offsets):
    return gemm(rows, weight, cu_seqlens_m=offsets, tuned=False)


@triton.jit
def _gather(X, Index, Y, M: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    src = tl.load(Index + row, row < M, other=0).to(tl.int32)
    values = tl.load(X + src[:, None] * 512 + col[None, :])
    tl.store(Y + row[:, None] * 512 + col[None, :], values, row[:, None] < M)


def gather(x, source):
    # Source is the inverse-permutation sort index divided by the fanout in run_by_head.
    y = x.new_empty(len(source), 512)
    _gather[(triton.cdiv(len(source), 32), 4)](x.contiguous(), source.contiguous(), y, len(source), num_warps=2)
    return y
