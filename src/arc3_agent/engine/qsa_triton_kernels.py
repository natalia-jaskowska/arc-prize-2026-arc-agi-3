"""Fused Triton GPU kernels for packed INT4/INT6/FP8 QSA KV-cache writes and sparse reads.

Implements:
- `round_even`: IEEE round-to-nearest-even in FP32 (matching the CPU reference oracle).
- `store_side`: Quantizes per-64-dim groups into 4-bit or 6-bit packed little-endian
  bitstreams plus FP16 `(scale, min)` metadata directly into paged KV blocks.
- `load_tile`: Reads packed bytes and FP16 metadata once per page tile, expands in
  registers (`tl.interleave` for 4-bit; 3-byte 4-code unpacking for 6-bit), and transposes
  keys in-register before `tl.dot`.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def round_even(x):
    """Round-to-nearest-even matching CPU numpy.rint / IEEE 754 semantics."""
    lower = tl.floor(x)
    fraction = x - lower
    return lower + (
        (fraction > 0.5) | ((fraction == 0.5) & ((lower.to(tl.int32) & 1) != 0))
    ).to(tl.float32)


@triton.jit
def store_side(
    source,
    cache,
    slots,
    source_row_stride,
    source_head_stride,
    cache_block_stride,
    cache_head_stride,
    cache_token_stride,
    num_blocks,
    layer_scale,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SIDE_OFFSET: tl.constexpr,
    BITS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Quantize and pack one KV side (keys or values) into `[blocks, heads, tokens, slot_bytes]`."""
    row, head, group = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(slots + row).to(tl.int64)
    valid = (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    page, token = tl.maximum(slot, 0) // PAGE_SIZE, tl.maximum(slot, 0) % PAGE_SIZE
    base = (
        cache
        + page * cache_block_stride
        + head * cache_head_stride
        + token * cache_token_stride
        + SIDE_OFFSET
    )
    if BITS == 8:
        dims = tl.arange(0, HEAD_DIM)
        x = tl.load(
            source + row * source_row_stride + head * source_head_stride + dims,
            mask=valid,
            other=0,
        ).to(tl.float32)
        x = tl.minimum(tl.maximum(x / layer_scale, -448.0), 448.0)
        q = x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(base + dims, q, mask=valid)
    else:
        dims = group * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        x = tl.load(
            source + row * source_row_stride + head * source_head_stride + dims,
            mask=valid,
            other=0,
        ).to(tl.float32)
        lo = tl.min(x, 0)
        hi = tl.max(x, 0)
        scale = ((hi - lo) / ((1 << BITS) - 1)).to(tl.float16).to(tl.float32)
        scale = tl.where(scale > 0, scale, 1.0)
        bias = lo.to(tl.float16).to(tl.float32)
        scaled = (x - bias) / scale
        rounded = round_even(scaled)
        codes = tl.minimum(tl.maximum(rounded, 0), (1 << BITS) - 1).to(tl.uint32)
        byte = tl.arange(0, triton.next_power_of_2(GROUP_SIZE * BITS // 8))
        first, shift = (byte * 8) // BITS, (byte * 8) % BITS
        a = tl.gather(codes, tl.minimum(first, GROUP_SIZE - 1), axis=0)
        b = tl.gather(codes, tl.minimum(first + 1, GROUP_SIZE - 1), axis=0)
        b = tl.where(first + 1 < GROUP_SIZE, b, 0)
        packed = (a >> shift) | (b << (BITS - shift))
        tl.store(
            base + group * (GROUP_SIZE * BITS // 8) + byte,
            packed.to(tl.uint8),
            mask=valid & (byte < GROUP_SIZE * BITS // 8),
        )
        meta = (base + HEAD_DIM * BITS // 8 + group * 4).to(tl.pointer_type(tl.float16))
        tl.store(meta, scale, mask=valid)
        tl.store(meta + 1, bias, mask=valid)


@triton.jit
def load_tile(
    base,
    valid,
    BITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TRANSPOSE: tl.constexpr,
):
    """Load packed bytes and group `(scale, bias)` metadata once, then unpack in registers.

    Starts in `[tokens, packed_dims]` order for coalesced cache reads. Keys are transposed
    only after register unpacking; values remain token-major.
    """
    if BITS == 8:
        dims = tl.arange(0, HEAD_DIM)
        data = tl.load(base[:, None] + dims[None, :], valid[:, None], other=0)
        result = data.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    else:
        if BITS == 4:
            byte = tl.arange(0, HEAD_DIM // 2)
            packed = tl.load(base[:, None] + byte[None, :], valid[:, None], other=0).to(
                tl.uint32
            )
            codes = tl.interleave(packed & 15, packed >> 4)
        else:
            tl.static_assert(BITS == 6)
            # Four consecutive 6-bit values occupy exactly three bytes.
            group = tl.arange(0, HEAD_DIM // 4)
            ptr = base[:, None] + group[None, :] * 3
            a = tl.load(ptr, valid[:, None], other=0).to(tl.uint32)
            b = tl.load(ptr + 1, valid[:, None], other=0).to(tl.uint32)
            c = tl.load(ptr + 2, valid[:, None], other=0).to(tl.uint32)
            packed = a | (b << 8) | (c << 16)
            shift = tl.arange(0, 4) * 6
            codes = ((packed[:, :, None] >> shift[None, None, :]) & 63).reshape(
                BLOCK_N, HEAD_DIM
            )
        groups = tl.arange(0, HEAD_DIM // 64)
        meta = (base[:, None] + HEAD_DIM * BITS // 8 + groups[None, :] * 4).to(
            tl.pointer_type(tl.float16)
        )
        scale = tl.load(meta, valid[:, None], other=0).to(tl.float32)
        bias = tl.load(meta + 1, valid[:, None], other=0).to(tl.float32)
        grouped = codes.reshape(BLOCK_N, HEAD_DIM // 64, 64).to(tl.float32)
        result = (grouped * scale[:, :, None] + bias[:, :, None]).reshape(
            BLOCK_N, HEAD_DIM
        )
    if TRANSPOSE:
        return tl.trans(result)
    return result
