"""vLLM runtime integration for packed INT4/INT6 QSA KV caches (with native FP8 draft bypass).

Keeps target QSA layers packed (e.g. `k4v4` = 288 B/slot vs 512 B/slot FP8) while allowing
specific layers (such as layer 48, the MTP draft layer) to remain on vLLM's native FP8 path
via `ARC_HTTP_QSA_NATIVE_LAYER_IDS=48`.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from .qsa_lowbit import HEAD_DIM, KV_HEADS, CacheFormat

_NATIVE_OWNERS: list[Any] = []


def current_format() -> CacheFormat:
    return CacheFormat(os.environ["ARC_HTTP_QSA_KV_FORMAT"])


def native_layer_ids() -> frozenset[int]:
    """Layer IDs (e.g. `48` for MTP draft) that remain on vLLM's native FP8 KV path."""
    raw = os.environ.get("ARC_HTTP_QSA_NATIVE_LAYER_IDS", "")
    return frozenset(int(x) for x in raw.split(",") if x.strip())


def native_receipt() -> dict[str, Any]:
    return {
        "format_version": 1,
        "mode": "fp8-native",
        "head_dim": HEAD_DIM,
        "slot_bytes": 2 * HEAD_DIM,
        "fp8_slot_bytes": 2 * HEAD_DIM,
        "main_kv_saving_fraction": 0.0,
        "scope": "native vLLM FP8-e4m3 main QSA (reshape_and_cache_flash + native reader)",
    }


def packed_config(
    native_config: tuple[int, int, int, int],
    selection_width: int,
) -> tuple[int, int, int, int]:
    """Keep native split-K parallelism while bounding register pressure (BLOCK_N=32, 4 warps)."""
    tiles = (selection_width + 31) // 32
    return 32, 4, tiles, min(native_config[3], tiles)


def install_owner(owner_cls: Any, impl_cls: Any) -> None:
    """Monkey-patch vLLM's QSA attention owner & flash impl to route packed vs native FP8 layers."""
    fmt = current_format()
    native_ids = native_layer_ids()
    original_init = owner_cls.__init__
    original_spec = owner_cls.get_kv_cache_spec
    original_update = impl_cls.do_kv_cache_update
    original_forward = impl_cls.forward_qsa

    def init(self: Any, **kwargs: Any) -> None:
        config = kwargs["vllm_config"]
        parallel = config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("Packed QSA HTTP profiles currently require TP1/PP1")
        if config.cache_config.cache_dtype not in ("fp8", "fp8_e4m3"):
            raise ValueError("Packed QSA uses the FP8 global cache configuration")
        original_init(self, **kwargs)
        if self.head_dim != fmt.head_dim or self.num_kv_heads != KV_HEADS:
            raise ValueError("Packed QSA requires the pinned Flash-Next 2x256 KV heads")
        is_native = kwargs["layer_id"] in native_ids
        self._arc_qsa_format = None if is_native else fmt
        if is_native:
            _NATIVE_OWNERS.append(self)

        receipt_row = dict(
            native_receipt() if is_native else fmt.receipt(),
            pid=os.getpid(),
            layer=self.layer_name,
            layer_id=kwargs["layer_id"],
            indexer_kv_dtype=self.indexer.indexer_kv_dtype,
            compressed_index_dtype=str(self.indexer.compressed_key_cache.dtype),
            raw_index_dtype=str(self.indexer.raw_key_cache.dtype),
        )
        root = Path(os.environ["ARC_HTTP_QSA_RECEIPTS"])
        root.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(self.layer_name.encode()).hexdigest()[:16]
        (root / f"qsa-{os.getpid()}-{key}.json").write_text(
            json.dumps(receipt_row, indent=2) + "\n", encoding="utf-8"
        )

    def spec(self: Any, vllm_config: Any) -> Any:
        base = original_spec(self, vllm_config)
        if self._arc_qsa_format is None:
            return base
        return replace(base, state_content_bytes=fmt.slot_bytes)

    def update(self: Any, layer: Any, key: Any, value: Any, kv_cache: Any, slot_mapping: Any) -> Any:
        if layer._arc_qsa_format is None:
            return original_update(self, layer, key, value, kv_cache, slot_mapping)
        store(key, value, kv_cache, slot_mapping, fmt, layer._k_scale_float)
        return None

    def forward(
        self: Any,
        layer: Any,
        query: Any,
        key: Any,
        value: Any,
        kv_cache: Any,
        attn_metadata: Any,
        output: Any,
        token_to_req: Any,
        use_prefill_config: bool,
        output_gate: Any,
        output_scale: Any = None,
        output_block_scale: Any = None,
    ) -> Any:
        if layer._arc_qsa_format is None:
            return original_forward(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                token_to_req,
                use_prefill_config,
                output_gate,
                output_scale,
                output_block_scale,
            )
        if output_scale is not None or output_block_scale is not None:
            raise ValueError("Packed QSA does not support fused output quantization")
        if (
            self.alibi_slopes is not None
            or self.sinks is not None
            or self.sliding_window != (-1, -1)
        ):
            raise ValueError("Unsupported packed QSA attention options")
        count = attn_metadata.num_actual_tokens
        output.zero_()
        if count:
            attention(
                query[:count],
                kv_cache,
                layer.topk_indices_buffer[:count],
                attn_metadata.block_table,
                token_to_req[:count],
                use_prefill_config,
                output[:count],
                output_gate[:count],
                fmt,
                layer._k_scale_float,
            )
        return output

    owner_cls.__init__ = init
    owner_cls.get_kv_cache_spec = spec
    impl_cls.do_kv_cache_update = update
    impl_cls.forward_qsa = forward


def validate_cache(cache: Any, fmt: CacheFormat) -> None:
    import torch

    if (
        cache.ndim != 4
        or cache.dtype != torch.uint8
        or cache.shape[1] != KV_HEADS
        or cache.shape[-1] != fmt.slot_bytes
        or cache.stride(-1) != 1
        or cache.storage_offset() % 2
        or any(s % 2 for s in cache.stride()[:3])
    ):
        raise ValueError("Packed QSA cache must be aligned [blocks, 2, tokens, slot_bytes] uint8")


def store(key: Any, value: Any, cache: Any, slots: Any, fmt: CacheFormat, key_scale: float) -> None:
    """Launch `store_side` Triton kernel for both keys and values into paged uint8 cache."""
    import torch

    from .qsa_triton_kernels import store_side

    validate_cache(cache, fmt)
    if (
        key.ndim != 3
        or value.shape != key.shape
        or key.shape[1:] != (KV_HEADS, HEAD_DIM)
        or key.dtype != torch.bfloat16
        or value.dtype != key.dtype
        or key.stride(-1) != 1
        or value.stride(-1) != 1
        or slots.ndim != 1
        or slots.stride(0) != 1
        or slots.dtype not in (torch.int32, torch.int64)
        or key.shape[0] < slots.numel()
        or not (key.device == value.device == cache.device == slots.device)
    ):
        raise ValueError("Invalid packed QSA cache-update tensors")
    if not math.isfinite(key_scale) or key_scale <= 0:
        raise ValueError("Invalid QSA key scale")
    if not slots.numel():
        return
    for source, bits, offset in ((key, fmt.key_bits, 0), (value, fmt.value_bits, fmt.key_bytes)):
        store_side[(slots.numel(), KV_HEADS, 1 if bits == 8 else HEAD_DIM // 64)](
            source,
            cache,
            slots,
            source.stride(0),
            source.stride(1),
            *cache.stride()[:3],
            cache.shape[0],
            key_scale,
            PAGE_SIZE=cache.shape[2],
            HEAD_DIM=HEAD_DIM,
            SIDE_OFFSET=offset,
            BITS=bits,
            GROUP_SIZE=64,
            num_warps=4,
        )


def attention(
    q: Any,
    cache: Any,
    indices: Any,
    table: Any,
    requests: Any,
    prefill: bool,
    out: Any,
    gate: Any,
    fmt: CacheFormat,
    key_scale: float,
) -> Any:
    """Launch fused packed split-K QSA attention kernel (and merge kernel when splits > 1)."""
    import torch
    import triton
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    validate_cache(cache, fmt)
    rows, heads, dim = q.shape
    if (
        dim != HEAD_DIM
        or heads % KV_HEADS
        or q.dtype != torch.bfloat16
        or out.shape != q.shape
        or out.dtype != q.dtype
        or q.stride(-1) != 1
        or out.stride(-1) != 1
        or indices.ndim != 2
        or indices.shape[0] != rows
        or indices.shape[1] < 2
        or table.ndim != 2
        or not all(table.shape)
        or requests.shape != (rows,)
        or requests.stride(0) != 1
        or indices.dtype != torch.int32
        or table.dtype != torch.int32
        or requests.dtype != torch.int32
        or indices.stride(-1) != 1
        or table.stride(-1) != 1
        or not gate.is_contiguous()
        or not all(x.device == q.device for x in (cache, indices, table, requests, out, gate))
    ):
        raise ValueError("Invalid packed QSA attention tensors")
    gate = gate.view_as(q)
    if not rows:
        return out
    columns = indices.shape[1] - 1
    block_n, warps, tiles, splits = packed_config(
        qsa._select_config(rows, KV_HEADS, prefill, columns, True), columns
    )
    partial = (
        out
        if splits == 1
        else torch.empty((splits, *q.shape), dtype=torch.float32, device=q.device)
    )
    lse = (
        out
        if splits == 1
        else torch.empty((splits, rows, heads), dtype=torch.float32, device=q.device)
    )
    qsa._arc_qsa_lowbit_splitk_kernel[(rows, KV_HEADS, splits)](
        q,
        cache,
        cache[..., fmt.key_bytes :],
        indices,
        table,
        requests,
        partial,
        lse,
        out,
        dim**-0.5 * (key_scale if fmt.key_bits == 8 else 1.0),
        1.0,
        gate,
        q.stride(0),
        q.stride(1),
        cache.stride(0),
        cache.stride(2),
        cache.stride(1),
        cache.stride(0),
        cache.stride(2),
        cache.stride(1),
        indices.stride(0),
        table.stride(0),
        out.stride(0),
        out.stride(1),
        gate.stride(0),
        gate.stride(1),
        rows,
        cache.shape[0],
        table.shape[0],
        TOPK=columns,
        PAGE_SIZE=cache.shape[2],
        PAGE_TABLE_WIDTH=table.shape[1],
        GROUP_SIZE=heads // KV_HEADS,
        HEAD_DIM=dim,
        NUM_QUERY_HEADS=heads,
        NUM_SPLITS=splits,
        NUM_TILES=tiles,
        BLOCK_M=triton.next_power_of_2(heads // KV_HEADS),
        BLOCK_N=block_n,
        KEY_BITS=fmt.key_bits,
        VALUE_BITS=fmt.value_bits,
        num_warps=warps,
        num_stages=2,
    )
    if splits != 1:
        qsa._qsa_merge_splitk_kernel[(rows, heads)](
            partial,
            lse,
            out,
            gate,
            out.stride(0),
            out.stride(1),
            gate.stride(0),
            gate.stride(1),
            rows,
            HEAD_DIM=dim,
            NUM_QUERY_HEADS=heads,
            NUM_SPLITS=splits,
            BLOCK_SPLITS=triton.next_power_of_2(splits),
            num_warps=2,
            num_stages=1,
        )
    return out


def warmup_attention(cache: Any, table: Any, *, num_query_heads: int, selection_width: int) -> list[tuple[int, int, int, int]]:
    """Ahead-of-time compile all packed split-K, merge, and `store_side` Triton kernels."""
    import torch
    import triton
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor as Tensor,
    )
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    from .qsa_triton_kernels import store_side

    fmt = current_format()
    validate_cache(cache, fmt)
    rows, heads, dim = 16, num_query_heads, HEAD_DIM
    q = Tensor(torch.bfloat16, shape=(rows, heads, dim))
    packed = Tensor(torch.uint8, shape=tuple(cache.shape), strides=tuple(cache.stride()))
    indices = Tensor(torch.int32, shape=(rows, selection_width + 1))
    block_table = Tensor(torch.int32, shape=tuple(table.shape), strides=tuple(table.stride()))
    requests = Tensor(torch.int32)
    profiles = {
        packed_config(
            qsa._select_config(n, KV_HEADS, prefill, selection_width, True),
            selection_width,
        )
        for n in range(1, 8193)
        for prefill in (False, True)
    }
    for block_n, warps, tiles, splits in sorted(profiles):
        partial = Tensor(torch.float32, shape=(splits, rows, heads, dim))
        lse = Tensor(torch.float32, shape=(splits, rows, heads))
        qsa._arc_qsa_lowbit_splitk_kernel.warmup(
            q, packed, packed, indices, block_table, requests, partial, lse, q,
            dim**-0.5, 1.0, q,
            heads * dim, dim,
            cache.stride(0), cache.stride(2), cache.stride(1),
            cache.stride(0), cache.stride(2), cache.stride(1),
            selection_width + 1, table.stride(0),
            heads * dim, dim, heads * dim, dim,
            rows, cache.shape[0], table.shape[0],
            TOPK=selection_width,
            PAGE_SIZE=cache.shape[2],
            PAGE_TABLE_WIDTH=table.shape[1],
            GROUP_SIZE=heads // KV_HEADS,
            HEAD_DIM=dim,
            NUM_QUERY_HEADS=heads,
            NUM_SPLITS=splits,
            NUM_TILES=tiles,
            BLOCK_M=triton.next_power_of_2(heads // KV_HEADS),
            BLOCK_N=block_n,
            KEY_BITS=fmt.key_bits,
            VALUE_BITS=fmt.value_bits,
            num_warps=warps,
            num_stages=2,
            grid=(rows, KV_HEADS, splits),
        )
        if splits != 1:
            qsa._qsa_merge_splitk_kernel.warmup(
                partial, lse, q, q,
                heads * dim, dim, heads * dim, dim,
                rows,
                HEAD_DIM=dim,
                NUM_QUERY_HEADS=heads,
                NUM_SPLITS=splits,
                BLOCK_SPLITS=triton.next_power_of_2(splits),
                num_warps=2,
                num_stages=1,
                grid=(rows, heads),
            )
    for bits, offset in ((fmt.key_bits, 0), (fmt.value_bits, fmt.key_bytes)):
        store_side.warmup(
            q, packed, Tensor(torch.int64),
            KV_HEADS * dim, dim,
            *cache.stride()[:3],
            cache.shape[0], 1.0,
            PAGE_SIZE=cache.shape[2],
            HEAD_DIM=dim,
            SIDE_OFFSET=offset,
            BITS=bits,
            GROUP_SIZE=64,
            num_warps=4,
            grid=(rows, KV_HEADS, 1 if bits == 8 else HEAD_DIM // 64),
        )
    for owner in _NATIVE_OWNERS:
        native_cache = owner.kv_cache
        if not native_cache.numel():
            raise RuntimeError("Native QSA layer cache is not bound at warmup")
        if native_cache.dtype != torch.uint8 or native_cache.shape[-1] != 2 * HEAD_DIM:
            raise ValueError("Native QSA layer did not get the FP8 cache view")
        qsa.warmup_qsa_sparse_paged_attention(
            native_cache,
            table,
            num_query_heads=owner.num_heads,
            selection_width=selection_width,
        )
    return sorted(profiles)


def verify_receipts(
    root: str | Path,
    mode: str,
    mtp: bool,
    native_ids: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    """Verify every QSA layer wrote its expected packed (or native FP8 draft) receipt."""
    fmt = CacheFormat(mode)
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in Path(root).glob("qsa-*.json")]
    expected = set(range(3, 48, 4)) | ({48} if mtp else set())
    native_set = frozenset(native_ids)

    def _wanted(row: dict[str, Any]) -> dict[str, Any]:
        return native_receipt() if row["layer_id"] in native_set else fmt.receipt()

    if (
        len(rows) != len(expected)
        or {r["layer_id"] for r in rows} != expected
        or not native_set <= expected
        or len({r["pid"] for r in rows}) != 1
        or any(any(r.get(k) != v for k, v in _wanted(r).items()) for r in rows)
    ):
        raise RuntimeError("Incomplete or mismatched packed QSA target/draft coverage")
    return dict(
        fmt.receipt(),
        layers=len(rows),
        target_layers=12,
        draft_layers=int(bool(mtp)),
        native_fp8_layers=sorted(native_set),
    )
