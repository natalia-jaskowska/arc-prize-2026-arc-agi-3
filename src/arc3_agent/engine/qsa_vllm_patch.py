"""Opt-in AST source transforms wiring packed QSA Triton kernels into vLLM Qwen4Exp."""

from __future__ import annotations

import ast

OWNER_PATH = "vllm/models/qwen4_exp/nvidia/qsa.py"
OPS_PATH = "vllm/models/qwen4_exp/nvidia/ops/qsa.py"
WARMUP_PATH = "vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py"


def patch_owner(source: str) -> str:
    """Attach packed QSA owner/attention hooks to `vllm/models/qwen4_exp/nvidia/qsa.py`."""
    if "# ARC_HTTP_PACKED_QSA" in source:
        raise ValueError("Packed QSA hook already installed")
    result = (
        source
        + """
# ARC_HTTP_PACKED_QSA
from arc3_agent.engine.qsa_vllm_runtime import install_owner as _arc_install_lowbit
_arc_install_lowbit(Qwen4ExpQSAAttention, Qwen4ExpQSAFlashAttentionImpl)
"""
    )
    compile(result, OWNER_PATH, "exec")
    return result


def patch_ops(source: str) -> str:
    """Clone vLLM's sparse paged GQA split-K kernel and substitute packed register `load_tile`."""
    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_qsa_sparse_paged_gqa_splitk_kernel"
    )
    lines = source.splitlines(keepends=True)
    first = min((d.lineno for d in function.decorator_list), default=function.lineno) - 1
    kernel = "".join(lines[first : function.end_lineno])
    kernel = kernel.replace(function.name, "_arc_qsa_lowbit_splitk_kernel", 1)

    old = "    IS_FP8: tl.constexpr,"
    if kernel.count(old) != 1:
        raise ValueError("QSA kernel signature changed")
    kernel = kernel.replace(
        old, "    KEY_BITS: tl.constexpr,\n    VALUE_BITS: tl.constexpr,"
    )
    start = kernel.index("        keys = tl.load(")
    end = kernel.index("        scores = tl.dot(query, keys)")
    kernel = (
        kernel[:start]
        + """        keys = _arc_load_tile(
            k_cache_ptr
            + safe_page * stride_k_block
            + page_offset * stride_k_token
            + kv_head * stride_k_head,
            valid, KEY_BITS, HEAD_DIM, BLOCK_N, True,
        ).to(query.dtype)
        values = _arc_load_tile(
            v_cache_ptr
            + safe_page * stride_v_block
            + page_offset * stride_v_token
            + kv_head * stride_v_head,
            valid, VALUE_BITS, HEAD_DIM, BLOCK_N, False,
        ).to(tl.float16)
"""
        + kernel[end:]
    )
    fp8_start = kernel.index("        if IS_FP8:")
    fp8_end = kernel.index("        accumulator = tl.dot(", fp8_start)
    kernel = kernel[:fp8_start] + kernel[fp8_end:]
    if "IS_FP8" in kernel:
        raise ValueError("Unconverted FP8 assumption in packed QSA")

    result = (
        source
        + "\n\nfrom arc3_agent.engine.qsa_triton_kernels import load_tile as _arc_load_tile\n\n"
        + kernel
        + "\n"
    )
    compile(result, OPS_PATH, "exec")
    return result


def patch_warmup(source: str) -> str:
    """Redirect QSA Triton warmup to compile packed split-K and `store_side` variants."""
    old = """    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        warmup_qsa_sparse_paged_attention,
    )"""
    new = """    from arc3_agent.engine.qsa_vllm_runtime import (
        warmup_attention as warmup_qsa_sparse_paged_attention,
    )"""
    if source.count(old) != 1:
        raise ValueError("QSA warmup anchor changed")
    result = source.replace(old, new)
    compile(result, WARMUP_PATH, "exec")
    return result
