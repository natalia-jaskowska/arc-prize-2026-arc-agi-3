"""Tests for packed INT4/INT6 QSA KV-cache ABI, Triton kernel AST, vLLM patches, and CPU quantizer."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

import numpy as np

from arc3_agent.engine.gdn_state_cache import GDN_PATCH_HUNKS, apply_gdn_patch_text
from arc3_agent.engine.qsa_lowbit import (
    HEAD_DIM,
    CacheFormat,
    dequantize_side,
    pack_codes,
    quantize_side,
    unpack_codes,
)
from arc3_agent.engine.qsa_vllm_patch import patch_owner, patch_warmup
from arc3_agent.engine.qsa_vllm_runtime import packed_config


class TestQSALowbitKV(unittest.TestCase):
    def test_k4v4_layout_and_memory_savings(self) -> None:
        fmt = CacheFormat("k4v4")
        receipt = fmt.receipt()
        self.assertEqual(fmt.key_bytes, 144)
        self.assertEqual(fmt.slot_bytes, 288)
        self.assertAlmostEqual(receipt["main_kv_saving_fraction"], 0.4375, places=6)

    def test_pack_and_unpack_roundtrip_4bit_and_6bit(self) -> None:
        rng = np.random.default_rng(42)
        for bits in (4, 6):
            codes = rng.integers(0, 1 << bits, size=(3, 5, HEAD_DIM), dtype=np.uint8)
            packed = pack_codes(codes, bits)
            unpacked = unpack_codes(packed, bits, HEAD_DIM)
            self.assertTrue(np.array_equal(codes, unpacked))

    def test_quantize_dequantize_accuracy(self) -> None:
        rng = np.random.default_rng(7)
        values = rng.normal(0.0, 1.5, size=(4, HEAD_DIM)).astype(np.float32)

        q4 = quantize_side(values, bits=4)
        self.assertEqual(q4.shape, (4, 144))
        rec4 = dequantize_side(q4, bits=4)
        mae4 = float(np.mean(np.abs(values - rec4)))
        self.assertLess(mae4, 0.25)

        q6 = quantize_side(values, bits=6)
        self.assertEqual(q6.shape, (4, 208))
        rec6 = dequantize_side(q6, bits=6)
        mae6 = float(np.mean(np.abs(values - rec6)))
        self.assertLess(mae6, 0.06)
        self.assertLess(mae6, mae4)

    def test_triton_kernels_module_syntax_and_exports(self) -> None:
        kernels_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "arc3_agent"
            / "engine"
            / "qsa_triton_kernels.py"
        )
        tree = ast.parse(kernels_path.read_text(encoding="utf-8"))
        fn_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue({"round_even", "store_side", "load_tile"}.issubset(fn_names))

    def test_packed_config_and_vllm_source_patches(self) -> None:
        self.assertEqual(packed_config((64, 2, 16, 8), selection_width=256), (32, 4, 8, 8))
        self.assertEqual(packed_config((64, 2, 16, 16), selection_width=128), (32, 4, 4, 4))

        patched_owner = patch_owner("class Qwen4ExpQSAAttention: pass\nclass Qwen4ExpQSAFlashAttentionImpl: pass\n")
        self.assertIn("arc3_agent.engine.qsa_vllm_runtime", patched_owner)
        with self.assertRaises(ValueError):
            patch_owner(patched_owner)

        warmup_src = (
            "def f():\n"
            "    from vllm.models.qwen4_exp.nvidia.ops.qsa import (\n"
            "        warmup_qsa_sparse_paged_attention,\n"
            "    )\n"
        )
        patched_warmup = patch_warmup(warmup_src)
        self.assertIn("arc3_agent.engine.qsa_vllm_runtime", patched_warmup)

    def test_gdn_patch_hunks_apply_cleanly(self) -> None:
        synthetic_source = "\n".join(old for old, _ in GDN_PATCH_HUNKS)
        patched = apply_gdn_patch_text(synthetic_source)
        self.assertIn("ARC3_GDN_OUTPUT_STATE_CACHE_SWITCH", patched)
        self.assertIn("_cache_output_partial_block", patched)


if __name__ == "__main__":
    unittest.main()
