"""Tests for REAP360 expert pruning table validation, weight remapping, and GDN state cache spec."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from arc3_agent.engine.expert_prune import read_prune_table, remap_weights
from arc3_agent.engine.gdn_state_cache import GDNStateCacheSpec


class TestExpertPruneAndGDN(unittest.TestCase):
    def test_pinned_competition_reap360_table_is_valid(self) -> None:
        table_path = Path(__file__).resolve().parents[1] / "configs" / "expert_prune_table.json"
        keep, digest = read_prune_table(table_path)
        self.assertEqual(len(keep), 48)
        self.assertTrue(all(len(ids) == 360 for ids in keep.values()))
        self.assertEqual(len(digest), 64)

    def test_remap_weights_filters_experts_slices_router_and_preserves_mtp(self) -> None:
        keep = {0: [1, 3]}
        router_w = np.arange(4 * 2, dtype=np.float32).reshape(4, 2)
        stream = [
            ("model.language_model.layers.0.mlp.experts.0.w1.weight", np.zeros((2, 2))),
            ("model.language_model.layers.0.mlp.experts.1.w1.weight", np.ones((2, 2))),
            ("model.language_model.layers.0.mlp.experts.3.w1.weight", np.full((2, 2), 3.0)),
            ("model.language_model.layers.0.mlp.gate.weight", router_w),
            ("mtp.layers.0.mlp.experts.0.w1.weight", np.full((2, 2), 9.0)),
        ]
        counts = {"kept_tensors": 0, "dropped_tensors": 0, "experts": set(), "routers": set()}
        remapped = dict(
            remap_weights(
                stream,
                keep,
                select_rows=lambda arr, ids: arr[ids],
                counts=counts,
                original_experts=4,
            )
        )
        self.assertEqual(counts["kept_tensors"], 2)
        self.assertEqual(counts["dropped_tensors"], 1)
        self.assertIn("model.language_model.layers.0.mlp.experts.0.w1.weight", remapped)
        self.assertIn("model.language_model.layers.0.mlp.experts.1.w1.weight", remapped)
        self.assertTrue(np.all(remapped["model.language_model.layers.0.mlp.experts.0.w1.weight"] == 1.0))
        self.assertTrue(np.all(remapped["model.language_model.layers.0.mlp.experts.1.w1.weight"] == 3.0))
        self.assertEqual(remapped["model.language_model.layers.0.mlp.gate.weight"].shape, (2, 2))
        self.assertTrue(np.array_equal(remapped["model.language_model.layers.0.mlp.gate.weight"], router_w[[1, 3]]))
        # MTP draft weights untouched
        self.assertIn("mtp.layers.0.mlp.experts.0.w1.weight", remapped)

    def test_gdn_output_state_boundaries(self) -> None:
        spec = GDNStateCacheSpec(mode=2, block_size_tokens=1664, hash_unit_tokens=128)
        boundaries = spec.output_boundary_positions(prompt_tokens=2000, total_tokens=5200)
        self.assertEqual(boundaries, [3328, 4992])
        self.assertEqual(spec.full_attention_entry_tokens(total_tokens=5200, prompt_tokens=2000), 5120)
        self.assertIsNone(spec.full_attention_entry_tokens(total_tokens=2500, prompt_tokens=2000))


if __name__ == "__main__":
    unittest.main()
