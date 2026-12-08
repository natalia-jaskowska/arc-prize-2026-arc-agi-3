"""Tests for Prometheus parsing and adaptive KV + prefix-hit-rate stream admission."""

from __future__ import annotations

import threading
import unittest

from arc3_agent.config import AdmissionConfig
from arc3_agent.scheduler.admission import AdaptiveAdmission, read_prometheus_metric


class _FakeGate:
    def __init__(self, free: int = 0, waiting: int = 5) -> None:
        self._cond = threading.Condition()
        self._free = free
        self._waiting = list(range(waiting))
        self.pumps = 0

    def _pump(self) -> None:
        self.pumps += 1


class TestAdaptiveAdmission(unittest.TestCase):
    def test_read_prometheus_metric_handles_labels_and_prefixes(self) -> None:
        sample = (
            "# HELP vllm:kv_cache_usage_perc KV cache usage\n"
            'vllm:kv_cache_usage_perc{engine="0"} 0.72\n'
            'vllm:kv_cache_usage_perc{engine="1"} 0.84\n'
            "vllm:kv_cache_usage_perc_extra 0.99\n"
            "vllm:prefix_cache_hits_total 900000\n"
        )
        self.assertAlmostEqual(read_prometheus_metric(sample, "vllm:kv_cache_usage_perc") or 0.0, 0.84)
        self.assertAlmostEqual(read_prometheus_metric(sample, "vllm:prefix_cache_hits_total") or 0.0, 900_000.0)
        self.assertIsNone(read_prometheus_metric(sample, "vllm:missing_metric"))

    def test_step_up_and_step_down_on_kv_and_prefix_hit_rate(self) -> None:
        gate = _FakeGate(free=0, waiting=10)
        now = [100.0]
        metrics = [{"usage": 0.75, "hits": 0.0, "queries": 0.0}]
        cfg = AdmissionConfig(
            start_slots=42,
            min_slots=39,
            max_slots=48,
            kv_low=0.80,
            kv_high=0.86,
            hit_low=0.83,
            hit_ok=0.87,
            step_up_cooldown_seconds=30.0,
            step_down_cooldown_seconds=20.0,
            hit_min_queries=300_000.0,
        )
        adm = AdaptiveAdmission(
            gate,
            config=cfg,
            metrics_fn=lambda: metrics[0],
            clock=lambda: now[0],
            log=lambda *a, **k: None,
        )

        # Low KV, hit rate unknown yet -> step up (+1 -> 43)
        self.assertEqual(adm.tick(), 1)
        self.assertEqual(adm.slots, 43)
        self.assertEqual(gate.pumps, 1)

        # High KV after cooldown -> step down (-1 -> 42)
        now[0] += 25.0
        metrics[0] = {"usage": 0.90, "hits": 360_000.0, "queries": 400_000.0}
        self.assertEqual(adm.tick(), -1)
        self.assertEqual(adm.slots, 42)

        # KV looks healthy (0.78), but prefix cache hit rate collapses to 0.50 -> step down (-1 -> 41)
        now[0] += 25.0
        metrics[0] = {"usage": 0.78, "hits": 560_000.0, "queries": 800_000.0}
        # Cumulative delta over window is 560k / 800k = 0.70 < 0.83
        self.assertEqual(adm.tick(), -1)
        self.assertEqual(adm.slots, 41)
        self.assertEqual(adm.hit_downs, 1)

    def test_counter_reset_on_server_restart(self) -> None:
        gate = _FakeGate(waiting=5)
        now = [0.0]
        samples = [
            {"usage": 0.82, "hits": 900_000.0, "queries": 1_000_000.0},
            {"usage": 0.82, "hits": 100.0, "queries": 200.0},  # counter dropped after restart
        ]
        idx = [0]
        adm = AdaptiveAdmission(
            gate,
            metrics_fn=lambda: samples[idx[0]],
            clock=lambda: now[0],
            log=lambda *a, **k: None,
        )
        adm.tick()
        now[0] += 10.0
        idx[0] = 1
        adm.tick()
        # Reset cleared old window -> insufficient new queries -> hit_rate is None
        self.assertIsNone(adm.prefix_hit_rate())


if __name__ == "__main__":
    unittest.main()
