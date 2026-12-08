"""Adaptive active-stream concurrency controller driven by vLLM KV use & prefix cache hit rate.

Why monitor BOTH KV cache utilization and sliding-window prefix cache hit rate?
- `vllm:kv_cache_usage_perc` only counts blocks belonging to currently running requests.
- When too many games are active simultaneously (e.g., 50 streams on RTX PRO 6000), KV usage
  can remain below 92% while silently evicting cached prefixes of paused/thinking games.
  In our benchmarks, prefix cache hit rate collapsed from 89% -> 17% and generation throughput
  dropped by ~3x.
- By coupling KV hysteresis (`low=0.80`, `high=0.86`) with a 180s sliding-window prefix hit
  rate guard (`hit_low=0.83`, `hit_ok=0.87`), active concurrency stays in `[39, 48]` with ~89%
  hit rate, zero preemptions, and ~1,480 generated tokens/sec.
"""

from __future__ import annotations

import collections
import functools
import threading
import time
from typing import Any
from collections.abc import Callable
import urllib.request

from ..config import AdmissionConfig

MARKER = "#ARC3_ADMISSION"


def read_prometheus_metric(text: str, name: str) -> float | None:
    """Extract the maximum numeric value for Prometheus metric `name` (ignoring labels)."""
    best: float | None = None
    for line in text.splitlines():
        if not line.startswith(name) or line.startswith("#"):
            continue
        rest = line[len(name) :]
        if rest and rest[0] not in " {":
            continue
        try:
            value = float(line.rsplit(None, 1)[-1])
        except ValueError:
            continue
        best = value if best is None else max(best, value)
    return best


def fetch_vllm_metrics(url: str, timeout: float = 3.0) -> dict[str, float | None] | None:
    """Poll vLLM `/metrics` for KV usage and cumulative prefix cache hits/queries."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None

    def _counter(base_name: str) -> float | None:
        val = read_prometheus_metric(text, base_name + "_total")
        return read_prometheus_metric(text, base_name) if val is None else val

    return {
        "usage": read_prometheus_metric(text, "vllm:kv_cache_usage_perc"),
        "hits": _counter("vllm:prefix_cache_hits"),
        "queries": _counter("vllm:prefix_cache_queries"),
    }


class AdaptiveAdmission:
    """Dynamically resizes active game slots between `min_slots` and `max_slots`."""

    def __init__(
        self,
        gate: Any,
        config: AdmissionConfig | None = None,
        *,
        start_slots: int | None = None,
        metrics_fn: Callable[[], dict[str, float | None] | float | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[..., None] = print,
    ) -> None:
        config = config or AdmissionConfig()
        self.gate = gate
        self.config = config
        self.slots = config.start_slots if start_slots is None else start_slots
        self.min_slots = min(config.min_slots, self.slots)
        self.max_slots = max(config.max_slots, self.slots)
        self.metrics_fn = metrics_fn
        self.clock = clock
        self.log = log

        self.last_change: float = -1e9
        self.ups: int = 0
        self.downs: int = 0
        self.hit_downs: int = 0
        self.reads: int = 0
        self.misses: int = 0
        self.peak: int = self.slots
        self.last_hit_rate: float | None = None
        self.stop_event = threading.Event()
        self._samples: collections.deque[tuple[float, float, float]] = collections.deque()

    def _record_prefix_counters(self, now: float, hits: float | None, queries: float | None) -> None:
        if hits is None or queries is None:
            return
        if self._samples and queries < self._samples[-1][2]:
            # Server restarted and Prometheus counters reset to 0.
            self._samples.clear()
        self._samples.append((now, hits, queries))
        cutoff = now - self.config.hit_window_seconds
        while len(self._samples) > 1 and self._samples[1][0] <= cutoff:
            self._samples.popleft()

    def prefix_hit_rate(self) -> float | None:
        """Compute sliding-window prefix cache hit rate, or None if query volume is too small."""
        if len(self._samples) < 2:
            return None
        (_, h0, q0), (_, h1, q1) = self._samples[0], self._samples[-1]
        if q1 - q0 < self.config.hit_min_queries:
            return None
        return (h1 - h0) / (q1 - q0)

    def _resize(self, delta: int) -> None:
        with self.gate._cond:
            self.gate._free += delta
            if delta > 0:
                self.gate._pump()
        self.slots += delta
        self.peak = max(self.peak, self.slots)

    def tick(self) -> int:
        """Execute one control step; returns `+1`, `-1`, or `0` slot adjustment."""
        if self.metrics_fn is None:
            return 0
        sample = self.metrics_fn()
        now = self.clock()
        if isinstance(sample, dict):
            self._record_prefix_counters(now, sample.get("hits"), sample.get("queries"))
            usage = sample.get("usage")
        else:
            usage = sample

        if usage is None:
            self.misses += 1
            return 0

        self.reads += 1
        hit = self.last_hit_rate = self.prefix_hit_rate()
        with self.gate._cond:
            waiting = len(self.gate._waiting)

        cfg = self.config
        if (
            usage > cfg.kv_high
            and self.slots > self.min_slots
            and now - self.last_change >= cfg.step_down_cooldown_seconds
        ):
            self._resize(-1)
            self.downs += 1
            self.last_change = now
            self.log(f"{MARKER} kv {usage:.2f} > {cfg.kv_high} -> {self.slots} slots", flush=True)
            return -1

        if (
            hit is not None
            and hit < cfg.hit_low
            and self.slots > self.min_slots
            and now - self.last_change >= cfg.step_down_cooldown_seconds
        ):
            self._resize(-1)
            self.downs += 1
            self.hit_downs += 1
            self.last_change = now
            self.log(
                f"{MARKER} hit {hit:.2f} < {cfg.hit_low} (kv {usage:.2f}) -> {self.slots} slots",
                flush=True,
            )
            return -1

        if (
            usage < cfg.kv_low
            and waiting > 0
            and self.slots < self.max_slots
            and now - self.last_change >= cfg.step_up_cooldown_seconds
            and (hit is None or hit >= cfg.hit_ok)
        ):
            self._resize(+1)
            self.ups += 1
            self.last_change = now
            hit_str = "?" if hit is None else f"{hit:.2f}"
            self.log(
                f"{MARKER} kv {usage:.2f} < {cfg.kv_low}, hit {hit_str}, {waiting} waiting -> {self.slots} slots",
                flush=True,
            )
            return +1

        return 0

    def run_loop(self) -> None:
        """Background daemon polling loop until `stop_event` is set."""
        while not self.stop_event.wait(self.config.poll_interval_seconds):
            try:
                self.tick()
            except Exception as exc:
                self.log(f"{MARKER} error {exc!r}", flush=True)

    def status(self) -> dict[str, Any]:
        return {
            "slots": self.slots,
            "peak": self.peak,
            "ups": self.ups,
            "downs": self.downs,
            "hit_downs": self.hit_downs,
            "reads": self.reads,
            "misses": self.misses,
            "hit_rate": None if self.last_hit_rate is None else round(self.last_hit_rate, 3),
        }


def install_adaptive_admission(
    tool_agent: Any,
    metrics_url: str,
    config: AdmissionConfig | None = None,
    *,
    log: Callable[..., None] = print,
) -> Callable[[], AdaptiveAdmission | None]:
    """Wrap Duck `tool_agent._priority_gate` to start adaptive slot control on first acquisition."""
    config = config or AdmissionConfig()
    for attr in ("_priority_gate", "_PriorityGate"):
        if getattr(tool_agent, attr, None) is None:
            raise RuntimeError(f"Expected `{attr}` on Duck tool_agent module")

    orig_gate_fn = tool_agent._priority_gate
    holder: dict[str, AdaptiveAdmission | None] = {"adm": None}
    lock = threading.Lock()

    @functools.wraps(orig_gate_fn)
    def wrapped_priority_gate() -> Any:
        gate = orig_gate_fn()
        if gate is None:
            return None
        with lock:
            if holder["adm"] is None:
                start = max(1, int(tool_agent._max_active_streams()))
                adm = AdaptiveAdmission(
                    gate,
                    config=config,
                    start_slots=start,
                    metrics_fn=lambda: fetch_vllm_metrics(metrics_url),
                    log=log,
                )
                holder["adm"] = adm
                threading.Thread(
                    target=adm.run_loop, daemon=True, name="arc3-adaptive-admission"
                ).start()
                log(
                    f"{MARKER} ok start={start} bounds=[{adm.min_slots}..{adm.max_slots}] "
                    f"kv=[{config.kv_low},{config.kv_high}] hit=[{config.hit_low},{config.hit_ok}]",
                    flush=True,
                )
        return gate

    tool_agent._priority_gate = wrapped_priority_gate
    return lambda: holder["adm"]
