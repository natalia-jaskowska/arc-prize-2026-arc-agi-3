"""Typed configuration models for ARC-AGI-3 serving, D' scheduling, admission, and safety."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EngineConfig:
    """Single-GPU NVIDIA RTX PRO 6000 Blackwell vLLM serving configuration."""

    served_model_name: str = "qwen3.8-flash-next-reap360"
    host: str = "127.0.0.1"
    port: int = 8000
    gpu_memory_utilization: float = 0.94
    max_num_seqs: int = 48
    max_model_len: int = 147_072
    max_num_batched_tokens: int = 4_096
    cudagraph_max_size: int = 192
    kv_cache_mode: str = "k4v4"
    draft_and_indexer_kv_dtype: str = "fp8"
    mtp_num_speculative_tokens: int = 3
    kept_experts_per_layer: int = 360
    original_experts_per_layer: int = 512
    gdn_output_state_cache_mode: int = 2
    gdn_state_interval_tokens: int = 1_664
    max_image_pixels: int = 409_600  # 640x640
    reasoning_parser: str = "qwen3"
    tool_call_parser: str = "qwen3_coder"
    reasoning_effort: str = "xhigh"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def metrics_url(self) -> str:
        return f"{self.base_url}/metrics"

    @property
    def health_url(self) -> str:
        return f"{self.base_url}/health"


@dataclass(frozen=True)
class DPrimeParams:
    """Exact tuned D' game priority parameters from the 43.73 Public / 41.65 Private submission."""

    level_pow: float = 0.5
    eff_const: float = 450.0
    eff_pow: float = 2.5
    pace_pow: float = 0.4
    pace_ref: float = 30_000.0
    c_action: float = 0.1
    action_scale: float = 115.0
    c_token: float = 0.9
    token_scale: float = 675_659.0
    lin_floor: float = 0.1
    rel_pow: float = 0.5
    b1: float = 10.0
    b2: float = 14.0
    b3: float = 16.0
    fade: float = 0.6
    cold_bonus: float = 2.0

    def as_dict(self) -> dict[str, float]:
        return {
            "level_pow": self.level_pow,
            "eff_const": self.eff_const,
            "eff_pow": self.eff_pow,
            "pace_pow": self.pace_pow,
            "pace_ref": self.pace_ref,
            "c_action": self.c_action,
            "action_scale": self.action_scale,
            "c_token": self.c_token,
            "token_scale": self.token_scale,
            "lin_floor": self.lin_floor,
            "rel_pow": self.rel_pow,
            "b1": self.b1,
            "b2": self.b2,
            "b3": self.b3,
            "fade": self.fade,
            "cold_bonus": self.cold_bonus,
        }


@dataclass(frozen=True)
class AdmissionConfig:
    """Adaptive concurrency bounds & Prometheus KV / prefix-hit-rate hysteresis thresholds."""

    start_slots: int = 42
    min_slots: int = 39
    max_slots: int = 48
    kv_low: float = 0.80
    kv_high: float = 0.86
    hit_low: float = 0.83
    hit_ok: float = 0.87
    hit_window_seconds: float = 180.0
    hit_min_queries: float = 300_000.0
    poll_interval_seconds: float = 10.0
    step_up_cooldown_seconds: float = 30.0
    step_down_cooldown_seconds: float = 20.0


@dataclass(frozen=True)
class GuardConfig:
    """Process-watchdog and hard-deadline safety margins for the 9-hour Kaggle run."""

    competition_budget_seconds: float = 32_400.0
    game_stop_margin_seconds: float = 300.0
    engine_stop_margin_seconds: float = 60.0
    supervisor_kill_margin_seconds: float = 15.0
    poll_seconds: float = 20.0
    ready_timeout_seconds: float = 3_600.0
    max_restarts: int = 3
    settle_seconds: float = 20.0
    max_consecutive_failures_after_crash: int = 200


@dataclass(frozen=True)
class ARC3Config:
    engine: EngineConfig = field(default_factory=EngineConfig)
    priority: DPrimeParams = field(default_factory=DPrimeParams)
    admission: AdmissionConfig = field(default_factory=AdmissionConfig)
    guard: GuardConfig = field(default_factory=GuardConfig)

    @classmethod
    def from_json(cls, scheduler_path: str | Path) -> ARC3Config:
        raw: dict[str, Any] = json.loads(Path(scheduler_path).read_text(encoding="utf-8"))
        pr = raw.get("priority", {})
        ad = raw.get("admission", {})
        priority = DPrimeParams(
            level_pow=float(pr.get("level_pow", 0.5)),
            eff_const=float(pr.get("eff_const", 450.0)),
            eff_pow=float(pr.get("eff_pow", 2.5)),
            pace_pow=float(pr.get("pace_pow", 0.4)),
            pace_ref=float(pr.get("pace_ref", 30_000.0)),
            c_action=float(pr.get("c_action", 0.1)),
            action_scale=float(pr.get("action_scale", 115.0)),
            c_token=float(pr.get("c_token", 0.9)),
            token_scale=float(pr.get("token_scale", 675_659.0)),
            lin_floor=float(pr.get("lin_floor", 0.1)),
            rel_pow=float(pr.get("rel_pow", 0.5)),
            b1=float(pr.get("b1", 10.0)),
            b2=float(pr.get("b2", 14.0)),
            b3=float(pr.get("b3", 16.0)),
            fade=float(pr.get("fade", 0.6)),
            cold_bonus=float(pr.get("cold_bonus", 2.0)),
        )
        admission = AdmissionConfig(
            start_slots=int(ad.get("start_slots", 42)),
            min_slots=int(ad.get("min_slots", 39)),
            max_slots=int(ad.get("max_slots", 48)),
            kv_low=float(ad.get("kv_low", 0.80)),
            kv_high=float(ad.get("kv_high", 0.86)),
            hit_low=float(ad.get("hit_low", 0.83)),
            hit_ok=float(ad.get("hit_ok", 0.87)),
            hit_window_seconds=float(ad.get("hit_window_seconds", 180.0)),
            hit_min_queries=float(ad.get("hit_min_queries", 300_000.0)),
            poll_interval_seconds=float(ad.get("poll_interval_seconds", 10.0)),
            step_up_cooldown_seconds=float(ad.get("step_up_cooldown_seconds", 30.0)),
            step_down_cooldown_seconds=float(ad.get("step_down_cooldown_seconds", 20.0)),
        )
        return cls(priority=priority, admission=admission)
