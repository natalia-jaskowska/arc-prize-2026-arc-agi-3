"""ARC Prize 2026 (ARC-AGI-3) — 32nd Place Silver Medal / 19th Public LB Solution.

Public LB: 43.73 (19th) | Private LB: 41.65 (32nd / 4,923 teams, Silver Medal)
"""

from .config import AdmissionConfig, DPrimeParams, EngineConfig, GuardConfig
from .engine.expert_prune import read_prune_table, remap_weights
from .engine.qsa_lowbit import CacheFormat, dequantize_side, pack_codes, quantize_side, unpack_codes
from .harness.rolling_summary import CLOSED_THINK, SUMMARY_REQUEST_PROMPT, SummaryPrefill
from .harness.summary_compat import restore_closed_summary
from .runtime.server_guard import ServerGuard
from .scheduler.admission import AdaptiveAdmission, fetch_vllm_metrics, read_prometheus_metric
from .scheduler.dprime import (
    DPRIME_COMPETITION_PARAMS,
    FormPace,
    GameState,
    d2_stop_reason,
    d_parts,
    d_priority,
    d_value,
)

__all__ = [
    "AdaptiveAdmission",
    "AdmissionConfig",
    "CLOSED_THINK",
    "CacheFormat",
    "DPRIME_COMPETITION_PARAMS",
    "DPrimeParams",
    "EngineConfig",
    "FormPace",
    "GameState",
    "GuardConfig",
    "SUMMARY_REQUEST_PROMPT",
    "ServerGuard",
    "SummaryPrefill",
    "d2_stop_reason",
    "d_parts",
    "d_priority",
    "d_value",
    "dequantize_side",
    "fetch_vllm_metrics",
    "pack_codes",
    "quantize_side",
    "read_prometheus_metric",
    "read_prune_table",
    "remap_weights",
    "restore_closed_summary",
    "unpack_codes",
]

__version__ = "1.0.0"
