"""Game priority scheduling (D' / D'') and adaptive KV + prefix-hit-rate stream admission."""

from .admission import AdaptiveAdmission, fetch_vllm_metrics, install_adaptive_admission, read_prometheus_metric
from .dprime import (
    D2_STOP_DEFAULTS,
    DPRIME_COMPETITION_PARAMS,
    FormPace,
    GameState,
    d2_stop_reason,
    d_parts,
    d_priority,
    d_value,
    install_dprime,
)

__all__ = [
    "AdaptiveAdmission",
    "D2_STOP_DEFAULTS",
    "DPRIME_COMPETITION_PARAMS",
    "FormPace",
    "GameState",
    "d2_stop_reason",
    "d_parts",
    "d_priority",
    "d_value",
    "fetch_vllm_metrics",
    "install_adaptive_admission",
    "install_dprime",
    "read_prometheus_metric",
]
