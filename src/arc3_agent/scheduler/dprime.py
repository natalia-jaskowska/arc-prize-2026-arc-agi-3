"""D' game priority scheduler, FormPace tracker, and D'' early-stop rule for ARC-AGI-3.

Across 110 hidden ARC-AGI-3 games sharing 39-48 active inference slots, D' dynamically ranks
waiting games at each context-trim handover:

    priority = (level_value * efficiency * pace * patience * first_level_bonus)
             + (levels_left_bonus * tail_fade)

where:
    level_value       = (1 + 0.5 * (level - 1)) * norm(total_levels)
    efficiency        = (eff_const / (eff_const + actions)) ** 2.5
    pace              = clip((30_000 / mean_tokens_per_clear) ** 0.4, 0.25, 4.0)  [1.0 before first clear]
    patience          = 0.1 * max(0.1, 1 - actions / 115) + 0.9 * max(0.1, 1 - tokens / T_scale)
    T_scale           = token_scale * clip(pace_or_ref / 30_000, 0.5, 2.0) ** 0.5
    first_level_bonus = 1 + cold_bonus * tokens / (token_scale + tokens)        [only when level == 1]
    levels_left_bonus = {0: 0, 1: 10, 2: 14, >=3: 16}
    tail_fade         = clamp(tail_fraction, 0, 1)  [fades linearly to 0 over the last 60% of the run]

Unstarted games enter the same D' priority queue (level=1, actions=0, tokens=0) rather than
jumping ahead via a separate fresh-game band.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading
import time
from typing import Any

from ..config import DPrimeParams

DPRIME_COMPETITION_PARAMS = DPrimeParams()
PRIORITY_SCALE: float = 1_000.0

D2_STOP_DEFAULTS: dict[str, float] = {
    "level_tokens": 175_000.0,
    "pace_c": 0.75,
    "slot_rate": 63.0,
}


@dataclass(frozen=True)
class GameState:
    """Snapshot of a game's current level progress used to evaluate D' priority."""

    game_id: str
    level: int
    actions: float
    tokens: float
    mean_tokens_per_clear: float = 0.0
    total_levels: int | None = None

    @property
    def cost_multiplier(self) -> float:
        """Duck harness PrioritySnapshot compatibility attribute."""
        return self.mean_tokens_per_clear


class FormPace:
    """Tracks mean generated tokens per cleared level (drop-in replacement for ProgressPace)."""

    def __init__(self) -> None:
        self.completed: int = 0
        self.tokens: float = 0.0

    def record_completion(self, tokens_used: float, reference_tokens: float = 0.0) -> None:
        del reference_tokens
        self.completed += 1
        self.tokens += max(0.0, float(tokens_used))

    def cost_multiplier(self) -> float:
        """Return mean generated tokens per cleared level (0.0 before the first clear)."""
        return self.tokens / self.completed if self.completed > 0 else 0.0


def _normalize_total_levels(total_levels: Any) -> int:
    try:
        n = int(total_levels)
    except (TypeError, ValueError):
        return 10
    return n if n > 0 else 10


def d_parts(
    level: int,
    actions: float,
    tokens: float,
    pace: float,
    total_levels: int | None,
    params: DPrimeParams = DPRIME_COMPETITION_PARAMS,
) -> tuple[float, float]:
    """Compute `(current_level_score, levels_left_bonus)` for the D' formula."""
    lvl = max(1, int(level))
    n = _normalize_total_levels(total_levels)
    n_clamped = min(10, max(6, n))
    norm = 55.0 / (n_clamped * (n_clamped + 1) / 2.0)

    a = max(0.0, float(actions))
    t = max(0.0, float(tokens))

    # Level depth * action efficiency * clearing pace
    score = (1.0 + params.level_pow * (lvl - 1)) * norm
    score *= (params.eff_const / (params.eff_const + a)) ** params.eff_pow
    if pace > 0.0:
        score *= min(4.0, max(0.25, (params.pace_ref / max(1.0, pace)) ** params.pace_pow))

    # Linear patience decay with floor (10% action, 90% pace-scaled tokens)
    rel = pace if pace > 0.0 else params.pace_ref
    scaled_tokens = params.token_scale * (min(2.0, max(0.5, rel / params.pace_ref)) ** params.rel_pow)
    patience = (
        params.c_action * max(params.lin_floor, 1.0 - a / params.action_scale)
        + params.c_token * max(params.lin_floor, 1.0 - t / scaled_tokens)
    )
    score *= patience

    # Saturating exploration bonus before the first level is cleared
    if lvl == 1 and params.cold_bonus > 0.0:
        score *= 1.0 + params.cold_bonus * t / (params.token_scale + t)

    remaining = max(0, n - lvl)
    bonus = (0.0, params.b1, params.b2, params.b3)[min(remaining, 3)]
    return score, bonus


def d_value(
    level: int,
    actions: float,
    tokens: float,
    pace: float,
    total_levels: int | None,
    phi: float = 1.0,
    params: DPrimeParams = DPRIME_COMPETITION_PARAMS,
) -> float:
    """Return continuous D' priority value for a game state and tail-fade factor `phi` in [0, 1]."""
    current_score, bonus = d_parts(level, actions, tokens, pace, total_levels, params=params)
    return current_score + bonus * min(1.0, max(0.0, float(phi)))


def d_priority(
    state: Any,
    *,
    tail_fraction: float | None = None,
    params: DPrimeParams = DPRIME_COMPETITION_PARAMS,
    **_ignored: Any,
) -> int:
    """Drop-in integer priority function compatible with Duck / Milestone 2 `_PriorityGate`."""
    phi = 1.0 if tail_fraction is None else min(1.0, max(0.0, float(tail_fraction)))
    pace = float(getattr(state, "cost_multiplier", 0.0) or 0.0)
    value = d_value(
        state.level,
        state.actions,
        state.tokens,
        pace,
        getattr(state, "total_levels", None),
        phi=phi,
        params=params,
    )
    return max(1, int(value * PRIORITY_SCALE))


def rank_games(
    games: list[GameState],
    *,
    remaining_run_fraction: float = 1.0,
    params: DPrimeParams = DPRIME_COMPETITION_PARAMS,
) -> list[tuple[GameState, int]]:
    """Rank games descending by D' priority given the remaining fraction of the total run."""
    tail_fraction = (
        remaining_run_fraction / params.fade if params.fade > 0.0 else 1.0
    )
    scored = [
        (game, d_priority(game, tail_fraction=tail_fraction, params=params))
        for game in games
    ]
    return sorted(scored, key=lambda pair: (-pair[1], pair[0].game_id))


def d2_stop_reason(
    level_tokens: float,
    total_tokens: float,
    cleared: int,
    new_clear: bool,
    remaining_seconds: float | None,
    params: dict[str, float] | None = None,
) -> str | None:
    """Optional D'' early-stopping detector for stalled or mathematically unfinishable games.

    Returns `"level"` if token spend on the current level exceeds `level_tokens`, `"pace"` if
    immediately after clearing a level `pace_c * mean_tokens_per_clear` exceeds the tokens a
    single slot can generate in `remaining_seconds`, or `None` to keep playing.
    """
    cfg = D2_STOP_DEFAULTS if params is None else params
    if level_tokens >= cfg["level_tokens"]:
        return "level"
    if new_clear and cleared > 0 and remaining_seconds is not None:
        pace = total_tokens / cleared
        if cfg["pace_c"] * pace > cfg["slot_rate"] * max(0.0, float(remaining_seconds)):
            return "pace"
    return None


def install_dprime(
    tool_agent: Any,
    solver: Any,
    *,
    params: DPrimeParams = DPRIME_COMPETITION_PARAMS,
) -> dict[str, Any]:
    """Install D' priority & unified unstarted-game queueing onto Duck/Milestone 2 modules."""
    for attr in (
        "priority_value",
        "ProgressPace",
        "_PriorityGate",
        "PrioritySnapshot",
        "_PRIORITY_UNTRIMMED_BASE",
        "_PRIORITY_BAND",
    ):
        if not hasattr(tool_agent, attr):
            raise RuntimeError(f"Expected `{attr}` on Duck tool_agent module")

    session_cls = getattr(solver, "_HarnessGameSession", None)
    if session_cls is None or not callable(getattr(session_cls, "play", None)):
        raise RuntimeError("Expected `_HarnessGameSession.play` on Duck solver module")

    gate_cls = tool_agent._PriorityGate
    for attr in ("acquire", "_enqueue_and_wait", "_snapshot_priority"):
        if not callable(getattr(gate_cls, attr, None)):
            raise RuntimeError(f"Expected `{attr}` on `_PriorityGate`")

    tool_agent.priority_value = lambda state, tail_fraction=None, **kw: d_priority(
        state, tail_fraction=tail_fraction, params=params, **kw
    )
    tool_agent.ProgressPace = FormPace
    os.environ["ARC3_PRIORITY_PACE"] = "1"
    os.environ["ARC3_PRIORITY_REFRESH_QUEUE"] = "1"
    os.environ["ARC3_PRIORITY_TAIL_FADE"] = "1"
    os.environ["ARC3_PRIORITY_TAIL_FADE_FRACTION"] = str(params.fade)

    stats = {"fresh_replaced": 0}
    tls = threading.local()

    if not getattr(session_cls.play, "_arc3_dprime", False):
        orig_play = session_cls.play

        def wrapped_play(self: Any, *args: Any, **kwargs: Any) -> Any:
            run = getattr(getattr(self, "game", None), "game_run", None)
            tls.total_levels = getattr(run, "number_of_levels", None)
            try:
                return orig_play(self, *args, **kwargs)
            finally:
                tls.total_levels = None

        wrapped_play._arc3_dprime = True  # type: ignore[attr-defined]
        session_cls.play = wrapped_play

    if not getattr(gate_cls.acquire, "_arc3_dprime", False):
        orig_acquire = gate_cls.acquire
        fresh_floor = tool_agent._PRIORITY_UNTRIMMED_BASE - tool_agent._PRIORITY_BAND
        snapshot_cls = tool_agent.PrioritySnapshot

        def wrapped_acquire(self: Any, priority: int) -> Any:
            if priority < fresh_floor:
                return orig_acquire(self, priority)
            snap = snapshot_cls(1, 0, 0.0, 0.0, getattr(tls, "total_levels", None))
            value = self._snapshot_priority(snap, time.monotonic())
            with self._cond:
                self._enqueue_and_wait(value, snap)
            stats["fresh_replaced"] += 1
            return None

        wrapped_acquire._arc3_dprime = True  # type: ignore[attr-defined]
        gate_cls.acquire = wrapped_acquire

    return stats
