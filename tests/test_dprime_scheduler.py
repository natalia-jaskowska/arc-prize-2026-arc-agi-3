"""Tests for D' priority formula, FormPace tracker, tail fade, and D'' early stopping."""

from __future__ import annotations

import unittest

from arc3_agent.scheduler.dprime import (
    DPRIME_COMPETITION_PARAMS,
    FormPace,
    GameState,
    d2_stop_reason,
    d_parts,
    d_priority,
    d_value,
    rank_games,
)


class TestDPrimeScheduler(unittest.TestCase):
    def test_form_pace_mean_tokens_per_clear(self) -> None:
        pace = FormPace()
        self.assertEqual(pace.cost_multiplier(), 0.0)
        pace.record_completion(20_000)
        pace.record_completion(40_000)
        self.assertAlmostEqual(pace.cost_multiplier(), 30_000.0)

    def test_efficiency_and_pace_monotonicity(self) -> None:
        # Fewer actions -> strictly higher score
        low_act = d_value(level=2, actions=10, tokens=10_000, pace=30_000, total_levels=8, phi=0.0)
        high_act = d_value(level=2, actions=250, tokens=10_000, pace=30_000, total_levels=8, phi=0.0)
        self.assertGreater(low_act, high_act)

        # Faster historical pace (fewer tokens per clear) -> strictly higher score
        fast = d_value(level=3, actions=20, tokens=20_000, pace=15_000, total_levels=8, phi=0.0)
        slow = d_value(level=3, actions=20, tokens=20_000, pace=120_000, total_levels=8, phi=0.0)
        self.assertGreater(fast, slow)

    def test_tail_fade_shifts_priority_from_levels_left_to_current_level(self) -> None:
        fresh = GameState("fresh_10lvl", level=1, actions=0, tokens=0, total_levels=10)
        near_clear = GameState(
            "near_clear_lvl8",
            level=8,
            actions=10,
            tokens=10_000,
            mean_tokens_per_clear=15_000,
            total_levels=8,
        )
        # Early in run (phi=1.0): levels-left bonus (16) puts fresh game ahead
        early = rank_games([fresh, near_clear], remaining_run_fraction=0.95)
        self.assertEqual(early[0][0].game_id, "fresh_10lvl")

        # Near deadline (phi=0.0): bonus vanishes, fast deep game wins cleanly
        late = rank_games([fresh, near_clear], remaining_run_fraction=0.0)
        self.assertEqual(late[0][0].game_id, "near_clear_lvl8")

    def test_first_level_cold_bonus_only_applies_on_level_one(self) -> None:
        score_l1_zero, _ = d_parts(1, 0, 0, 0, 10, params=DPRIME_COMPETITION_PARAMS)
        score_l1_mid, _ = d_parts(1, 0, 200_000, 0, 10, params=DPRIME_COMPETITION_PARAMS)
        # Cold bonus boosts level-1 score while tokens are moderate (before patience dominates)
        self.assertGreater(score_l1_mid, score_l1_zero)
        self.assertGreaterEqual(d_priority(GameState("g", 1, 0, 0, total_levels=10)), 1)

    def test_d2_early_stop_reasons(self) -> None:
        self.assertEqual(d2_stop_reason(180_000, 180_000, 0, False, 5000.0), "level")
        self.assertIsNone(d2_stop_reason(50_000, 50_000, 1, True, 5000.0))
        # Pace = 100,000 tok/level -> 0.75 * 100,000 = 75,000 > 63 * 100 = 6,300 -> stop by pace
        self.assertEqual(d2_stop_reason(0, 200_000, 2, True, 100.0), "pace")
        # Not a new clear -> pace check skipped
        self.assertIsNone(d2_stop_reason(0, 200_000, 2, False, 100.0))


if __name__ == "__main__":
    unittest.main()
