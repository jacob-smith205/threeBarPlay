"""Regression tests for ETF ORB exit-truncated outcome accounting.

The tests call only the research outcome calculator. They do not connect to
IBKR, submit orders, or exercise ETF ORB signal-generation rules.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from config import ScannerConfig
from etf_orb_research import ETFORBResearchMonitor


class ETFORBOutcomeAccountingTests(unittest.TestCase):
    """Verify official results stop at each model's independent first exit."""

    def setUp(self) -> None:
        self.monitor = ETFORBResearchMonitor(ScannerConfig())

    def test_a_long_immediately_hits_stop(self) -> None:
        signal = self._signal("LONG")
        outcome = self._calculate_outcome(
            signal,
            99.0,
            [("09:48", 100.0, 100.2, 98.8, 99.2)],
        )

        self.assertTrue(outcome["stop_hit"])
        self.assertEqual(outcome["trade_exit_reason"], "STOP_HIT")
        self.assertEqual(outcome["trade_result_R"], -1.0)
        self.assertEqual(outcome["trade_result_classification"], "LOSS")

    def test_b_short_immediately_hits_stop(self) -> None:
        signal = self._signal("SHORT")
        outcome = self._calculate_outcome(
            signal,
            101.0,
            [("09:48", 100.0, 101.2, 99.8, 100.8)],
        )

        self.assertTrue(outcome["stop_hit"])
        self.assertEqual(outcome["trade_exit_price"], 101.0)
        self.assertEqual(outcome["trade_result_R"], -1.0)

    def test_c_one_r_before_later_stop_is_retained(self) -> None:
        signal = self._signal("LONG")
        outcome = self._calculate_outcome(
            signal,
            99.0,
            [
                ("09:48", 100.0, 101.1, 99.5, 100.8),
                ("09:50", 100.8, 100.9, 98.9, 99.1),
            ],
        )

        self.assertTrue(outcome["hit_1R"])
        self.assertEqual(outcome["time_to_1R"], 2.0)
        self.assertEqual(outcome["trade_result_R"], -1.0)

    def test_d_post_stop_two_r_is_diagnostic_only(self) -> None:
        signal = self._signal("LONG")
        outcome = self._calculate_outcome(
            signal,
            99.0,
            [
                ("09:48", 100.0, 100.3, 98.8, 99.1),
                ("09:50", 99.1, 102.2, 99.0, 102.0),
            ],
        )

        self.assertFalse(outcome["hit_2R"])
        self.assertTrue(outcome["post_exit_hit_2R"])
        self.assertTrue(outcome["full_day_hit_2R"])
        self.assertEqual(outcome["trade_result_R"], -1.0)

    def test_e_positive_eod_mark_when_stop_survives(self) -> None:
        signal = self._signal("LONG")
        outcome = self._calculate_outcome(
            signal,
            99.0,
            [("15:54", 100.0, 101.0, 99.5, 100.5)],
        )

        self.assertFalse(outcome["stop_hit"])
        self.assertEqual(outcome["trade_exit_reason"], "EOD_MARK")
        self.assertAlmostEqual(outcome["trade_result_R"], 0.5)

    def test_f_negative_eod_mark_above_stop(self) -> None:
        signal = self._signal("LONG")
        outcome = self._calculate_outcome(
            signal,
            99.0,
            [("15:54", 100.0, 100.2, 99.2, 99.5)],
        )

        self.assertFalse(outcome["stop_hit"])
        self.assertEqual(outcome["trade_exit_reason"], "EOD_MARK")
        self.assertAlmostEqual(outcome["trade_result_R"], -0.5)

    def test_g_stop_models_are_independent(self) -> None:
        signal = self._signal("LONG")
        bars = [("15:54", 100.0, 100.4, 98.5, 99.0)]

        tight = self._calculate_outcome(signal, 99.0, bars, model="MIDPOINT")
        wide = self._calculate_outcome(signal, 98.0, bars, model="2_0_ATR")

        self.assertTrue(tight["stop_hit"])
        self.assertEqual(tight["trade_result_R"], -1.0)
        self.assertFalse(wide["stop_hit"])
        self.assertEqual(wide["trade_exit_reason"], "EOD_MARK")
        self.assertAlmostEqual(wide["trade_result_R"], -0.5)

    def test_h_same_bar_stop_target_is_conservative_ambiguity(self) -> None:
        signal = self._signal("LONG")
        outcome = self._calculate_outcome(
            signal,
            99.0,
            [("09:48", 100.0, 101.2, 98.8, 100.5)],
        )

        self.assertEqual(outcome["first_event"], "AMBIGUOUS")
        self.assertTrue(outcome["same_bar_ambiguity"])
        self.assertFalse(outcome["hit_1R"])
        self.assertEqual(outcome["trade_result_R"], -1.0)

    def test_mfe_and_mae_stop_at_exit_while_full_day_is_preserved(self) -> None:
        signal = self._signal("LONG")
        outcome = self._calculate_outcome(
            signal,
            99.0,
            [
                ("09:48", 100.0, 100.7, 99.0, 99.2),
                ("09:50", 99.2, 105.0, 99.1, 104.5),
            ],
        )

        self.assertAlmostEqual(outcome["max_favorable_R"], 0.7)
        self.assertAlmostEqual(outcome["max_adverse_R"], -1.0)
        self.assertEqual(outcome["trade_result_R"], -1.0)
        self.assertAlmostEqual(outcome["full_day_max_favorable_R"], 5.0)
        self.assertAlmostEqual(outcome["post_exit_max_favorable_R"], 5.0)

    def test_legacy_stopped_rows_are_minus_one_in_cumulative_math(self) -> None:
        rows = pd.DataFrame(
            [
                {
                    "stop_hit": True,
                    "full_day_result_R": -1.8600237248,
                },
                {
                    "stop_hit": False,
                    "full_day_result_R": 0.4,
                },
            ]
        )

        results = self.monitor._official_result_series(rows)

        self.assertEqual(results.tolist(), [-1.0, 0.4])

    def test_open_intraday_trade_remains_unresolved(self) -> None:
        signal = self._signal("LONG")
        outcome = self.monitor._outcome_row(
            signal,
            "MIDPOINT",
            99.0,
            self._bars([("10:00", 100.0, 100.5, 99.5, 100.3)]),
            horizon_complete=False,
        )

        self.assertEqual(outcome["trade_exit_reason"], "UNRESOLVED")
        self.assertIsNone(outcome["trade_result_R"])
        self.assertEqual(outcome["trade_result_classification"], "UNRESOLVED")
        summary = self.monitor._summarize_official_results(pd.DataFrame([outcome]))
        self.assertEqual(int(summary.iloc[0]["unresolved"]), 1)
        self.assertTrue(pd.isna(summary.iloc[0]["average_R"]))

    def _calculate_outcome(
        self,
        signal: dict,
        stop: float,
        bars: list[tuple[str, float, float, float, float]],
        *,
        model: str = "MIDPOINT",
    ) -> dict:
        return self.monitor._outcome_row(
            signal,
            model,
            stop,
            self._bars(bars),
            horizon_complete=True,
        )

    @staticmethod
    def _signal(direction: str) -> dict:
        sign = 1 if direction == "LONG" else -1
        return {
            "signal_id": f"test|{direction}",
            "date": "2026-10-06",
            "symbol": "TEST",
            "orb_window_minutes": 15,
            "direction": direction,
            "entry_price": 100.0,
            "breakout_candle_time": "2026-10-06T09:46:00-04:00",
            "measured_move_target": 100.0 + sign * 3.0,
        }

    @staticmethod
    def _bars(
        rows: list[tuple[str, float, float, float, float]],
    ) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "date": pd.Timestamp(f"2026-10-06T{clock}:00-04:00"),
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": 1000,
                }
                for clock, open_price, high, low, close in rows
            ]
        )


if __name__ == "__main__":
    unittest.main()
