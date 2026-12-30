"""Validation checks for futures ORB comparison/report generation.

These tests use synthetic CSV rows so they exercise only reporting, sizing,
and P/L math. They do not connect to IBKR and do not run ORB detection rules.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from config import ScannerConfig
from futures_orb_detector import (
    FUTURES_ORB_DIAGNOSTIC_CSV_COLUMNS,
    FUTURES_ORB_SIGNAL_CSV_COLUMNS,
)
from futures_orb_monitor import (
    FUTURES_ORB_COMPARISON_REVIEW_COLUMNS,
    FUTURES_ORB_OUTCOME_CSV_COLUMNS,
    FuturesORBMonitor,
)
from futures_orb_research import (
    exclude_lookahead_conflicted_rows,
    lookahead_conflicted_signal_ids,
)


class FuturesORBReportingTests(unittest.TestCase):
    """Check that ORB comparison output follows signal/outcome source files."""

    def setUp(self) -> None:
        self.config = ScannerConfig()
        self.monitor = FuturesORBMonitor(self.config)

    def test_signal_beats_later_rejected_diagnostic_and_dedupes(self) -> None:
        """A real signal must stay detected even if diagnostics later reject."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            signal = self._signal(symbol="MES", signal_id="mes-signal", risk=10.0)
            duplicate = dict(signal)
            duplicate["notes"] = "duplicate copy"
            self._write_csv(
                base / "signals.csv",
                [signal, duplicate],
                FUTURES_ORB_SIGNAL_CSV_COLUMNS,
            )
            self._write_csv(
                base / "outcomes.csv",
                [self._outcome_row(signal, first_outcome="TARGET_1R_HIT")],
                FUTURES_ORB_OUTCOME_CSV_COLUMNS,
            )
            self._write_csv(
                base / "diagnostics.csv",
                [self._diagnostic(signal, status="REJECTED")],
                FUTURES_ORB_DIAGNOSTIC_CSV_COLUMNS,
            )

            dataframe = self.monitor._build_comparison_dataframe(
                signal_path=base / "signals.csv",
                outcome_path=base / "outcomes.csv",
                diagnostic_path=base / "diagnostics.csv",
            )

        self.assertEqual(len(dataframe), 1)
        row = dataframe.iloc[0]
        self.assertTrue(bool(row["signal_detected"]))
        self.assertEqual(row["signal_id"], "mes-signal")
        self.assertNotEqual(row["plain_english_result"], "No signal for this ORB window.")

    def test_legacy_conflicting_candidate_is_flagged_for_performance_exclusion(
        self,
    ) -> None:
        """A candidate that flipped status is identified without rewriting CSVs."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data_dir = base / "data_20261008"
            data_dir.mkdir()
            signal = self._signal(symbol="MES", signal_id="unused", risk=10.0)
            rejected = self._diagnostic(signal, status="REJECTED")
            detected = self._diagnostic(signal, status="DETECTED")
            candidate_id = "MES|MESZ6|202612|15|legacy-candidate"
            rejected["candidate_id"] = candidate_id
            detected["candidate_id"] = candidate_id
            self._write_csv(
                data_dir / "futures_orb_diagnostics_20261008_all.csv",
                [rejected, detected],
                FUTURES_ORB_DIAGNOSTIC_CSV_COLUMNS,
            )

            conflicts = lookahead_conflicted_signal_ids(base)

        self.assertEqual(conflicts, {candidate_id})
        filtered, excluded = exclude_lookahead_conflicted_rows(
            pd.DataFrame(
                [
                    {"signal_id": candidate_id},
                    {"signal_id": "clean-candidate"},
                ]
            ),
            conflicts,
        )
        self.assertEqual(excluded, 1)
        self.assertEqual(filtered["signal_id"].tolist(), ["clean-candidate"])

    def test_mes_and_mym_size_under_200_risk_cap(self) -> None:
        """MES and MYM style point values can produce allowed contract counts."""
        mes = self._comparison_for_signal(
            self._signal(symbol="MES", signal_id="mes", risk=10.0)
        )
        mym = self._comparison_for_signal(
            self._signal(symbol="MYM", signal_id="mym", risk=100.0)
        )

        self.assertTrue(bool(mes["trade_allowed_midpoint_at_risk_cap"]))
        self.assertEqual(int(mes["contracts_midpoint_at_risk_cap"]), 4)
        self.assertEqual(float(mes["actual_risk_midpoint_dollars"]), 200.0)
        self.assertTrue(bool(mym["trade_allowed_midpoint_at_risk_cap"]))
        self.assertEqual(int(mym["contracts_midpoint_at_risk_cap"]), 4)
        self.assertEqual(float(mym["actual_risk_midpoint_dollars"]), 200.0)

    def test_mnq_skips_when_one_contract_exceeds_200_risk_cap(self) -> None:
        """MNQ should be disallowed when one contract risk is above the cap."""
        row = self._comparison_for_signal(
            self._signal(symbol="MNQ", signal_id="mnq", risk=101.0)
        )

        self.assertFalse(bool(row["trade_allowed_midpoint_at_risk_cap"]))
        self.assertEqual(int(row["contracts_midpoint_at_risk_cap"]), 0)
        self.assertEqual(float(row["actual_risk_midpoint_dollars"]), 0.0)
        self.assertIn("skipped under $200 risk cap", row["plain_english_result"])

    def test_daily_summary_uses_comparison_source(self) -> None:
        """The compact review should expose the key comparison answers."""
        row = self._comparison_for_signal(
            self._signal(symbol="MYM", signal_id="summary", risk=100.0)
        )
        summary = self.monitor._build_daily_summary_dataframe(
            pd.DataFrame([row], columns=FUTURES_ORB_COMPARISON_REVIEW_COLUMNS)
        )

        self.assertEqual(len(summary), 1)
        summary_row = summary.iloc[0]
        self.assertTrue(bool(summary_row["signal_detected"]))
        self.assertTrue(bool(summary_row["best_trade_allowed_under_risk_cap"]))
        self.assertEqual(summary_row["symbol"], "MYM")

    def test_full_exit_target_pnl_values(self) -> None:
        """Full exits should use actual risk dollars times the R target."""
        row = self._comparison_for_signal(
            self._signal(symbol="MES", signal_id="target", risk=10.0),
            first_outcome="TARGET_1R_HIT",
            targets_hit=True,
        )

        self.assertEqual(float(row["pnl_full_exit_1R_midpoint"]), 200.0)
        self.assertEqual(float(row["pnl_full_exit_1_5R_midpoint"]), 300.0)
        self.assertEqual(float(row["pnl_full_exit_2R_midpoint"]), 400.0)

    def test_stop_and_partial_management_pnl_values(self) -> None:
        """Stop-first and partial-at-1R scenarios should be calculated cleanly."""
        stop_row = self._comparison_for_signal(
            self._signal(symbol="MES", signal_id="stop", risk=10.0),
            first_outcome="STOP_HIT",
            targets_hit=False,
            stop_hit=True,
        )
        partial_row = self._comparison_for_signal(
            self._signal(symbol="MES", signal_id="partial", risk=10.0),
            first_outcome="TARGET_1R_HIT",
            targets_hit=True,
            breakeven_result="OPEN_AFTER_1R",
        )
        breakeven_row = self._comparison_for_signal(
            self._signal(symbol="MES", signal_id="breakeven", risk=10.0),
            first_outcome="TARGET_1R_HIT",
            targets_hit=False,
            one_r_hit=True,
            breakeven_result="BREAKEVEN_HIT_AFTER_1R",
        )
        unresolved_row = self._comparison_for_signal(
            self._signal(symbol="MES", signal_id="unresolved", risk=10.0),
            first_outcome="UNRESOLVED",
            targets_hit=False,
            stop_hit=False,
        )

        self.assertEqual(float(stop_row["pnl_full_exit_1R_midpoint"]), -200.0)
        self.assertEqual(
            float(partial_row["pnl_partial_1R_runner_2R_midpoint"]),
            300.0,
        )
        self.assertEqual(
            float(breakeven_row["pnl_partial_1R_runner_2R_midpoint"]),
            100.0,
        )
        self.assertTrue(pd.isna(unresolved_row["pnl_full_exit_1R_midpoint"]))

    def _comparison_for_signal(
        self,
        signal: dict,
        *,
        first_outcome: str = "TARGET_1R_HIT",
        targets_hit: bool = True,
        one_r_hit: bool | None = None,
        stop_hit: bool = False,
        breakeven_result: str = "OPEN_AFTER_1R",
    ) -> pd.Series:
        """Build one comparison row from synthetic source-of-truth CSVs."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._write_csv(base / "signals.csv", [signal], FUTURES_ORB_SIGNAL_CSV_COLUMNS)
            self._write_csv(
                base / "outcomes.csv",
                [
                    self._outcome_row(
                        signal,
                        first_outcome=first_outcome,
                        targets_hit=targets_hit,
                        one_r_hit=one_r_hit,
                        stop_hit=stop_hit,
                        breakeven_result=breakeven_result,
                    )
                ],
                FUTURES_ORB_OUTCOME_CSV_COLUMNS,
            )
            self._write_csv(base / "diagnostics.csv", [], FUTURES_ORB_DIAGNOSTIC_CSV_COLUMNS)
            dataframe = self.monitor._build_comparison_dataframe(
                signal_path=base / "signals.csv",
                outcome_path=base / "outcomes.csv",
                diagnostic_path=base / "diagnostics.csv",
            )
        self.assertEqual(len(dataframe), 1)
        return dataframe.iloc[0]

    @staticmethod
    def _signal(symbol: str, signal_id: str, risk: float) -> dict:
        """Create a synthetic SHORT ORB signal row."""
        entry = 1000.0
        row = {column: None for column in FUTURES_ORB_SIGNAL_CSV_COLUMNS}
        row.update(
            {
                "date": "2026-07-31",
                "symbol": symbol,
                "local_symbol": f"{symbol}U6",
                "contract_month": "202609",
                "strategy_name": "FUTURES_ORB",
                "orb_window_minutes": 15,
                "direction": "SHORT",
                "opening_range_start": "2026-07-31T09:30:00-04:00",
                "opening_range_end": "2026-07-31T09:45:00-04:00",
                "opening_range_size": risk * 2,
                "opening_range_size_atr_multiple": 1.2,
                "breakout_candle_time": "2026-07-31T09:46:00-04:00",
                "entry_price": entry,
                "stop_midpoint": entry + risk,
                "stop_opposite_side": entry + risk,
                "stop_1_5_atr": entry + risk,
                "stop_2_0_atr": entry + risk,
                "risk_midpoint_points": risk,
                "risk_opposite_points": risk,
                "risk_1_5_atr_points": risk,
                "risk_2_0_atr_points": risk,
                "risk_midpoint_dollars": risk * {"MES": 5, "MNQ": 2, "MYM": 0.5}.get(symbol, 5),
                "risk_opposite_dollars": risk * {"MES": 5, "MNQ": 2, "MYM": 0.5}.get(symbol, 5),
                "risk_1_5_atr_dollars": risk * {"MES": 5, "MNQ": 2, "MYM": 0.5}.get(symbol, 5),
                "risk_2_0_atr_dollars": risk * {"MES": 5, "MNQ": 2, "MYM": 0.5}.get(symbol, 5),
                "target_1R_midpoint": entry - risk,
                "target_1_5R_midpoint": entry - risk * 1.5,
                "target_2R_midpoint": entry - risk * 2,
                "target_1R_opposite": entry - risk,
                "target_1_5R_opposite": entry - risk * 1.5,
                "target_2R_opposite": entry - risk * 2,
                "target_1R_1_5_atr": entry - risk,
                "target_1_5R_1_5_atr": entry - risk * 1.5,
                "target_2R_1_5_atr": entry - risk * 2,
                "target_1R_2_0_atr": entry - risk,
                "target_1_5R_2_0_atr": entry - risk * 1.5,
                "target_2R_2_0_atr": entry - risk * 2,
                "measured_move_target": entry - risk * 3,
                "signal_id": signal_id,
            }
        )
        return row

    @staticmethod
    def _outcome_row(
        signal: dict,
        *,
        first_outcome: str,
        targets_hit: bool = True,
        one_r_hit: bool | None = None,
        stop_hit: bool = False,
        breakeven_result: str = "OPEN_AFTER_1R",
    ) -> dict:
        """Create a synthetic outcome row matching a signal."""
        one_r_status = "HIT" if (targets_hit or one_r_hit) else "NOT_HIT"
        target_status = "HIT" if targets_hit else "NOT_HIT"
        stop_status = "HIT" if stop_hit else "NOT_HIT"
        row = {column: None for column in FUTURES_ORB_OUTCOME_CSV_COLUMNS}
        row.update(
            {
                "date": signal["date"],
                "symbol": signal["symbol"],
                "local_symbol": signal["local_symbol"],
                "contract_month": signal["contract_month"],
                "strategy_name": "FUTURES_ORB",
                "orb_window_minutes": signal["orb_window_minutes"],
                "direction": signal["direction"],
                "signal_id": signal["signal_id"],
                "breakout_candle_time": signal["breakout_candle_time"],
                "entry_price": signal["entry_price"],
                "outcome_measured_move": target_status,
                "max_favorable_points": 20.0,
                "max_adverse_points": 5.0,
            }
        )
        for model in ("midpoint", "opposite", "1_5_atr", "2_0_atr"):
            first_column = f"first_outcome_{model}"
            stop_column = (
                "outcome_stop_opposite_side"
                if model == "opposite"
                else f"outcome_stop_{model}"
            )
            row[f"outcome_1R_{model}"] = one_r_status
            row[f"outcome_1_5R_{model}"] = target_status
            row[f"outcome_2R_{model}"] = target_status
            row[stop_column] = stop_status
            row[first_column] = first_outcome
            row[f"first_outcome_time_{model}"] = "2026-07-31T09:50:00-04:00"
            row[f"breakeven_after_1R_result_{model}"] = breakeven_result
        return row

    @staticmethod
    def _diagnostic(signal: dict, status: str) -> dict:
        """Create a diagnostic row for the same symbol/window as a signal."""
        row = {column: None for column in FUTURES_ORB_DIAGNOSTIC_CSV_COLUMNS}
        row.update(
            {
                "date": signal["date"],
                "symbol": signal["symbol"],
                "local_symbol": signal["local_symbol"],
                "contract_month": signal["contract_month"],
                "strategy_name": "FUTURES_ORB",
                "orb_window_minutes": signal["orb_window_minutes"],
                "diagnostic_time": "2026-07-31T10:00:00-04:00",
                "direction_checked": signal["direction"],
                "status": status,
                "rejection_reason": "later rejected check",
            }
        )
        return row

    @staticmethod
    def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
        """Write stable-column temporary CSV inputs for tests."""
        pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


if __name__ == "__main__":
    unittest.main()
