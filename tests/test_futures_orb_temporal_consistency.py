"""Regression coverage for causal Futures ORB historical rescans."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig
from futures_momentum import FuturesMomentumAnalyzer
from futures_orb_detector import (
    FUTURES_ORB_SIGNAL_CSV_COLUMNS,
    FuturesORBDetector,
)
from futures_orb_execution import evaluate_orb_entry_freshness
from futures_orb_monitor import FuturesORBMonitor
from futures_orb_paper_planner import select_priority_orb_signal
from futures_orb_research import FuturesORBResearchReporter


EASTERN = ZoneInfo("America/New_York")


class _AsOfMomentumAnalyzer:
    """Return deterministic momentum keyed to the requested historical cutoff."""

    def __init__(self, resolver) -> None:
        self.resolver = resolver
        self.calls: list[tuple[str, pd.Timestamp]] = []

    def analyze_as_of(
        self,
        bars,
        *,
        symbol,
        contract_local_symbol,
        contract_month,
        as_of,
        timeframe_minutes=5,
    ):
        timestamp = pd.Timestamp(as_of)
        self.calls.append((symbol, timestamp))
        bars_used = 0 if bars is None or bars.empty else 1
        return SimpleNamespace(
            momentum_direction=(
                self.resolver(symbol, timestamp) if bars_used else "NEUTRAL"
            ),
            timestamp=timestamp.to_pydatetime(),
            source_last_completed_bar=(
                timestamp - pd.Timedelta(minutes=timeframe_minutes)
            ).to_pydatetime(),
            bars_used=bars_used,
        )


class FuturesORBTemporalConsistencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = replace(
            ScannerConfig(),
            futures_orb_windows_minutes=(15, 20, 25),
            futures_orb_min_range_atr_multiple=0.0,
            futures_orb_max_range_atr_multiple=100.0,
            futures_orb_max_entry_extension_atr=100.0,
            futures_orb_breakout_close_strength_percent=1.0,
            futures_orb_require_momentum_alignment=True,
            futures_orb_allow_neutral_momentum=False,
        )
        self.bars_2min = self._two_minute_bars()
        self.bars_5min = self._five_minute_bars()

    def test_momentum_asof_excludes_bar_that_has_not_completed(self) -> None:
        analyzer = FuturesMomentumAnalyzer(self.config)
        bars = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    ["2026-10-08 09:45", "2026-10-08 09:50"]
                ).tz_localize(EASTERN),
                "open": [100.0, 100.0],
                "high": [101.0, 110.0],
                "low": [99.0, 99.0],
                "close": [100.0, 109.0],
                "volume": [1000.0, 1000.0],
            }
        )

        result = analyzer.analyze_as_of(
            bars,
            symbol="MES",
            contract_local_symbol="MESZ6",
            contract_month="202612",
            as_of=datetime(2026, 10, 8, 9, 50, tzinfo=EASTERN),
        )

        self.assertEqual(result.bars_used, 1)
        self.assertEqual(result.current_price, 100.0)
        self.assertEqual(
            result.source_last_completed_bar,
            datetime(2026, 10, 8, 9, 45, tzinfo=EASTERN),
        )

    def test_october_eighth_old_breakout_stays_rejected_after_momentum_turns_long(self):
        analyzer = _AsOfMomentumAnalyzer(
            lambda symbol, timestamp: (
                "NEUTRAL"
                if symbol == "MES" and timestamp <= self._timestamp("09:50")
                else "LONG"
            )
        )
        result = self._detect(
            analyzer,
            detection_time=self._datetime("10:11"),
            current_momentum="LONG",
        )

        diagnostic = self._diagnostic(result, 15)
        self.assertEqual(diagnostic.validation_status, "STRATEGY_REJECTED")
        self.assertEqual(diagnostic.momentum_direction_at_confirmation, "NEUTRAL")
        self.assertEqual(diagnostic.signal_confirmed_time, self._datetime("09:50"))
        self.assertIsNotNone(diagnostic.atr_at_confirmation)
        self.assertIsNotNone(diagnostic.quality_score_at_confirmation)
        self.assertFalse(any(signal.orb_window_minutes == 15 for signal in result.signals))
        self.assertIn(("MES", self._timestamp("09:50")), analyzer.calls)

    def test_valid_at_confirmation_stays_valid_after_momentum_weakens(self) -> None:
        analyzer = _AsOfMomentumAnalyzer(
            lambda symbol, timestamp: (
                "LONG"
                if symbol == "MES" and timestamp <= self._timestamp("09:50")
                else "NEUTRAL"
            )
        )
        result = self._detect(
            analyzer,
            detection_time=self._datetime("10:11"),
            current_momentum="NEUTRAL",
        )

        signal = next(signal for signal in result.signals if signal.orb_window_minutes == 15)
        self.assertEqual(signal.validation_status, "VALID")
        self.assertEqual(signal.momentum_direction_at_confirmation, "LONG")
        self.assertEqual(signal.signal_confirmed_time, self._datetime("09:50"))

        # A latest/current all-LONG map must not replace the signal's frozen
        # peer-market state when quality is recalculated later.
        quality = FuturesORBResearchReporter(self.config).quality_fields(
            signal.as_dict(),
            {symbol: "LONG" for symbol in ("MES", "MNQ", "M2K", "MYM")},
        )
        frozen_state = json.loads(signal.cross_market_state_at_confirmation)
        self.assertEqual(frozen_state["MNQ"], "NEUTRAL")
        self.assertEqual(quality["cross_market_confirming_count"], 0)
        self.assertEqual(quality["cross_market_neutral_count"], 3)
        self.assertEqual(
            quality["quality_score_at_confirmation"], quality["orb_quality_score"]
        )

    def test_priority_uses_25_minute_when_15_and_20_fail_asof_momentum(self) -> None:
        analyzer = _AsOfMomentumAnalyzer(
            lambda symbol, timestamp: (
                "LONG"
                if symbol == "MES" and timestamp >= self._timestamp("09:58")
                else "NEUTRAL"
            )
        )
        result = self._detect(
            analyzer,
            detection_time=self._datetime("10:11"),
            current_momentum="LONG",
        )

        self.assertEqual(self._diagnostic(result, 15).validation_status, "STRATEGY_REJECTED")
        self.assertEqual(self._diagnostic(result, 20).validation_status, "STRATEGY_REJECTED")
        self.assertEqual(self._diagnostic(result, 25).validation_status, "VALID")
        selected = select_priority_orb_signal(
            pd.DataFrame([signal.as_dict() for signal in result.signals]),
            use_priority_ladder=True,
        )
        self.assertIsNotNone(selected)
        self.assertEqual(int(selected["orb_window_minutes"]), 25)

    def test_late_same_time_data_can_validate_inside_freshness_window(self) -> None:
        analyzer = _AsOfMomentumAnalyzer(
            lambda symbol, timestamp: "LONG" if symbol == "MES" else "NEUTRAL"
        )
        result = self._detect(
            analyzer,
            detection_time=self._datetime("09:50:20"),
            current_momentum="LONG",
        )
        signal = next(signal for signal in result.signals if signal.orb_window_minutes == 15)
        freshness = evaluate_orb_entry_freshness(
            signal_bar_start=signal.breakout_candle_time,
            evaluated_at=self._datetime("09:50:20"),
            bar_minutes=2,
            max_delay_seconds=120,
        )

        self.assertTrue(freshness.fresh)
        self.assertEqual(freshness.entry_delay_seconds, 20.0)

    def test_incomplete_same_time_data_may_be_reevaluated_when_it_arrives(self) -> None:
        analyzer = _AsOfMomentumAnalyzer(
            lambda symbol, timestamp: "LONG" if symbol == "MES" else "NEUTRAL"
        )
        detector = FuturesORBDetector(self.config, momentum_analyzer=analyzer)
        missing = detector.detect(
            symbol="MES",
            local_symbol="MESZ6",
            contract_month="202612",
            bars_2min=self.bars_2min,
            bars_5min=self.bars_5min,
            futures_momentum_direction="LONG",
            detection_time=self._datetime("09:50:05"),
            momentum_bars_by_symbol={"MES": pd.DataFrame()},
        )
        completed = self._diagnostic(missing, 15)
        self.assertEqual(completed.validation_status, "EVALUATION_DATA_INCOMPLETE")
        self.assertFalse(any(signal.orb_window_minutes == 15 for signal in missing.signals))

        available = self._detect(
            analyzer,
            detection_time=self._datetime("09:50:20"),
            current_momentum="LONG",
        )
        self.assertTrue(any(signal.orb_window_minutes == 15 for signal in available.signals))

    def test_persisted_strategy_rejection_blocks_conflicting_signal(self) -> None:
        rejected = self._detect(
            _AsOfMomentumAnalyzer(
                lambda symbol, timestamp: "NEUTRAL" if symbol == "MES" else "LONG"
            ),
            detection_time=self._datetime("10:11"),
            current_momentum="LONG",
        )
        accepted = self._detect(
            _AsOfMomentumAnalyzer(
                lambda symbol, timestamp: "LONG" if symbol == "MES" else "NEUTRAL"
            ),
            detection_time=self._datetime("10:11"),
            current_momentum="LONG",
        )
        rejected_diagnostic = self._diagnostic(rejected, 15)
        accepted_signal = next(
            signal for signal in accepted.signals if signal.orb_window_minutes == 15
        )
        self.assertEqual(rejected_diagnostic.candidate_id, accepted_signal.signal_id)

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            diagnostic_path = base / "diagnostics.csv"
            signal_path = base / "signals.csv"
            monitor = FuturesORBMonitor(self.config)
            monitor._append_diagnostics(
                csv_path=diagnostic_path,
                diagnostics=[rejected_diagnostic],
            )
            saved, duplicates = monitor._append_unique_signal_rows(
                csv_path=signal_path,
                diagnostic_path=diagnostic_path,
                rows=[accepted_signal.as_dict()],
                columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS,
            )

        self.assertEqual(saved, 0)
        self.assertEqual(duplicates, 1)

    def test_historical_discovery_after_deadline_is_research_only_stale(self) -> None:
        analyzer = _AsOfMomentumAnalyzer(
            lambda symbol, timestamp: "LONG" if symbol == "MES" else "NEUTRAL"
        )
        result = self._detect(
            analyzer,
            detection_time=self._datetime("09:53"),
            current_momentum="LONG",
        )
        signal = next(signal for signal in result.signals if signal.orb_window_minutes == 15)
        freshness = evaluate_orb_entry_freshness(
            signal_bar_start=signal.breakout_candle_time,
            evaluated_at=self._datetime("09:53"),
            bar_minutes=2,
            max_delay_seconds=120,
        )

        self.assertFalse(freshness.fresh)
        self.assertEqual(freshness.rejection_reason, "STALE_ORB_ENTRY")
        self.assertEqual(freshness.entry_delay_seconds, 180.0)

    def _detect(self, analyzer, *, detection_time, current_momentum):
        detector = FuturesORBDetector(
            self.config,
            momentum_analyzer=analyzer,
        )
        return detector.detect(
            symbol="MES",
            local_symbol="MESZ6",
            contract_month="202612",
            bars_2min=self.bars_2min,
            bars_5min=self.bars_5min,
            futures_momentum_direction=current_momentum,
            detection_time=detection_time,
            momentum_bars_by_symbol={
                symbol: self.bars_5min
                for symbol in ("MES", "MNQ", "M2K", "MYM")
            },
        )

    @staticmethod
    def _diagnostic(result, window):
        return next(
            diagnostic
            for diagnostic in result.diagnostics
            if diagnostic.orb_window_minutes == window
        )

    @staticmethod
    def _datetime(clock_text: str) -> datetime:
        resolved = clock_text if clock_text.count(":") == 2 else f"{clock_text}:00"
        return datetime.fromisoformat(f"2026-10-08T{resolved}-04:00")

    @staticmethod
    def _timestamp(clock_text: str) -> pd.Timestamp:
        return pd.Timestamp(f"2026-10-08T{clock_text}:00-04:00")

    @staticmethod
    def _five_minute_bars() -> pd.DataFrame:
        timestamps = pd.date_range(
            "2026-10-08 09:30",
            "2026-10-08 10:10",
            freq="5min",
            tz=EASTERN,
        )
        return pd.DataFrame(
            {
                "date": timestamps,
                "open": 99.0,
                "high": 100.0,
                "low": 95.0,
                "close": 99.0,
                "volume": 1000.0,
            }
        )

    @staticmethod
    def _two_minute_bars() -> pd.DataFrame:
        timestamps = pd.date_range(
            "2026-10-08 09:30",
            "2026-10-08 10:10",
            freq="2min",
            tz=EASTERN,
        )
        bars = pd.DataFrame(
            {
                "date": timestamps,
                "open": 99.0,
                "high": 99.5,
                "low": 98.5,
                "close": 99.0,
                "volume": 1000.0,
            }
        )
        updates = {
            "09:48": (99.5, 101.2, 99.4, 101.0),
            "09:50": (101.0, 101.7, 100.8, 101.5),
            "09:56": (101.0, 102.2, 100.9, 102.0),
        }
        for clock_text, values in updates.items():
            mask = bars["date"] == pd.Timestamp(
                f"2026-10-08T{clock_text}:00-04:00"
            )
            bars.loc[mask, ["open", "high", "low", "close"]] = values
        return bars


if __name__ == "__main__":
    unittest.main()
