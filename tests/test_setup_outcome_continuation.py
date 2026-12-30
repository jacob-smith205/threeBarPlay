"""Tests for stock outcome tracking after new-signal discovery closes."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig, _build_stock_outcome_tracking_jobs, dated_output_dir
from setup_detector import SETUP_SIGNAL_CSV_COLUMNS, SetupSignal
from setup_monitor import SetupMonitor
from setup_outcome_tracker import SetupOutcomeTracker


EASTERN = ZoneInfo("America/New_York")


class _DetectorMustNotRun:
    def detect(self, *_args, **_kwargs):
        raise AssertionError("Outcome-only monitoring must not run setup discovery.")


class _OutcomeDataManager:
    def __init__(self, config: ScannerConfig, bars_by_ticker: dict[str, pd.DataFrame]):
        self.scanner_config = config
        self.bars_by_ticker = bars_by_ticker
        self.requested: list[str] = []

    async def get_stock_bars(self, ticker, **_kwargs):
        self.requested.append(ticker)
        return self.bars_by_ticker.get(ticker, pd.DataFrame()).copy()

    def filter_completed_current_session_bars(self, bars, as_of):
        if bars.empty:
            return bars
        reference = pd.Timestamp(as_of)
        return bars[(bars["date"] + pd.Timedelta(minutes=5)) <= reference].copy()


class SetupOutcomeContinuationTests(unittest.TestCase):
    def test_delayed_outcome_jobs_begin_after_discovery_and_reach_eod(self):
        delayed = _build_stock_outcome_tracking_jobs(True)
        live = _build_stock_outcome_tracking_jobs(False)
        self.assertEqual((delayed[0].hour, delayed[0].minute), (12, 21))
        self.assertEqual((delayed[-1].hour, delayed[-1].minute), (16, 16))
        self.assertEqual((live[0].hour, live[0].minute), (12, 6))
        self.assertEqual((live[-1].hour, live[-1].minute), (16, 1))
        self.assertTrue(all(job.job_type == "outcome_monitor" for job in delayed))

    def test_late_signal_continues_after_cutoff_without_new_discovery(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(ScannerConfig(), output_dir=base)
                initial_time = datetime(2026, 10, 14, 12, 16, tzinfo=EASTERN)
                later_time = datetime(2026, 10, 14, 12, 21, tzinfo=EASTERN)
                signal = self._signal("KLAC", target=178.64, stop=180.215)
                signal_path = self._write_signals(base, initial_time, [signal])
                tracker = SetupOutcomeTracker()
                tracker.update_daily_outcomes(
                    signal_daily_path=signal_path,
                    session_bars_by_ticker={
                        "KLAC": self._bars([("12:10", 179.8, 180.0, 179.5, 179.7)])
                    },
                    detection_time=initial_time,
                    output_dir=base,
                )
                monitor = SetupMonitor(
                    detector=_DetectorMustNotRun(),
                    outcome_tracker=tracker,
                )
                manager = _OutcomeDataManager(
                    config,
                    {
                        "KLAC": self._bars(
                            [
                                ("12:10", 179.8, 180.0, 179.5, 179.7),
                                ("12:15", 179.6, 179.8, 178.5, 178.7),
                            ]
                        )
                    },
                )
                before_count = len(pd.read_csv(signal_path))
                tickers, _ = monitor.unresolved_outcome_tickers(base, later_time)
                result = await monitor.monitor_existing_outcomes(
                    tickers,
                    manager,
                    detection_time=later_time,
                )
                outcome = pd.read_csv(result.daily_path).iloc[0]
                after_count = len(pd.read_csv(signal_path))
                return tickers, manager.requested, outcome, before_count, after_count

        tickers, requested, outcome, before_count, after_count = asyncio.run(run())
        self.assertEqual(tickers, ["KLAC"])
        self.assertEqual(requested, ["KLAC"])
        self.assertEqual(outcome["outcome"], "TARGET_HIT")
        self.assertGreater(int(outcome["bars_checked_after_trigger"]), 0)
        self.assertEqual(before_count, after_count)

    def test_resolved_and_non_signal_symbols_are_not_monitored(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            observed = datetime(2026, 10, 14, 13, 0, tzinfo=EASTERN)
            signal_path = self._write_signals(
                base,
                observed,
                [
                    self._signal("KLAC"),
                    self._signal("AMD", signal_id="amd-signal"),
                ],
            )
            daily_dir = dated_output_dir(base, observed)
            outcome_path = daily_dir / "setup_outcomes_20261014_all.csv"
            tracker = SetupOutcomeTracker()
            tracker.update_daily_outcomes(
                signal_daily_path=signal_path,
                session_bars_by_ticker={
                    "AMD": self._bars([("12:15", 100.0, 103.0, 99.5, 102.0)])
                },
                detection_time=observed,
                output_dir=base,
            )
            outcomes = pd.read_csv(outcome_path)
            outcomes.loc[outcomes["ticker"] == "AMD", "outcome"] = "TARGET_HIT"
            outcomes.to_csv(outcome_path, index=False)
            tickers = tracker.unresolved_signal_tickers(
                signal_daily_path=signal_path,
                outcome_daily_path=outcome_path,
            )
            self.assertEqual(tickers, ["KLAC"])

    def test_eod_refresh_uses_last_completed_bar_instead_of_shutdown_state(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(ScannerConfig(), output_dir=base)
                observed = datetime(2026, 10, 14, 16, 16, tzinfo=EASTERN)
                signal = self._signal("KLAC", target=150.0, stop=220.0)
                self._write_signals(base, observed, [signal])
                manager = _OutcomeDataManager(
                    config,
                    {
                        "KLAC": self._bars(
                            [
                                ("12:15", 179.7, 180.0, 179.2, 179.5),
                                ("15:55", 181.0, 181.5, 180.5, 181.2),
                            ]
                        )
                    },
                )
                monitor = SetupMonitor(detector=_DetectorMustNotRun())
                tickers, _ = monitor.unresolved_outcome_tickers(base, observed)
                result = await monitor.monitor_existing_outcomes(
                    tickers,
                    manager,
                    detection_time=observed,
                )
                return pd.read_csv(result.daily_path).iloc[0]

        outcome = asyncio.run(run())
        self.assertEqual(outcome["outcome"], "UNRESOLVED")
        self.assertEqual(int(outcome["bars_checked_after_trigger"]), 2)
        self.assertIn("15:55:00", outcome["final_timestamp_checked"])
        self.assertIn("Target and stop not touched", outcome["notes"])

    @staticmethod
    def _signal(
        ticker: str,
        *,
        signal_id: str | None = None,
        target: float = 101.0,
        stop: float = 99.0,
    ) -> SetupSignal:
        return SetupSignal(
            ticker=ticker,
            signal_id=signal_id or f"{ticker.lower()}-signal",
            direction="SHORT" if ticker == "KLAC" else "LONG",
            setup_type="3_BAR",
            bar1_timestamp=datetime(2026, 10, 14, 12, 0, tzinfo=EASTERN),
            trigger_timestamp=datetime(2026, 10, 14, 12, 10, tzinfo=EASTERN),
            bar1_open=180.6,
            bar1_high=180.78,
            bar1_low=179.65,
            bar1_close=179.73,
            bar1_volume=168492.0,
            entry_trigger=179.69 if ticker == "KLAC" else 100.0,
            stop_price=stop,
            risk_per_share=0.525 if ticker == "KLAC" else 1.0,
            target_price=target,
            detection_time=datetime(2026, 10, 14, 12, 16, tzinfo=EASTERN),
            status="DETECTED",
        )

    @staticmethod
    def _write_signals(base: Path, observed: datetime, signals: list[SetupSignal]) -> Path:
        daily_dir = dated_output_dir(base, observed)
        path = daily_dir / "setup_signals_20261014_all.csv"
        pd.DataFrame(
            [signal.as_dict() for signal in signals],
            columns=SETUP_SIGNAL_CSV_COLUMNS,
        ).to_csv(path, index=False)
        return path

    @staticmethod
    def _bars(rows):
        return pd.DataFrame(
            [
                {
                    "date": pd.Timestamp(f"2026-10-14 {clock}", tz=EASTERN),
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": 1000.0,
                }
                for clock, open_price, high, low, close in rows
            ]
        )


if __name__ == "__main__":
    unittest.main()
