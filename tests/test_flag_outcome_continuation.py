"""Regression tests for post-cutoff flag outcome accounting."""

import asyncio
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

from config import IBKRConfig, ScannerConfig, _build_stock_outcome_tracking_jobs, dated_output_dir
from flag_setup_monitor import FlagSetupMonitor
from scheduler import ScannerScheduler

ET = ZoneInfo("America/New_York")


def clock(hour, minute):
    return datetime(2026, 10, 14, hour, minute, tzinfo=ET)


def bars(*rows):
    return pd.DataFrame(dict(date=clock(h, m), high=high, low=low, close=(high+low)/2)
                        for h, m, high, low in rows)


class NoDiscovery:
    def detect(self, *args, **kwargs):
        raise AssertionError("Discovery is closed")


class FlagContinuationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.config = replace(ScannerConfig(), output_dir=self.base, enable_flag_monitoring=True)
        folder = dated_output_dir(self.base, clock(12, 16))
        self.signal_path = folder / "flag_setup_signals_20261014_all.csv"
        self.signal = dict(
            flag_setup_id="sample", date="20261014", symbol="MU", direction="LONG", setup_type="BULL_FLAG",
            breakout_time=clock(12, 5).isoformat(), entry_price=100, stop_a=99, stop_b=98,
            target_1_5R_stop_a=101.5, target_2R_stop_a=102,
            target_1_5R_stop_b=103, target_2R_stop_b=104, measured_move_target=107,
        )
        pd.DataFrame([self.signal]).to_csv(self.signal_path, index=False)
        self.monitor = FlagSetupMonitor(self.config, detector=NoDiscovery())

    def update(self, now, prices):
        result = self.monitor.update_existing_outcomes(self.base, now, {"MU": prices})
        return pd.read_csv(result.daily_path).iloc[0]

    def test_a_stops_first_and_b_reaches_target_after_cutoff(self):
        original = self.signal_path.read_bytes()
        first = self.update(clock(12, 21), bars((12, 10, 101, 98.5)))
        self.assertEqual((first.stop_a_result_2r, first.stop_b_result_2r), ("STOP_HIT", "UNRESOLVED"))
        self.assertEqual(self.monitor.unresolved_outcome_tickers(self.base, clock(12, 26)), ["MU"])
        final = self.update(clock(12, 31), bars((12, 10, 101, 98.5), (12, 20, 104.1, 100)))
        self.assertEqual((final.stop_a_result_2r, final.stop_b_result_2r), ("STOP_HIT", "TARGET_HIT"))
        self.assertEqual((final.stop_a_bars_checked, final.stop_b_bars_checked), (1, 2))
        self.assertEqual(self.monitor.unresolved_outcome_tickers(self.base, clock(12, 36)), [])
        self.assertEqual(self.signal_path.read_bytes(), original)

    def test_remaining_a_is_tracked_after_tighter_b_stop_and_ambiguity_is_preserved(self):
        pd.DataFrame([dict(self.signal, stop_a=98, stop_b=99,
                           target_1_5R_stop_a=103, target_2R_stop_a=104,
                           target_1_5R_stop_b=101.5, target_2R_stop_b=102)]).to_csv(self.signal_path, index=False)
        first = self.update(clock(12, 21), bars((12, 10, 100.5, 98.5)))
        self.assertEqual((first.stop_a_result_2r, first.stop_b_result_2r), ("UNRESOLVED", "STOP_HIT"))
        final = self.update(clock(12, 31), bars((12, 10, 100.5, 98.5), (12, 20, 104, 97)))
        self.assertEqual((final.stop_a_result_2r, final.stop_b_result_2r), ("AMBIGUOUS", "STOP_HIT"))

    def test_eod_with_or_without_final_completed_bar(self):
        first = self.update(clock(12, 21), bars((12, 10, 101, 99.5)))
        self.assertEqual(first.stop_a_data_status, "OBSERVED")
        final = self.update(clock(16, 16), bars((12, 10, 101, 99.5), (15, 55, 101, 99.5)))
        self.assertEqual(final.stop_a_data_status, "SESSION_ENDED_UNRESOLVED")
        self.assertEqual(self.monitor.unresolved_outcome_tickers(self.base, clock(16, 21)), [])
        pd.DataFrame([dict(self.signal, flag_setup_id="missing")]).to_csv(self.signal_path, index=False)
        result = self.monitor.update_existing_outcomes(self.base, clock(16, 16), {})
        absent = pd.read_csv(result.daily_path).set_index("flag_setup_id").loc["missing"]
        self.assertEqual(absent.stop_b_data_status, "DATA_UNAVAILABLE")

    def test_scheduler_shares_one_request_and_runs_no_discovery(self):
        scheduler = ScannerScheduler(IBKRConfig(), self.config)
        scheduler.flag_setup_monitor = self.monitor
        manager = SimpleNamespace(disconnect=lambda: None)
        observed = clock(12, 31)
        job = _build_stock_outcome_tracking_jobs(True)[0]
        batch = bars((12, 10, 104, 100))
        scheduler.setup_monitor.detector = NoDiscovery()
        with patch("scheduler.IBDataManager", return_value=manager), \
                patch("scheduler.datetime", wraps=datetime) as wall, \
                patch.object(scheduler, "_connect_with_retry", new=AsyncMock(return_value=True)), \
                patch.object(scheduler.setup_monitor, "unresolved_outcome_tickers", return_value=(["MU"], None)), \
                patch.object(scheduler.setup_monitor, "fetch_outcome_bars", new=AsyncMock(return_value=batch)) as fetch, \
                patch.object(scheduler.setup_monitor, "monitor_existing_outcomes", new=AsyncMock(
                    return_value=SimpleNamespace(outcomes_checked=1, resolved_signal_ids=[]),
                )) as stock:
            wall.now.return_value = observed
            asyncio.run(scheduler.run_job(job, observed))
        fetch.assert_awaited_once_with("MU", manager, observed)
        self.assertIs(stock.await_args.kwargs["session_bars"]["MU"], batch)
        self.assertEqual(self.monitor.unresolved_outcome_tickers(self.base, observed), [])


if __name__ == "__main__":
    unittest.main()
