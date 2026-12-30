"""Focused regression tests for frozen-strategy data and risk controls."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig
from futures_orb_detector import FUTURES_ORB_SIGNAL_CSV_COLUMNS
from futures_orb_monitor import FuturesORBMonitor
from paper_trade_planner import AccountSizeResult, PaperTradePlanner
from scanner import MomentumScanner
from setup_detector import SetupSignal


EASTERN = ZoneInfo("America/New_York")


class _AccountDataManager:
    """Minimal account-summary stand-in; no IBKR connection is required."""

    def __init__(self, config: ScannerConfig) -> None:
        self.scanner_config = config

    async def get_account_summary_value(self, tag: str) -> float | None:
        if tag == "BuyingPower":
            return 50_000.0
        if tag == "NetLiquidation":
            return 10_600.0
        return None


class ScannerFreshnessTests(unittest.TestCase):
    def setUp(self) -> None:
        config = ScannerConfig()
        self.scanner = MomentumScanner(object(), config)

    def test_previous_day_current_price_is_rejected(self) -> None:
        reason = self.scanner._price_timestamp_rejection_reason(
            pd.Timestamp("2026-09-24 15:55", tz=EASTERN),
            pd.Timestamp("2026-09-23 15:55", tz=EASTERN),
            expected_trading_date=date(2026, 9, 25),
        )
        self.assertIn("STALE_CURRENT_PRICE", reason)

    def test_weekend_previous_close_is_accepted(self) -> None:
        reason = self.scanner._price_timestamp_rejection_reason(
            pd.Timestamp("2026-09-28 08:25", tz=EASTERN),
            pd.Timestamp("2026-09-25 15:55", tz=EASTERN),
            expected_trading_date=date(2026, 9, 28),
        )
        self.assertEqual(reason, "")


class StockPaperRiskControlTests(unittest.IsolatedAsyncioTestCase):
    def test_net_liquidation_caps_stock_notional(self) -> None:
        config = replace(
            ScannerConfig(),
            use_max_share_size_cap=True,
            max_equity_shares_per_trade=5_000,
            enable_stock_notional_cap=True,
            stock_max_notional_multiple_of_net_liq=1.0,
        )
        planner = PaperTradePlanner(config)
        plan = planner._build_trade_plan(
            self._signal("ALB", "sig-notional", 100.0, 99.90, 9, 45),
            account_size_result=AccountSizeResult(10_600.0, "TEST", None),
            created_at=datetime(2026, 9, 28, 10, 0, tzinfo=EASTERN),
        )

        self.assertEqual(plan.risk_based_quantity, 1_060)
        self.assertEqual(plan.net_liq_quantity, 106)
        self.assertEqual(plan.final_quantity, 106)
        self.assertLessEqual(plan.planned_notional, 10_600.0)
        self.assertIn("NET_LIQ_NOTIONAL_CAP", plan.quantity_cap_reason)

    def test_buying_power_below_one_share_rejects_plan(self) -> None:
        config = replace(
            ScannerConfig(),
            enable_stock_notional_cap=False,
            use_max_share_size_cap=False,
            stock_buying_power_utilization=0.90,
        )
        plan = PaperTradePlanner(config)._build_trade_plan(
            self._signal("ALB", "sig-buying-power", 100.0, 99.0, 9, 45),
            account_size_result=AccountSizeResult(10_600.0, "TEST", 50.0),
            created_at=datetime(2026, 9, 28, 10, 0, tzinfo=EASTERN),
        )

        self.assertEqual(plan.final_quantity, 0)
        self.assertEqual(plan.status, "REJECTED")
        self.assertEqual(
            plan.skip_reason,
            "INSUFFICIENT_BUYING_POWER_OR_NOTIONAL_CAP",
        )

    async def test_second_same_symbol_signal_is_not_allocated_while_active(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = replace(
                ScannerConfig(),
                output_dir=Path(tmp),
                use_ibkr_account_size=True,
            )
            planner = PaperTradePlanner(config)
            signals = [
                self._signal("ALB", "alb-3", 100.0, 99.0, 9, 45, "3_BAR"),
                self._signal("ALB", "alb-4", 100.0, 99.0, 9, 50, "4_BAR"),
            ]
            result = await planner.create_and_save_trade_plans(
                signals=signals,
                data_manager=_AccountDataManager(config),
                detection_time=datetime(2026, 9, 28, 10, 0, tzinfo=EASTERN),
                output_dir=Path(tmp),
            )
            plans = pd.read_csv(result.daily_path)

        first = plans[plans["signal_id"] == "alb-3"].iloc[0]
        second = plans[plans["signal_id"] == "alb-4"].iloc[0]
        self.assertEqual(first["status"], "PLANNED")
        self.assertEqual(second["status"], "REJECTED")
        self.assertEqual(second["skip_reason"], "ACTIVE_POSITION_SAME_SYMBOL")
        self.assertFalse(bool(second["trade_allowed"]))

    async def test_second_same_symbol_signal_is_allowed_after_known_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            config = replace(ScannerConfig(), output_dir=output_root)
            daily_dir = output_root / "data_20260928"
            daily_dir.mkdir(parents=True)
            pd.DataFrame(
                [
                    {
                        "signal_id": "alb-3-closed",
                        "outcome": "STOP_HIT",
                        "outcome_timestamp": "2026-09-28T09:47:00-04:00",
                    }
                ]
            ).to_csv(
                daily_dir / "setup_outcomes_20260928_all.csv",
                index=False,
            )
            planner = PaperTradePlanner(config)
            result = await planner.create_and_save_trade_plans(
                signals=[
                    self._signal(
                        "ALB", "alb-3-closed", 100.0, 99.0, 9, 45, "3_BAR"
                    ),
                    self._signal(
                        "ALB", "alb-4-later", 100.0, 99.0, 9, 50, "4_BAR"
                    ),
                ],
                data_manager=_AccountDataManager(config),
                detection_time=datetime(2026, 9, 28, 10, 0, tzinfo=EASTERN),
                output_dir=output_root,
            )
            plans = pd.read_csv(result.daily_path)

        self.assertEqual(set(plans["status"]), {"PLANNED"})

    @staticmethod
    def _signal(
        ticker: str,
        signal_id: str,
        entry: float,
        stop: float,
        hour: int,
        minute: int,
        setup_type: str = "3_BAR",
    ) -> SetupSignal:
        trigger = datetime(2026, 9, 28, hour, minute, tzinfo=EASTERN)
        return SetupSignal(
            ticker=ticker,
            signal_id=signal_id,
            direction="LONG",
            setup_type=setup_type,
            bar1_timestamp=trigger,
            trigger_timestamp=trigger,
            bar1_open=99.0,
            bar1_high=100.0,
            bar1_low=98.5,
            bar1_close=99.9,
            bar1_volume=100_000,
            entry_trigger=entry,
            stop_price=stop,
            risk_per_share=entry - stop,
            target_price=entry + 2 * (entry - stop),
            detection_time=trigger,
            status="DETECTED",
        )


class FuturesSignalDedupeTests(unittest.TestCase):
    def test_only_first_signal_per_contract_window_is_saved(self) -> None:
        monitor = FuturesORBMonitor(ScannerConfig())
        first = {column: None for column in FUTURES_ORB_SIGNAL_CSV_COLUMNS}
        first.update(
            {
                "date": "2026-09-28",
                "symbol": "M2K",
                "local_symbol": "M2KZ6",
                "contract_month": "202612",
                "orb_window_minutes": 15,
                "breakout_candle_time": "2026-09-28T09:46:00-04:00",
                "signal_id": "m2k-first",
            }
        )
        duplicate = dict(first)
        duplicate["breakout_candle_time"] = "2026-09-28T09:52:00-04:00"
        duplicate["signal_id"] = "m2k-later"

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "signals.csv"
            saved, duplicates = monitor._append_unique_signal_rows(
                csv_path=path,
                rows=[first, duplicate],
                columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS,
            )
            dataframe = pd.read_csv(path)

        self.assertEqual(saved, 1)
        self.assertEqual(duplicates, 1)
        self.assertEqual(dataframe.iloc[0]["signal_id"], "m2k-first")


if __name__ == "__main__":
    unittest.main()
