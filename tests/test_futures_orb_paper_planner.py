"""Tests for Futures ORB paper trade planning.

The planner reads already-detected ORB signals. These tests intentionally avoid
the ORB detector and IBKR so strategy rules and data access stay untouched.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import ScannerConfig
from futures_orb_detector import FUTURES_ORB_SIGNAL_CSV_COLUMNS
from futures_indicators import ratchet_atr_trailing_stop
from futures_orb_monitor import FuturesORBMonitor
from futures_orb_execution import (
    calculate_dynamic_futures_risk,
    calculate_official_futures_orb_size,
)
from futures_orb_execution_candidate import build_official_orb_execution_candidate
from futures_orb_paper_planner import (
    FUTURES_ORB_PAPER_MANAGEMENT_COLUMNS,
    FUTURES_ORB_PAPER_PLAN_COLUMNS,
    FuturesORBPaperTradePlanner,
)
from futures_orb_research import (
    SYMBOL_PERFORMANCE_COLUMNS,
    FuturesORBResearchReporter,
)


class FuturesORBPaperPlannerTests(unittest.TestCase):
    """Validate ORB paper-plan selection, sizing, risk limits, and legs."""

    def setUp(self) -> None:
        # Most legacy tests exercise sizing/management for all four symbols.
        # The dedicated eligibility test below covers the new production
        # MES/M2K-only paper setting.
        self.config = replace(
            ScannerConfig(),
            futures_orb_paper_active_symbols=("MES", "MNQ", "M2K", "MYM"),
            futures_orb_paper_allowed_symbols=("MES", "MNQ", "M2K", "MYM"),
        )
        self.detection_time = datetime(2026, 7, 31, 10, 0)

    def test_mnq_is_research_only_under_production_eligibility(self) -> None:
        plans, management, result = self._run(
            [self._signal("MNQ", 15, risk_points=10.0)],
            config=ScannerConfig(),
        )

        row = plans.iloc[0]
        self.assertEqual(row["paper_order_status"], "SKIPPED_RESEARCH_ONLY_SYMBOL")
        self.assertEqual(row["skip_reason"], "RESEARCH_ONLY_SYMBOL")
        self.assertEqual(row["loss_classification"], "SKIPPED_NOT_TRADED")
        self.assertFalse(bool(row["trade_allowed"]))
        self.assertEqual(result.plan_count, 0)
        self.assertEqual(result.total_planned_risk, 0.0)
        self.assertTrue(management.empty)

    def test_official_simulation_and_execution_share_dynamic_two_percent_sizing(self) -> None:
        net_liquidation = 10608.70
        plans, _management, _result = self._run(
            [self._signal("MES", 15, risk_points=7.0)],
            config=ScannerConfig(),
            official_net_liquidation=net_liquidation,
        )
        execution = calculate_dynamic_futures_risk(
            net_liquidation=net_liquidation,
            risk_percent_per_trade=0.02,
            max_open_risk_percent=0.04,
            risk_dollars_per_contract=35.0,
            active_open_risk=0.0,
        )
        self.assertEqual(int(plans.iloc[0]["contracts"]), execution.contracts)
        self.assertAlmostEqual(
            float(plans.iloc[0]["configured_risk_dollars_per_trade"]),
            212.174,
        )
        self.assertEqual(
            plans.iloc[0]["official_sizing_source"],
            "IBKR_NETLIQ",
        )

    def test_real_netliq_changes_quantity_and_matches_canonical_sizing(self) -> None:
        net_liquidation = 12600.0
        plans, _management, _result = self._run(
            [self._signal("MES", 15, risk_points=10.0)],
            config=ScannerConfig(),
            official_net_liquidation=net_liquidation,
        )
        execution = calculate_official_futures_orb_size(
            net_liquidation=net_liquidation,
            entry_price=1000.0,
            stop_price=1010.0,
            point_value=5.0,
            risk_percent_per_trade=0.02,
            max_open_risk_percent=0.04,
            active_open_risk=0.0,
        )

        self.assertEqual(execution.contracts, 5)
        self.assertEqual(int(plans.iloc[0]["contracts"]), 5)
        self.assertEqual(int(plans.iloc[0]["planned_contracts"]), 5)
        self.assertAlmostEqual(float(plans.iloc[0]["risk_budget"]), 252.0)
        self.assertEqual(plans.iloc[0]["sizing_source"], "IBKR_NETLIQ")

    def test_persisted_execution_snapshot_is_reused_by_exact_trade_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            signal = self._signal("M2K", 15, risk_points=10.0)
            signal_path = base / "futures_orb_signals_20260731_all.csv"
            pd.DataFrame(
                [signal], columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS
            ).to_csv(signal_path, index=False)
            candidate = build_official_orb_execution_candidate(
                signal,
                point_values=ScannerConfig().futures_point_values,
                candidate_source="TEST_PERSISTED_EXECUTION_SNAPSHOT",
                detected_at=self.detection_time,
            )
            state = {
                "date": "2026-07-31",
                "trades": {
                    candidate.trade_id: {
                        "trade_id": candidate.trade_id,
                        "signal_id": signal["signal_id"],
                        "entry_submitted": False,
                        "account_net_liquidation_at_sizing": 12600.0,
                        "account_value_timestamp": (
                            "2026-07-31T09:47:05-04:00"
                        ),
                        "risk_percent_per_trade": 0.02,
                        "calculated_trade_risk_budget": 252.0,
                        "max_open_risk_percent": 0.04,
                        "calculated_max_open_risk_budget": 504.0,
                        "risk_dollars_per_contract": 50.0,
                        "contracts_requested": 5,
                        "planned_initial_risk": 250.0,
                        "actual_initial_risk": 300.0,
                        "execution_status": "SKIPPED_MARGIN_CHECK",
                    }
                },
            }
            (base / "futures_orb_execution_state_20260731.json").write_text(
                json.dumps(state), encoding="utf-8"
            )
            with redirect_stdout(io.StringIO()):
                result = FuturesORBPaperTradePlanner(
                    ScannerConfig()
                ).create_daily_plan_files(
                    signal_path=signal_path,
                    output_dir=base,
                    detection_time=self.detection_time,
                    official_net_liquidation=None,
                    official_account_value_timestamp=None,
                )
            plans = pd.read_csv(result.plan_path)

        row = plans.iloc[0]
        self.assertEqual(float(row["account_net_liquidation_for_sizing"]), 12600.0)
        self.assertEqual(float(row["risk_budget"]), 252.0)
        self.assertEqual(float(row["risk_dollars_per_contract"]), 50.0)
        self.assertEqual(int(row["contracts"]), 5)
        self.assertEqual(float(row["actual_risk_dollars"]), 250.0)
        self.assertEqual(float(row["simulation_initial_risk"]), 250.0)
        self.assertEqual(float(row["simulation_risk_per_contract"]), 50.0)
        self.assertEqual(row["sizing_source"], "IBKR_NETLIQ")
        self.assertEqual(row["paper_order_status"], "PLANNED_ONLY")

    def test_missing_netliq_is_explicit_research_fallback_not_official(self) -> None:
        plans, management, result = self._run(
            [self._signal("MES", 15, risk_points=10.0)],
            config=ScannerConfig(),
            official_net_liquidation=None,
        )

        row = plans.iloc[0]
        self.assertEqual(row["sizing_source"], "RESEARCH_FALLBACK")
        self.assertEqual(row["paper_order_status"], "RESEARCH_FALLBACK_ONLY")
        self.assertFalse(bool(row["trade_allowed"]))
        self.assertFalse(bool(row["official_execution_comparable"]))
        self.assertEqual(result.plan_count, 0)
        self.assertTrue(management.empty)

    def test_research_only_symbol_is_excluded_from_official_daily_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            signal_path = base / "futures_orb_signals_20260731_all.csv"
            signals = [
                self._signal("MES", 15, risk_points=10.0, signal_id="mes-official"),
                self._signal("MNQ", 15, risk_points=10.0, signal_id="mnq-shadow"),
            ]
            pd.DataFrame(signals, columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS).to_csv(
                signal_path,
                index=False,
            )
            with redirect_stdout(io.StringIO()):
                FuturesORBPaperTradePlanner(ScannerConfig()).create_daily_plan_files(
                    signal_path=signal_path,
                    output_dir=base,
                    detection_time=self.detection_time,
                    official_net_liquidation=10000.0,
                    official_account_value_timestamp=self.detection_time,
                )
            summary = pd.read_csv(
                base / "futures_orb_paper_daily_summary_20260731.csv"
            )

        row = summary[summary["row_type"] == "SUMMARY"].iloc[0]
        self.assertEqual(int(row["selected_paper_trades"]), 1)
        self.assertEqual(int(row["allowed_trades"]), 1)
        self.assertEqual(int(row["skipped_trades"]), 0)

    def test_post_stop_bars_do_not_inflate_official_reached_r(self) -> None:
        signal = self._signal(
            "MES",
            15,
            risk_points=10.0,
            signal_id="mes-post-stop",
            direction="SHORT",
            signal_time="2026-07-31T09:47:00-04:00",
        )
        plans, _management, _result = self._run(
            [signal],
            bars_by_signal_id={
                signal["signal_id"]: self._bars(
                    ("2026-07-31T09:48:00-04:00", 1000.0, 1011.0, 999.0, 1010.0),
                    ("2026-07-31T12:00:00-04:00", 970.0, 972.0, 960.0, 965.0),
                )
            },
            detection_time=datetime(2026, 7, 31, 12, 16),
        )

        row = plans.iloc[0]
        self.assertEqual(row["trade_close_reason_simulated"], "CLOSED_STOP")
        self.assertFalse(bool(row["reached_1R"]))
        self.assertFalse(bool(row["reached_1_5R"]))
        self.assertFalse(bool(row["reached_2R"]))
        self.assertLess(float(row["max_favorable_R_before_loss"]), 1.0)

    def test_planner_restriction_is_classified_as_skipped_not_traded(self) -> None:
        config = replace(self.config, futures_orb_paper_max_trades_per_day=1)
        plans, _management, _result = self._run(
            [
                self._signal("MES", 15, risk_points=10.0, signal_id="mes-first"),
                self._signal(
                    "M2K",
                    15,
                    risk_points=10.0,
                    signal_id="m2k-second",
                    signal_time="2026-07-31T09:55:00-04:00",
                ),
            ],
            config=config,
        )

        skipped = plans[plans["symbol"] == "M2K"].iloc[0]
        self.assertEqual(skipped["paper_order_status"], "SKIPPED_MAX_DAILY_TRADES")
        self.assertEqual(skipped["loss_classification"], "SKIPPED_NOT_TRADED")
        self.assertTrue(pd.isna(skipped["trade_R"]))

    def test_mes_15_minute_signal_creates_1_5_atr_plan(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MES", 15, risk_points=10.0)]
        )

        row = plans.iloc[0]
        self.assertEqual(row["paper_order_status"], "PLANNED_ONLY")
        self.assertEqual(row["orb_window_minutes"], 15)
        self.assertEqual(row["selected_stop_model"], "1.5_ATR")

    def test_15_minute_signal_wins_over_20_minute_signal(self) -> None:
        plans, _management, _result = self._run(
            [
                self._signal("MES", 20, risk_points=10.0, signal_id="mes-20"),
                self._signal("MES", 15, risk_points=10.0, signal_id="mes-15"),
            ]
        )

        self.assertEqual(len(plans), 1)
        self.assertEqual(plans.iloc[0]["signal_id"], "mes-15")
        self.assertEqual(plans.iloc[0]["orb_window_minutes"], 15)

    def test_20_minute_signal_used_when_no_15_minute_signal_exists(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MES", 20, risk_points=10.0)]
        )

        row = plans.iloc[0]
        self.assertEqual(row["orb_window_minutes"], 20)
        self.assertEqual(row["selected_stop_model"], "2.0_ATR")

    def test_25_minute_signal_used_when_no_15_or_20_minute_signal_exists(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MES", 25, risk_points=10.0)]
        )

        row = plans.iloc[0]
        self.assertEqual(row["orb_window_minutes"], 25)
        self.assertEqual(row["selected_stop_model"], "2.0_ATR")

    def test_skipped_15_minute_signal_does_not_fall_through_to_20(self) -> None:
        plans, _management, _result = self._run(
            [
                self._signal("MES", 15, risk_points=100.0, signal_id="mes-15-big"),
                self._signal("MES", 20, risk_points=10.0, signal_id="mes-20-good"),
            ]
        )

        row = plans.iloc[0]
        self.assertEqual(len(plans), 1)
        self.assertEqual(row["signal_id"], "mes-15-big")
        self.assertEqual(row["paper_order_status"], "SKIPPED_CONTRACTS_LESS_THAN_ONE")

    def test_mnq_skips_when_one_contract_exceeds_risk_cap(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MNQ", 15, risk_points=101.0)]
        )

        row = plans.iloc[0]
        self.assertEqual(row["contracts"], 0)
        self.assertFalse(bool(row["trade_allowed"]))
        self.assertEqual(row["paper_order_status"], "SKIPPED_CONTRACTS_LESS_THAN_ONE")

    def test_contracts_are_floored_not_rounded_up(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MES", 15, risk_points=30.0)]
        )

        self.assertEqual(plans.iloc[0]["contracts"], 1)

    def test_contracts_zero_skips_trade(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MES", 15, risk_points=50.0)]
        )

        self.assertEqual(plans.iloc[0]["contracts"], 0)
        self.assertEqual(plans.iloc[0]["paper_order_status"], "SKIPPED_CONTRACTS_LESS_THAN_ONE")

    def test_max_total_open_risk_prevents_excess_plan(self) -> None:
        config = replace(self.config, futures_orb_max_open_risk_percent=0.025)
        plans, _management, _result = self._run(
            [
                self._signal("MES", 15, risk_points=10.0, signal_id="mes"),
                self._signal("MYM", 15, risk_points=100.0, signal_id="mym"),
            ],
            config=config,
        )

        self.assertEqual(plans.iloc[0]["paper_order_status"], "PLANNED_ONLY")
        self.assertEqual(plans.iloc[1]["paper_order_status"], "SKIPPED_MAX_TOTAL_OPEN_RISK")

    def test_max_daily_trades_prevents_excess_plan(self) -> None:
        config = replace(self.config, futures_orb_paper_max_trades_per_day=1)
        plans, _management, _result = self._run(
            [
                self._signal("MES", 15, risk_points=10.0, signal_id="mes"),
                self._signal("MYM", 15, risk_points=100.0, signal_id="mym"),
            ],
            config=config,
        )

        self.assertEqual(plans.iloc[0]["paper_order_status"], "PLANNED_ONLY")
        self.assertEqual(plans.iloc[1]["paper_order_status"], "SKIPPED_MAX_DAILY_TRADES")

    def test_one_or_two_contracts_use_full_exit_management(self) -> None:
        plans, management, _result = self._run(
            [self._signal("MES", 15, risk_points=20.0)]
        )

        row = plans.iloc[0]
        self.assertEqual(row["contracts"], 2)
        self.assertEqual(row["management_style"], "FULL_EXIT_1_5R_SMALL_SIZE")
        self.assertEqual(len(management), 1)
        self.assertEqual(management.iloc[0]["leg_type"], "FULL_EXIT_1_5R")

    def test_three_or_more_contracts_use_scale_out_management(self) -> None:
        plans, management, _result = self._run(
            [self._signal("MES", 15, risk_points=10.0)]
        )

        row = plans.iloc[0]
        self.assertEqual(row["contracts"], 4)
        self.assertEqual(row["management_style"], "SCALE_OUT_1_5R_2R_TRAIL")
        self.assertEqual(len(management), 3)

    def test_three_contract_allocation_is_1_1_1(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MES", 15, risk_points=12.5)]
        )
        self._assert_allocation(plans.iloc[0], 1, 1, 1)

    def test_four_contract_allocation_is_2_1_1(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MES", 15, risk_points=10.0)]
        )
        self._assert_allocation(plans.iloc[0], 2, 1, 1)

    def test_five_contract_allocation_is_3_1_1(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MES", 15, risk_points=8.0)]
        )
        self._assert_allocation(plans.iloc[0], 3, 1, 1)

    def test_six_contract_allocation_is_2_2_2(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MES", 15, risk_points=6.25)]
        )
        self._assert_allocation(plans.iloc[0], 2, 2, 2)

    def test_empty_signal_file_creates_empty_outputs_with_headers(self) -> None:
        plans, management, result = self._run([])

        self.assertEqual(len(plans), 0)
        self.assertEqual(len(management), 0)
        self.assertEqual(list(plans.columns), FUTURES_ORB_PAPER_PLAN_COLUMNS)
        self.assertEqual(list(management.columns), FUTURES_ORB_PAPER_MANAGEMENT_COLUMNS)
        self.assertEqual(result.plan_count, 0)

    def test_no_order_placement_is_enabled(self) -> None:
        plans, _management, result = self._run(
            [self._signal("MES", 15, risk_points=10.0)]
        )

        self.assertFalse(bool(plans.iloc[0]["order_placement_enabled"]))
        self.assertFalse(result.order_placement_enabled)

    def test_chronological_sorting_uses_signal_time(self) -> None:
        config = replace(self.config, futures_orb_max_open_risk_percent=0.10)
        plans, _management, _result = self._run(
            [
                self._signal("MES", 25, risk_points=20.0, signal_time="2026-08-05T10:30:00-04:00"),
                self._signal("M2K", 15, risk_points=20.0, signal_time="2026-08-05T09:56:00-04:00"),
                self._signal("MYM", 15, risk_points=100.0, signal_time="2026-08-05T09:54:00-04:00"),
            ],
            config=config,
        )

        self.assertEqual(list(plans["symbol"]), ["MYM", "M2K", "MES"])
        self.assertEqual(list(plans["chronological_rank"]), [1, 2, 3])

    def test_released_m2k_risk_allows_later_mes_trade(self) -> None:
        plans, _management, _result = self._run(
            [
                self._signal("MYM", 15, risk_points=100.0, signal_time="2026-08-05T09:54:00-04:00"),
                self._signal("M2K", 15, risk_points=20.0, signal_time="2026-08-05T09:56:00-04:00"),
                self._signal("MES", 25, risk_points=20.0, signal_time="2026-08-05T10:30:00-04:00"),
            ],
            outcomes=[
                self._outcome_row("M2K-15-20.0", "1_5_atr", first_outcome="STOP_HIT", first_time="2026-08-05T10:00:00-04:00"),
                self._outcome_row("MES-25-20.0", "2_0_atr", first_outcome="TARGET_1_5R_HIT", first_time="2026-08-05T10:45:00-04:00"),
            ],
        )

        m2k = plans[plans["symbol"] == "M2K"].iloc[0]
        mes = plans[plans["symbol"] == "MES"].iloc[0]
        self.assertEqual(m2k["active_risk_release_reason"], "STOP_HIT")
        self.assertEqual(float(mes["active_open_risk_before_trade"]), 200.0)
        self.assertEqual(mes["paper_order_status"], "PLANNED_ONLY")

    def test_static_cumulative_risk_does_not_skip_after_release(self) -> None:
        plans, _management, _result = self._run(
            [
                self._signal("MYM", 15, risk_points=100.0, signal_time="2026-08-05T09:54:00-04:00"),
                self._signal("M2K", 15, risk_points=20.0, signal_time="2026-08-05T09:56:00-04:00"),
                self._signal("MES", 25, risk_points=20.0, signal_time="2026-08-05T10:30:00-04:00"),
            ],
            outcomes=[
                self._outcome_row("M2K-15-20.0", "1_5_atr", first_outcome="STOP_HIT", first_time="2026-08-05T10:00:00-04:00"),
            ],
        )

        mes = plans[plans["symbol"] == "MES"].iloc[0]
        self.assertEqual(float(mes["cumulative_planned_risk_dollars"]), 600.0)
        self.assertEqual(float(mes["active_open_risk_before_trade"]), 200.0)
        self.assertEqual(mes["paper_order_status"], "PLANNED_ONLY")

    def test_unresolved_prior_trade_keeps_risk_allocated(self) -> None:
        config = replace(self.config, futures_orb_max_open_risk_percent=0.035)
        plans, _management, _result = self._run(
            [
                self._signal("MYM", 15, risk_points=100.0, signal_time="2026-08-05T09:54:00-04:00"),
                self._signal("MES", 25, risk_points=20.0, signal_time="2026-08-05T10:30:00-04:00"),
            ],
            config=config,
        )

        mes = plans[plans["symbol"] == "MES"].iloc[0]
        self.assertEqual(float(mes["active_open_risk_before_trade"]), 200.0)
        self.assertEqual(mes["paper_order_status"], "SKIPPED_MAX_TOTAL_OPEN_RISK")

    def test_scaled_trade_reaching_1_5r_releases_active_risk(self) -> None:
        config = replace(self.config, futures_orb_max_open_risk_percent=0.025)
        plans, _management, _result = self._run(
            [
                self._signal("MES", 15, risk_points=10.0, signal_time="2026-08-05T09:54:00-04:00"),
                self._signal("MYM", 15, risk_points=100.0, signal_time="2026-08-05T10:30:00-04:00"),
            ],
            outcomes=[
                self._outcome_row("MES-15-10.0", "1_5_atr", first_outcome="TARGET_1_5R_HIT", first_time="2026-08-05T10:00:00-04:00"),
            ],
            config=config,
        )

        mes = plans[plans["symbol"] == "MES"].iloc[0]
        mym = plans[plans["symbol"] == "MYM"].iloc[0]
        self.assertEqual(mes["active_risk_release_reason"], "CLOSED_BREAKEVEN_AFTER_1_5R")
        self.assertEqual(float(mes["active_risk_after_release"]), 0.0)
        self.assertEqual(float(mym["active_open_risk_before_trade"]), 0.0)
        self.assertEqual(mym["paper_order_status"], "PLANNED_ONLY")

    def test_missing_event_timestamp_does_not_release_risk_early(self) -> None:
        config = replace(self.config, futures_orb_max_open_risk_percent=0.025)
        plans, _management, _result = self._run(
            [
                self._signal("MES", 15, risk_points=10.0, signal_time="2026-08-05T09:54:00-04:00"),
                self._signal("MYM", 15, risk_points=100.0, signal_time="2026-08-05T10:30:00-04:00"),
            ],
            outcomes=[
                self._outcome_row(
                    "MES-15-10.0",
                    "1_5_atr",
                    first_outcome="TARGET_1R_HIT",
                    first_time="2026-08-05T10:00:00-04:00",
                    target_1_5r_status="HIT",
                    final_time="2026-08-05T12:16:00-04:00",
                ),
            ],
            config=config,
        )

        mes = plans[plans["symbol"] == "MES"].iloc[0]
        mym = plans[plans["symbol"] == "MYM"].iloc[0]
        self.assertIn("INSUFFICIENT_EVENT_TIMESTAMPS_FOR_SIMULATION", mes["chronological_processing_notes"])
        self.assertEqual(float(mym["active_open_risk_before_trade"]), 200.0)
        self.assertEqual(mym["paper_order_status"], "SKIPPED_MAX_TOTAL_OPEN_RISK")

    def test_ambiguous_same_bar_sequence_assumes_stop_first(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MES", 15, risk_points=10.0)],
            outcomes=[
                self._outcome_row("MES-15-10.0", "1_5_atr", first_outcome="AMBIGUOUS", first_time="2026-08-05T10:00:00-04:00"),
            ],
        )

        row = plans.iloc[0]
        self.assertEqual(row["active_risk_release_reason"], "STOP_HIT")
        self.assertEqual(float(row["realized_pnl_simulated"]), -200.0)
        self.assertIn("AMBIGUOUS_SAME_BAR_SEQUENCE_ASSUMED_CONSERVATIVE", row["chronological_processing_notes"])

    def test_selected_1_5_atr_stop_maps_from_outcome_without_timestamp(self) -> None:
        plans, management, _result = self._run(
            [self._signal("MNQ", 15, risk_points=100.0)],
            outcomes=[
                self._outcome_row(
                    "MNQ-15-100.0",
                    "1_5_atr",
                    first_outcome="TARGET_1R_HIT",
                    first_time="2026-08-07T10:00:00-04:00",
                    stop_status="HIT",
                )
            ],
        )

        row = plans.iloc[0]
        self.assertEqual(row["selected_stop_model"], "1.5_ATR")
        self.assertEqual(row["contracts"], 1)
        self.assertEqual(row["management_style"], "FULL_EXIT_1_5R_SMALL_SIZE")
        self.assertTrue(bool(row["selected_stop_hit"]))
        self.assertFalse(bool(row["target_1_5R_hit"]))
        self.assertEqual(row["selected_stop_hit_time_et"], "UNKNOWN_STOP_TIME")
        self.assertEqual(row["trade_close_time_simulated_et"], "UNKNOWN_STOP_TIME")
        self.assertEqual(row["trade_close_reason_simulated"], "CLOSED_STOP_TIME_UNKNOWN")
        self.assertEqual(row["active_risk_release_reason"], "STOP_HIT")
        self.assertTrue(pd.isna(row["active_risk_released_time_et"]))
        self.assertAlmostEqual(float(row["realized_pnl_simulated_closed_legs_only"]), -200.0)
        self.assertIn("SELECTED_STOP_HIT_BUT_TIMESTAMP_MISSING", row["simulation_notes"])
        self.assertIn("RISK_RELEASE_TIME_UNKNOWN_NOT_USED_FOR_EARLY_RELEASE", row["simulation_notes"])
        self.assertIn("SMALL_SIZE_1R_IGNORED_FOR_EXIT", row["simulation_notes"])
        self.assertEqual(management.iloc[0]["simulated_leg_status"], "STOPPED")
        self.assertIn("exact stop timestamp was missing", management.iloc[0]["notes"])

    def test_selected_2_0_atr_stop_maps_from_outcome_without_timestamp(self) -> None:
        plans, _management, _result = self._run(
            [self._signal("MES", 20, risk_points=30.0)],
            outcomes=[
                self._outcome_row(
                    "MES-20-30.0",
                    "2_0_atr",
                    first_outcome="TARGET_1R_HIT",
                    first_time="2026-08-07T10:00:00-04:00",
                    stop_status="HIT",
                )
            ],
        )

        row = plans.iloc[0]
        self.assertEqual(row["selected_stop_model"], "2.0_ATR")
        self.assertTrue(bool(row["selected_stop_hit"]))
        self.assertEqual(row["selected_stop_hit_time_et"], "UNKNOWN_STOP_TIME")
        self.assertEqual(row["trade_close_reason_simulated"], "CLOSED_STOP_TIME_UNKNOWN")
        self.assertAlmostEqual(float(row["realized_pnl_simulated_closed_legs_only"]), -150.0)

    def test_unknown_stop_time_does_not_release_risk_before_later_signal(self) -> None:
        config = replace(self.config, futures_orb_max_open_risk_percent=0.025)
        plans, _management, _result = self._run(
            [
                self._signal(
                    "MES",
                    15,
                    risk_points=30.0,
                    signal_time="2026-08-07T09:50:00-04:00",
                ),
                self._signal(
                    "MYM",
                    15,
                    risk_points=100.0,
                    signal_time="2026-08-07T10:30:00-04:00",
                ),
            ],
            outcomes=[
                self._outcome_row(
                    "MES-15-30.0",
                    "1_5_atr",
                    first_outcome="TARGET_1R_HIT",
                    first_time="2026-08-07T10:00:00-04:00",
                    stop_status="HIT",
                )
            ],
            config=config,
        )

        mes = plans[plans["symbol"] == "MES"].iloc[0]
        mym = plans[plans["symbol"] == "MYM"].iloc[0]
        self.assertEqual(mes["trade_close_reason_simulated"], "CLOSED_STOP_TIME_UNKNOWN")
        self.assertEqual(float(mym["active_open_risk_before_trade"]), 150.0)
        self.assertEqual(mym["paper_order_status"], "SKIPPED_MAX_TOTAL_OPEN_RISK")

    def test_et_timestamp_formatting_is_timezone_aware(self) -> None:
        plans, _management, _result = self._run(
            [
                self._signal(
                    "MES",
                    15,
                    risk_points=10.0,
                    signal_time="2026-08-06T10:28:00",
                )
            ]
        )

        row = plans.iloc[0]
        self.assertEqual(row["selected_signal_time_et"], "2026-08-06T10:28:00-04:00")
        self.assertTrue(str(row["plan_created_time_et"]).endswith("-04:00"))

    def test_mes_like_stop_reports_et_time_and_negative_pnl(self) -> None:
        signal = self._signal(
            "MES",
            15,
            risk_points=13.208,
            direction="LONG",
            signal_time="2026-08-06T10:24:00-04:00",
        )
        plans, _management, _result = self._run(
            [signal],
            bars_by_signal_id={
                signal["signal_id"]: self._bars(
                    ("2026-08-06T10:26:00-04:00", 1000.0, 1005.0, 990.0, 995.0),
                    ("2026-08-06T10:28:00-04:00", 995.0, 996.0, 986.0, 988.0),
                )
            },
            detection_time=datetime(2026, 8, 6, 10, 31),
        )

        row = plans.iloc[0]
        self.assertEqual(row["selected_stop_hit_time_et"], "2026-08-06T10:28:00-04:00")
        self.assertEqual(row["trade_close_reason_simulated"], "CLOSED_STOP")
        self.assertAlmostEqual(float(row["realized_pnl_simulated"]), -198.12, places=2)

    def test_four_contract_mym_scale_out_counts_first_and_second_partials(self) -> None:
        signal = self._signal(
            "MYM",
            15,
            risk_points=100.0,
            direction="SHORT",
            signal_time="2026-08-06T09:50:00-04:00",
        )
        plans, management, _result = self._run(
            [signal],
            bars_by_signal_id={
                signal["signal_id"]: self._bars(
                    ("2026-08-06T10:00:00-04:00", 900.0, 870.0, 840.0, 845.0),
                    ("2026-08-06T10:06:00-04:00", 845.0, 810.0, 790.0, 805.0),
                    ("2026-08-06T10:08:00-04:00", 805.0, 790.0, 775.0, 780.0),
                )
            },
            detection_time=datetime(2026, 8, 6, 10, 10),
        )

        row = plans.iloc[0]
        self.assertEqual(row["contracts"], 4)
        self._assert_allocation(row, 2, 1, 1)
        self.assertTrue(bool(row["target_1_5R_hit"]))
        self.assertTrue(bool(row["target_2R_hit"]))
        self.assertAlmostEqual(float(row["first_partial_pnl"]), 150.0)
        self.assertAlmostEqual(float(row["second_partial_pnl"]), 100.0)
        self.assertAlmostEqual(float(row["realized_pnl_simulated_closed_legs_only"]), 250.0)
        self.assertAlmostEqual(float(row["runner_marked_pnl_at_final_check"]), 110.0)
        self.assertAlmostEqual(float(row["runner_locked_min_pnl"]), 75.0)
        self.assertAlmostEqual(float(row["total_pnl_with_runner_marked_final"]), 360.0)
        self.assertAlmostEqual(float(row["total_min_locked_pnl_with_runner_hard_stop"]), 325.0)
        self.assertEqual(row["runner_status"], "OPEN_ATR_TRAIL")
        self.assertEqual(row["runner_trail_method"], "ATR")
        self.assertEqual(float(row["runner_initial_protective_stop"]), 850.0)
        self.assertEqual(len(management), 3)
        self.assertEqual(float(management.iloc[1]["simulated_leg_pnl"]), 100.0)

    def test_ambiguous_same_bar_from_bars_uses_conservative_stop_first(self) -> None:
        signal = self._signal(
            "MES",
            15,
            risk_points=10.0,
            direction="LONG",
            signal_time="2026-08-06T09:50:00-04:00",
        )
        plans, _management, _result = self._run(
            [signal],
            bars_by_signal_id={
                signal["signal_id"]: self._bars(
                    ("2026-08-06T09:52:00-04:00", 1000.0, 1016.0, 989.0, 1005.0),
                )
            },
            detection_time=datetime(2026, 8, 6, 9, 55),
        )

        row = plans.iloc[0]
        self.assertEqual(row["trade_close_reason_simulated"], "CLOSED_STOP")
        self.assertIn("AMBIGUOUS_SAME_BAR_SEQUENCE_ASSUMED_CONSERVATIVE", row["simulation_notes"])

    def test_small_trade_force_closes_at_eod_when_no_target_or_stop_hits(self) -> None:
        signal = self._signal(
            "MES",
            15,
            risk_points=20.0,
            direction="LONG",
            signal_time="2026-08-07T09:50:00-04:00",
        )
        plans, management, _result = self._run(
            [signal],
            bars_by_signal_id={
                signal["signal_id"]: self._bars(
                    ("2026-08-07T10:00:00-04:00", 1000.0, 1008.0, 995.0, 1004.0),
                    ("2026-08-07T15:54:00-04:00", 1004.0, 1009.0, 1001.0, 1006.0),
                )
            },
            detection_time=datetime(2026, 8, 7, 16, 0),
        )

        row = plans.iloc[0]
        self.assertEqual(row["contracts"], 2)
        self.assertEqual(row["trade_close_reason_simulated"], "FORCED_EOD_EXIT")
        self.assertTrue(bool(row["forced_eod_exit"]))
        self.assertFalse(bool(row["is_open_at_final_check"]))
        self.assertFalse(bool(row["unresolved_after_eod"]))
        self.assertEqual(row["force_close_time_actual_et"], "2026-08-07T15:54:00-04:00")
        self.assertEqual(float(row["force_close_price"]), 1006.0)
        self.assertAlmostEqual(float(row["total_pnl_after_eod_force_close"]), 60.0)
        self.assertIn("EOD_EXIT_USED_LAST_AVAILABLE_BAR_BEFORE_CUTOFF", row["simulation_notes"])
        self.assertEqual(management.iloc[0]["leg_status"], "FORCED_EOD_EXIT")

    def test_before_eod_open_trade_is_marked_unresolved_before_eod_only(self) -> None:
        signal = self._signal(
            "MES",
            15,
            risk_points=20.0,
            direction="LONG",
            signal_time="2026-08-07T09:50:00-04:00",
        )
        plans, _management, _result = self._run(
            [signal],
            bars_by_signal_id={
                signal["signal_id"]: self._bars(
                    ("2026-08-07T10:00:00-04:00", 1000.0, 1008.0, 995.0, 1004.0),
                )
            },
            detection_time=datetime(2026, 8, 7, 10, 10),
        )

        row = plans.iloc[0]
        self.assertEqual(row["trade_close_reason_simulated"], "OPEN_UNRESOLVED_BEFORE_EOD")
        self.assertTrue(bool(row["unresolved_before_eod"]))
        self.assertFalse(bool(row["unresolved_after_eod"]))
        self.assertFalse(bool(row["forced_eod_exit"]))
        self.assertEqual(row["final_trade_status"], "OPEN_BEFORE_EOD")

    def test_scale_out_runner_force_closes_at_eod(self) -> None:
        signal = self._signal(
            "MYM",
            15,
            risk_points=100.0,
            direction="SHORT",
            signal_time="2026-08-07T09:50:00-04:00",
        )
        plans, management, _result = self._run(
            [signal],
            bars_by_signal_id={
                signal["signal_id"]: self._bars(
                    ("2026-08-07T10:00:00-04:00", 900.0, 870.0, 840.0, 845.0),
                    ("2026-08-07T10:06:00-04:00", 845.0, 810.0, 790.0, 805.0),
                    ("2026-08-07T15:54:00-04:00", 780.0, 790.0, 750.0, 760.0),
                )
            },
            detection_time=datetime(2026, 8, 7, 16, 0),
        )

        row = plans.iloc[0]
        self.assertTrue(bool(row["target_1_5R_hit"]))
        self.assertTrue(bool(row["target_2R_hit"]))
        self.assertTrue(bool(row["forced_eod_exit"]))
        self.assertEqual(row["runner_status"], "FORCED_EOD_EXIT")
        self.assertFalse(bool(row["is_open_after_eod"]))
        self.assertFalse(bool(row["unresolved_after_eod"]))
        self.assertAlmostEqual(float(row["first_partial_pnl"]), 150.0)
        self.assertAlmostEqual(float(row["second_partial_pnl"]), 100.0)
        self.assertAlmostEqual(float(row["runner_eod_exit_pnl"]), 120.0)
        self.assertAlmostEqual(float(row["total_pnl_after_eod_force_close"]), 370.0)
        runner = management[management["leg_type"] == "RUNNER_ATR_TRAIL"].iloc[0]
        self.assertEqual(runner["leg_status"], "FORCED_EOD_EXIT")
        self.assertAlmostEqual(float(runner["leg_pnl"]), 120.0)

    def test_long_official_atr_runner_ratchets_up_and_sets_official_pnl(self) -> None:
        signal = self._signal(
            "MES",
            15,
            risk_points=10.0,
            direction="LONG",
            signal_time="2026-08-06T09:50:00-04:00",
        )
        plans, management, _result = self._run(
            [signal],
            bars_by_signal_id={
                signal["signal_id"]: self._bars(
                    ("2026-08-06T09:52:00-04:00", 1001.0, 1016.0, 1001.0, 1015.0),
                    ("2026-08-06T09:54:00-04:00", 1016.0, 1021.0, 1016.0, 1020.0),
                    ("2026-08-06T09:56:00-04:00", 1020.0, 1032.0, 1022.0, 1030.0),
                    ("2026-08-06T09:58:00-04:00", 1029.0, 1030.0, 1018.0, 1020.0),
                )
            },
            detection_time=datetime(2026, 8, 6, 10, 1),
        )

        row = plans.iloc[0]
        self.assertTrue(bool(row["runner_trail_active"]))
        self.assertTrue(bool(row["runner_trailing_stop_hit"]))
        self.assertEqual(row["final_trade_status"], "CLOSED_RUNNER_ATR_TRAIL")
        self.assertEqual(float(row["runner_initial_protective_stop"]), 1015.0)
        self.assertEqual(float(row["runner_current_trailing_stop"]), 1019.0)
        self.assertGreaterEqual(
            float(row["runner_current_trailing_stop"]),
            float(row["runner_initial_protective_stop"]),
        )
        self.assertAlmostEqual(float(row["runner_realized_pnl"]), 95.0)
        self.assertAlmostEqual(float(row["final_total_pnl_simulated"]), 345.0)
        self.assertAlmostEqual(float(row["trade_R"]), 1.725)
        runner = management[management["leg_type"] == "RUNNER_ATR_TRAIL"].iloc[0]
        self.assertEqual(runner["leg_exit_reason"], "RUNNER_ATR_TRAIL")
        self.assertEqual(float(runner["leg_exit_price"]), 1019.0)

    def test_short_official_atr_runner_ratchets_down(self) -> None:
        signal = self._signal(
            "MES",
            15,
            risk_points=10.0,
            direction="SHORT",
            signal_time="2026-08-06T09:50:00-04:00",
        )
        plans, _management, _result = self._run(
            [signal],
            bars_by_signal_id={
                signal["signal_id"]: self._bars(
                    ("2026-08-06T09:52:00-04:00", 999.0, 999.0, 984.0, 985.0),
                    ("2026-08-06T09:54:00-04:00", 984.0, 984.0, 979.0, 980.0),
                    ("2026-08-06T09:56:00-04:00", 980.0, 978.0, 968.0, 970.0),
                    ("2026-08-06T09:58:00-04:00", 971.0, 982.0, 970.0, 980.0),
                )
            },
            detection_time=datetime(2026, 8, 6, 10, 1),
        )

        row = plans.iloc[0]
        self.assertEqual(row["final_trade_status"], "CLOSED_RUNNER_ATR_TRAIL")
        self.assertEqual(float(row["runner_initial_protective_stop"]), 985.0)
        self.assertEqual(float(row["runner_current_trailing_stop"]), 981.0)
        self.assertLessEqual(
            float(row["runner_current_trailing_stop"]),
            float(row["runner_initial_protective_stop"]),
        )
        self.assertAlmostEqual(float(row["final_total_pnl_simulated"]), 345.0)

    def test_runner_does_not_activate_when_breakeven_hits_before_2r(self) -> None:
        signal = self._signal(
            "MES",
            15,
            risk_points=10.0,
            direction="LONG",
            signal_time="2026-08-06T09:50:00-04:00",
        )
        plans, _management, _result = self._run(
            [signal],
            bars_by_signal_id={
                signal["signal_id"]: self._bars(
                    ("2026-08-06T09:52:00-04:00", 1001.0, 1016.0, 1001.0, 1015.0),
                    ("2026-08-06T09:54:00-04:00", 1014.0, 1014.0, 999.0, 1000.0),
                )
            },
            detection_time=datetime(2026, 8, 6, 9, 57),
        )

        row = plans.iloc[0]
        self.assertTrue(bool(row["target_1_5R_hit"]))
        self.assertFalse(bool(row["target_2R_hit"]))
        self.assertFalse(bool(row["runner_trail_active"]))
        self.assertEqual(row["final_trade_status"], "CLOSED_BREAKEVEN_AFTER_1_5R")

    def test_atr_trail_same_bar_sequence_is_recorded_as_conservative(self) -> None:
        signal = self._signal(
            "MES",
            15,
            risk_points=10.0,
            direction="LONG",
            signal_time="2026-08-06T09:50:00-04:00",
        )
        plans, _management, _result = self._run(
            [signal],
            bars_by_signal_id={
                signal["signal_id"]: self._bars(
                    ("2026-08-06T09:52:00-04:00", 1001.0, 1016.0, 1001.0, 1015.0),
                    ("2026-08-06T09:54:00-04:00", 1016.0, 1021.0, 1014.0, 1020.0),
                )
            },
            detection_time=datetime(2026, 8, 6, 9, 57),
        )

        row = plans.iloc[0]
        self.assertTrue(bool(row["runner_trailing_stop_hit"]))
        self.assertEqual(float(row["runner_trailing_stop_exit_price"]), 1015.0)
        self.assertIn(
            "ATR_TRAIL_UPDATED_THEN_STOP_TESTED_ON_SAME_COMPLETED_BAR_CONSERVATIVE",
            row["simulation_notes"],
        )

    def test_atr_ratchet_helper_never_loosens_long_or_short_stop(self) -> None:
        _candidate, long_stop = ratchet_atr_trailing_stop(
            direction="LONG",
            previous_stop=1015.0,
            minimum_protection_stop=1015.0,
            completed_bar_close=1030.0,
            atr=11.0,
            atr_multiplier=1.0,
        )
        _candidate, later_long_stop = ratchet_atr_trailing_stop(
            direction="LONG",
            previous_stop=long_stop,
            minimum_protection_stop=1015.0,
            completed_bar_close=1020.0,
            atr=12.0,
            atr_multiplier=1.0,
        )
        _candidate, short_stop = ratchet_atr_trailing_stop(
            direction="SHORT",
            previous_stop=985.0,
            minimum_protection_stop=985.0,
            completed_bar_close=970.0,
            atr=11.0,
            atr_multiplier=1.0,
        )
        _candidate, later_short_stop = ratchet_atr_trailing_stop(
            direction="SHORT",
            previous_stop=short_stop,
            minimum_protection_stop=985.0,
            completed_bar_close=980.0,
            atr=12.0,
            atr_multiplier=1.0,
        )

        self.assertEqual(long_stop, 1019.0)
        self.assertEqual(later_long_stop, 1019.0)
        self.assertEqual(short_stop, 981.0)
        self.assertEqual(later_short_stop, 981.0)

    def test_management_filter_excludes_unfinished_two_minute_bar(self) -> None:
        monitor = FuturesORBMonitor(self.config)
        bars = self._bars(
            ("2026-08-06T10:00:00-04:00", 1000.0, 1002.0, 999.0, 1001.0),
            ("2026-08-06T10:02:00-04:00", 1001.0, 1003.0, 1000.0, 1002.0),
        )

        completed = monitor._filter_completed_management_bars(
            bars,
            datetime(2026, 8, 6, 10, 3),
            timeframe_minutes=2,
        )

        self.assertEqual(len(completed), 1)
        self.assertEqual(
            completed.iloc[0]["date"].isoformat(),
            "2026-08-06T10:00:00-04:00",
        )

    def test_daily_summary_and_comparison_use_official_atr_runner_pnl(self) -> None:
        signal = self._signal(
            "MES",
            15,
            risk_points=10.0,
            direction="LONG",
            signal_time="2026-07-31T09:50:00-04:00",
        )
        bars = self._bars(
            ("2026-07-31T09:52:00-04:00", 1001.0, 1016.0, 1001.0, 1015.0),
            ("2026-07-31T09:54:00-04:00", 1016.0, 1021.0, 1016.0, 1020.0),
            ("2026-07-31T09:56:00-04:00", 1020.0, 1032.0, 1022.0, 1030.0),
            ("2026-07-31T09:58:00-04:00", 1029.0, 1030.0, 1018.0, 1020.0),
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            signal_path = base / "futures_orb_signals_20260731_all.csv"
            pd.DataFrame([signal], columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS).to_csv(
                signal_path,
                index=False,
            )
            with redirect_stdout(io.StringIO()):
                result = FuturesORBPaperTradePlanner(
                    self.config
                ).create_daily_plan_files(
                    signal_path=signal_path,
                    output_dir=base,
                    detection_time=datetime(2026, 7, 31, 10, 1),
                    bars_2min_by_signal_id={signal["signal_id"]: bars},
                    official_net_liquidation=10000.0,
                    official_account_value_timestamp=datetime(2026, 7, 31, 10, 1),
                )
            plan = pd.read_csv(result.plan_path).iloc[0]
            summary = pd.read_csv(
                base / "futures_orb_paper_daily_summary_20260731.csv"
            )
            summary_row = summary[summary["row_type"] == "SUMMARY"].iloc[0]
            comparison = pd.read_csv(
                base / "futures_orb_runner_comparison_20260731_all.csv"
            )
            official = comparison[
                comparison["method_name"] == "OFFICIAL_1_0_ATR_TRAIL"
            ].iloc[0]

        self.assertAlmostEqual(float(plan["final_total_pnl_simulated"]), 345.0)
        self.assertAlmostEqual(float(summary_row["total_realized_pnl"]), 345.0)
        self.assertEqual(int(summary_row["closed_runner_atr_trail_count"]), 1)
        self.assertAlmostEqual(float(official["total_trade_pnl_with_method"]), 345.0)

    def test_research_reports_and_quality_columns_are_written(self) -> None:
        signal = self._signal(
            "MES",
            15,
            risk_points=20.0,
            direction="LONG",
            signal_time="2026-07-31T09:50:00-04:00",
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            signal_path = base / "futures_orb_signals_20260731_all.csv"
            pd.DataFrame([signal], columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS).to_csv(
                signal_path,
                index=False,
            )
            planner = FuturesORBPaperTradePlanner(self.config)
            with redirect_stdout(io.StringIO()):
                result = planner.create_daily_plan_files(
                    signal_path=signal_path,
                    output_dir=base,
                    detection_time=datetime(2026, 7, 31, 16, 0),
                    bars_2min_by_signal_id={
                        signal["signal_id"]: self._bars(
                            ("2026-07-31T10:00:00-04:00", 1000.0, 1008.0, 995.0, 1004.0),
                            ("2026-07-31T15:54:00-04:00", 1004.0, 1009.0, 1001.0, 1006.0),
                        )
                    },
                    official_net_liquidation=10000.0,
                    official_account_value_timestamp=datetime(2026, 7, 31, 16, 0),
                )

            plans = pd.read_csv(result.plan_path)
            management = pd.read_csv(result.management_path)
            summary_path = base / "futures_orb_paper_daily_summary_20260731.csv"
            scenarios_path = base / "futures_orb_alternative_scenarios_20260731.csv"
            runner_path = base / "futures_orb_runner_comparison_20260731_all.csv"
            performance_path = base / "futures_orb_symbol_performance.csv"

            self.assertIn("orb_quality_score", plans.columns)
            self.assertIn("loss_classification", plans.columns)
            self.assertIn("eod_finalization_check_passed", plans.columns)
            self.assertIn("orb_quality_score", management.columns)
            self.assertTrue(summary_path.exists())
            self.assertTrue(scenarios_path.exists())
            self.assertTrue(runner_path.exists())
            self.assertTrue(performance_path.exists())
            runner_methods = set(pd.read_csv(runner_path)["method_name"])
            self.assertIn("OFFICIAL_1_0_ATR_TRAIL", runner_methods)
            self.assertIn("FIXED_1_5R_HARD_STOP", runner_methods)
            self.assertIn("ONE_POINT_FIVE_ATR_TRAIL", runner_methods)
            self.assertIn(
                "CURRENT_MODEL",
                set(pd.read_csv(scenarios_path)["scenario_name"]),
            )

    def test_symbol_performance_falls_back_when_daily_history_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prior_dir = base / "data_20260730"
            current_dir = base / "data_20260731"
            prior_dir.mkdir()
            current_dir.mkdir()
            prior_row = {column: None for column in SYMBOL_PERFORMANCE_COLUMNS}
            prior_row.update(
                {
                    "symbol": "MES",
                    "total_selected_trades": 5,
                    "wins": 3,
                    "losses": 2,
                    "breakeven_trades": 0,
                    "forced_eod_exits": 0,
                    "total_pnl": 100.0,
                    "total_R": 1.0,
                    "last_updated_date": "20260730",
                }
            )
            pd.DataFrame([prior_row], columns=SYMBOL_PERFORMANCE_COLUMNS).to_csv(
                prior_dir / "futures_orb_symbol_performance.csv",
                index=False,
            )
            current_plan = {
                "date": "2026-07-31",
                "paper_plan_id": "mes-current",
                "signal_id": "mes-current",
                "symbol": "MES",
                "paper_order_status": "PLANNED_ONLY",
                "trade_allowed": True,
                "trade_R": 1.5,
                "final_total_pnl_simulated": 150.0,
                "actual_risk_dollars": 100.0,
                "forced_eod_exit": False,
                "selected_stop_model": "1.5_ATR",
                "orb_window_minutes": 15,
                "selected_signal_time_et": "2026-07-31T09:47:00-04:00",
            }
            rows = FuturesORBResearchReporter(self.config)._symbol_performance_rows(
                current_dir,
                pd.DataFrame([current_plan]),
                "20260731",
            )

        mes = next(row for row in rows if row["symbol"] == "MES")
        self.assertEqual(int(mes["total_selected_trades"]), 6)
        self.assertAlmostEqual(float(mes["total_pnl"]), 250.0)
        self.assertAlmostEqual(float(mes["total_R"]), 2.5)

    def _run(
        self,
        signals: list[dict],
        *,
        outcomes: list[dict] | None = None,
        bars_by_signal_id: dict[str, pd.DataFrame] | None = None,
        config: ScannerConfig | None = None,
        detection_time: datetime | None = None,
        official_net_liquidation: float | None = 10000.0,
    ):
        """Run the planner against temporary source and output CSV files."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            signal_path = base / "futures_orb_signals_20260731_all.csv"
            pd.DataFrame(signals, columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS).to_csv(
                signal_path,
                index=False,
            )
            outcome_path = None
            if outcomes is not None:
                outcome_path = base / "futures_orb_outcomes_20260731_all.csv"
                pd.DataFrame(outcomes).to_csv(outcome_path, index=False)
            planner = FuturesORBPaperTradePlanner(config or self.config)
            with redirect_stdout(io.StringIO()):
                result = planner.create_daily_plan_files(
                    signal_path=signal_path,
                    outcome_path=outcome_path,
                    output_dir=base,
                    detection_time=detection_time or self.detection_time,
                    bars_2min_by_signal_id=bars_by_signal_id,
                    official_net_liquidation=official_net_liquidation,
                    official_account_value_timestamp=(
                        detection_time or self.detection_time
                        if official_net_liquidation is not None
                        else None
                    ),
                )
            plans = pd.read_csv(result.plan_path)
            management = pd.read_csv(result.management_path)
        return plans, management, result

    @staticmethod
    def _signal(
        symbol: str,
        window: int,
        *,
        risk_points: float,
        signal_id: str | None = None,
        direction: str = "SHORT",
        signal_time: str | None = None,
    ) -> dict:
        """Create one synthetic ORB signal row with matching stop/risk fields."""
        entry = 1000.0
        stop = entry + risk_points if direction == "SHORT" else entry - risk_points
        point_values = {"MES": 5.0, "MNQ": 2.0, "M2K": 5.0, "MYM": 0.5}
        target_sign = -1 if direction == "SHORT" else 1
        row = {column: None for column in FUTURES_ORB_SIGNAL_CSV_COLUMNS}
        breakout_time = signal_time or f"2026-07-31T09:{32 + window:02d}:00-04:00"
        row.update(
            {
                "date": "2026-07-31",
                "symbol": symbol,
                "local_symbol": f"{symbol}U6",
                "contract_month": "202609",
                "strategy_name": "FUTURES_ORB",
                "orb_window_minutes": window,
                "direction": direction,
                "opening_range_start": "2026-07-31T09:30:00-04:00",
                "opening_range_end": f"2026-07-31T09:{30 + window:02d}:00-04:00",
                "breakout_candle_time": breakout_time,
                "entry_price": entry,
                "stop_1_5_atr": stop,
                "stop_2_0_atr": stop,
                "risk_1_5_atr_points": risk_points,
                "risk_2_0_atr_points": risk_points,
                "risk_1_5_atr_dollars": risk_points * point_values[symbol],
                "risk_2_0_atr_dollars": risk_points * point_values[symbol],
                "target_1_5R_1_5_atr": entry + target_sign * risk_points * 1.5,
                "target_2R_1_5_atr": entry + target_sign * risk_points * 2.0,
                "target_1_5R_2_0_atr": entry + target_sign * risk_points * 1.5,
                "target_2R_2_0_atr": entry + target_sign * risk_points * 2.0,
                "signal_id": signal_id or f"{symbol}-{window}-{risk_points}",
            }
        )
        return row

    @staticmethod
    def _bars(*rows: tuple[str, float, float, float, float]) -> pd.DataFrame:
        """Create synthetic OHLC bars for management simulation tests."""
        return pd.DataFrame(
            [
                {
                    "date": timestamp,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": 1000,
                }
                for timestamp, open_price, high, low, close in rows
            ]
        )

    @staticmethod
    def _outcome_row(
        signal_id: str,
        stop_model: str,
        *,
        first_outcome: str,
        first_time: str | None = None,
        target_1_5r_status: str = "NOT_HIT",
        target_2r_status: str = "NOT_HIT",
        stop_status: str | None = None,
        final_time: str | None = None,
        final_price: float | None = None,
    ) -> dict:
        """Create a minimal synthetic ORB outcome row for dynamic-risk tests."""
        stop_status = stop_status or ("HIT" if first_outcome in {"STOP_HIT", "AMBIGUOUS"} else "NOT_HIT")
        target_1_5r_status = (
            "HIT"
            if first_outcome in {"TARGET_1_5R_HIT", "TARGET_2R_HIT"}
            else target_1_5r_status
        )
        target_2r_status = "HIT" if first_outcome == "TARGET_2R_HIT" else target_2r_status
        row = {
            "signal_id": signal_id,
            "final_time_checked": final_time,
            "final_price_checked": final_price,
        }
        row[f"first_outcome_{stop_model}"] = first_outcome
        row[f"first_outcome_time_{stop_model}"] = first_time
        row[f"outcome_1_5R_{stop_model}"] = target_1_5r_status
        row[f"outcome_2R_{stop_model}"] = target_2r_status
        row[f"outcome_stop_{stop_model}"] = stop_status
        return row

    def _assert_allocation(
        self,
        row: pd.Series,
        target_1_5r: int,
        target_2r: int,
        runner: int,
    ) -> None:
        """Assert staged contract allocation columns."""
        self.assertEqual(row["target_1_5R_contracts"], target_1_5r)
        self.assertEqual(row["target_2R_contracts"], target_2r)
        self.assertEqual(row["runner_contracts"], runner)


if __name__ == "__main__":
    unittest.main()
