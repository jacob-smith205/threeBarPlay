"""Create paper-only Futures ORB trade plans from detected ORB signals.

This module is deliberately downstream of Futures ORB signal detection. It
does not change entry rules, the ORB priority ladder, or order placement.
It reads already-detected signals, selects at most one per symbol, sizes a
paper-only plan, and writes CSV reports for review.
"""

from __future__ import annotations

import logging
import math
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig
from futures_orb_detector import FUTURES_ORB_SIGNAL_CSV_COLUMNS, STRATEGY_NAME
from futures_orb_execution import calculate_official_futures_orb_size
from futures_orb_execution_candidate import (
    STOP_MODEL_BY_WINDOW,
    STOP_MODEL_LABELS,
    STOP_PRICE_COLUMN_BY_MODEL,
    build_official_orb_execution_candidate,
)
from futures_indicators import (
    add_average_true_range,
    ratchet_atr_trailing_stop,
)
from futures_orb_research import (
    ORB_QUALITY_COLUMNS,
    FuturesORBResearchReporter,
    combined_plan_research_columns,
)


EASTERN = ZoneInfo("America/New_York")


def select_priority_orb_signal(
    symbol_signals: pd.DataFrame,
    *,
    use_priority_ladder: bool = True,
) -> dict[str, Any] | None:
    """Select the first 15, then 20, then 25-minute signal for one symbol."""
    if symbol_signals.empty:
        return None
    windows = (
        (15, 20, 25)
        if use_priority_ladder
        else tuple(sorted(symbol_signals["orb_window_minutes"].unique()))
    )
    for window in windows:
        rows = symbol_signals[
            pd.to_numeric(
                symbol_signals["orb_window_minutes"], errors="coerce"
            )
            == int(window)
        ]
        if not rows.empty:
            return rows.iloc[0].to_dict()
    return None


FUTURES_ORB_PAPER_PLAN_COLUMNS = [
    "date",
    "plan_created_time",
    "plan_created_time_et",
    "paper_plan_id",
    "symbol",
    "local_symbol",
    "contract_month",
    "contract_con_id",
    "strategy_name",
    "orb_window_minutes",
    "direction",
    "signal_id",
    "signal_time",
    "signal_time_et",
    "signal_confirmed_time",
    "momentum_direction_at_confirmation",
    "momentum_asof_timestamp",
    "momentum_source_last_completed_bar",
    "cross_market_state_at_confirmation",
    "validation_status",
    "validation_reason",
    "chronological_rank",
    "selected_signal_time",
    "selected_signal_time_et",
    "entry_price",
    "selected_stop_model",
    "stop_price",
    "risk_points",
    "point_value",
    "risk_dollars_per_contract",
    "account_net_liquidation_for_sizing",
    "account_value_timestamp",
    "risk_percent_per_trade",
    "max_open_risk_percent",
    "official_sizing_source",
    "sizing_source",
    "risk_budget",
    "planned_contracts",
    "official_execution_comparable",
    "configured_risk_dollars_per_trade",
    "contracts",
    "simulation_planned_entry",
    "simulation_stop",
    "simulation_quantity",
    "simulation_risk_per_contract",
    "simulation_initial_risk",
    "actual_risk_dollars",
    "max_total_open_risk_dollars",
    "cumulative_planned_risk_dollars",
    "active_open_risk_before_trade",
    "active_open_risk_after_trade",
    "active_risk_released_time",
    "active_risk_released_time_et",
    "active_risk_release_reason",
    "active_risk_after_release",
    "trade_close_time_simulated",
    "trade_close_time_simulated_et",
    "trade_close_reason_simulated",
    "realized_pnl_simulated",
    "marked_pnl_at_final_check",
    "is_open_at_final_check",
    "dynamic_risk_mode_enabled",
    "max_open_risk_rule_used",
    "chronological_processing_notes",
    "trade_allowed",
    "skip_reason",
    "order_placement_enabled",
    "paper_order_status",
    "management_style",
    "target_1_5R",
    "target_2R",
    "full_exit_target_R",
    "full_exit_target_price",
    "target_1_5R_contracts",
    "target_2R_contracts",
    "runner_contracts",
    "stop_after_1_5R",
    "stop_after_2R",
    "runner_hard_stop",
    "runner_trail_mode",
    "runner_trail_active",
    "runner_trail_method",
    "runner_atr_period",
    "runner_atr_multiplier",
    "runner_trail_activation_time_et",
    "runner_initial_protective_stop",
    "runner_current_trailing_stop",
    "runner_previous_trailing_stop",
    "runner_trailing_stop_hit",
    "runner_trailing_stop_hit_time_et",
    "runner_trailing_stop_exit_price",
    "runner_trailing_stop_updates",
    "runner_max_favorable_R_after_activation",
    "target_1_5R_hit",
    "target_2R_hit",
    "selected_stop_hit",
    "breakeven_stop_hit",
    "runner_hard_stop_hit",
    "target_1_5R_hit_time_et",
    "target_2R_hit_time_et",
    "selected_stop_hit_time_et",
    "breakeven_stop_hit_time_et",
    "runner_hard_stop_hit_time_et",
    "first_exit_event",
    "first_exit_event_time_et",
    "final_checked_price",
    "final_checked_time_et",
    "first_partial_pnl",
    "second_partial_pnl",
    "runner_realized_pnl",
    "runner_marked_pnl_at_final_check",
    "runner_locked_min_pnl",
    "realized_pnl_simulated_closed_legs_only",
    "total_pnl_with_runner_marked_final",
    "total_min_locked_pnl_with_runner_hard_stop",
    "runner_eod_exit_pnl",
    "total_pnl_after_eod_force_close",
    "full_day_management_enabled",
    "management_bar_size",
    "force_close_time_et",
    "force_close_price",
    "force_close_time_actual_et",
    "force_close_reason",
    "eod_exit_price_source",
    "unresolved_before_eod",
    "unresolved_after_eod",
    "final_trade_status",
    "final_trade_close_time_et",
    "final_trade_close_price",
    "final_realized_pnl_simulated",
    "final_marked_pnl_simulated",
    "final_total_pnl_simulated",
    "forced_eod_exit",
    "forced_eod_exit_time_et",
    "is_open_after_eod",
    "final_notes",
    "runner_status",
    "simulation_notes",
    "notes",
] + combined_plan_research_columns()

FUTURES_ORB_PAPER_MANAGEMENT_COLUMNS = [
    "paper_plan_id",
    "date",
    "symbol",
    "local_symbol",
    "contract_month",
    "direction",
    "chronological_rank",
    "leg_number",
    "leg_type",
    "contracts",
    "target_R",
    "target_price",
    "simulated_leg_fill_time",
    "simulated_leg_fill_time_et",
    "simulated_leg_status",
    "simulated_leg_pnl",
    "stop_action_after_fill",
    "new_stop_price_after_fill",
    "active_risk_before_leg",
    "active_risk_after_leg",
    "simulated_stop_after_leg",
    "full_day_management_enabled",
    "force_close_time_et",
    "leg_fill_time_et",
    "leg_exit_reason",
    "leg_exit_price",
    "leg_pnl",
    "leg_status",
    "forced_eod_exit",
    "orb_quality_score",
    "orb_quality_bucket",
    "runner_trail_method",
    "runner_current_trailing_stop",
    "runner_trailing_stop_hit",
    "runner_trailing_stop_hit_time_et",
    "notes",
]

OUTCOME_FIELDS_BY_STOP_MODEL = {
    "1_5_atr": {
        "first_outcome": "first_outcome_1_5_atr",
        "first_time": "first_outcome_time_1_5_atr",
        "stop_status": "outcome_stop_1_5_atr",
        "target_1_5R": "outcome_1_5R_1_5_atr",
        "target_2R": "outcome_2R_1_5_atr",
    },
    "2_0_atr": {
        "first_outcome": "first_outcome_2_0_atr",
        "first_time": "first_outcome_time_2_0_atr",
        "stop_status": "outcome_stop_2_0_atr",
        "target_1_5R": "outcome_1_5R_2_0_atr",
        "target_2R": "outcome_2R_2_0_atr",
    },
}


@dataclass(frozen=True, slots=True)
class FuturesORBPaperPlannerResult:
    """Counts and paths produced by one ORB paper-planning run."""

    plan_path: Path
    management_path: Path
    signal_count: int
    eligible_symbol_count: int
    plan_count: int
    skipped_count: int
    skip_reason_counts: dict[str, int]
    total_planned_risk: float
    management_row_count: int
    planning_enabled: bool
    order_placement_enabled: bool


class FuturesORBPaperTradePlanner:
    """Build review-only paper trade plans from daily Futures ORB signals."""

    def __init__(
        self,
        scanner_config: ScannerConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        """Store sizing/risk configuration while keeping orders disabled."""
        self.config = scanner_config
        self.logger = logger or logging.getLogger(__name__)
        self.research_reporter = FuturesORBResearchReporter(
            scanner_config,
            self.logger,
        )

    def create_daily_plan_files(
        self,
        *,
        signal_path: Path,
        outcome_path: Path | None = None,
        output_dir: Path,
        detection_time: datetime,
        bars_2min_by_signal_id: dict[str, pd.DataFrame] | None = None,
        official_net_liquidation: float | None = None,
        official_account_value_timestamp: Any = None,
    ) -> FuturesORBPaperPlannerResult:
        """Read ORB signals and rewrite daily paper plan/management CSVs."""
        output_dir.mkdir(parents=True, exist_ok=True)
        detection_time_et = self._as_et_timestamp(detection_time)
        date_text = detection_time_et.strftime("%Y%m%d")
        plan_path = output_dir / f"futures_orb_paper_trade_plans_{date_text}_all.csv"
        management_path = (
            output_dir / f"futures_orb_paper_trade_management_{date_text}_all.csv"
        )
        execution_sizing = self._load_persisted_execution_sizing(
            output_dir,
            date_text,
        )

        print("Futures ORB chronological paper planner started")
        print("Futures ORB management simulation started")
        if self.config.enable_futures_orb_full_day_management:
            print("Futures ORB full-day management started")
            print(
                "Management bar size: "
                f"{self.config.futures_orb_runner_management_bar_size}"
            )
            print(f"Force-close cutoff time: {self.config.futures_orb_force_close_time_et} ET")
        print("Timestamp normalization mode: timezone-aware; naive values assumed Eastern market time.")
        print("Timezone used for visible output: America/New_York")
        print(
            "SIMULATION planner broker placement: disabled "
            "(official broker PAPER execution is a separate gated service)."
        )

        signals = self.research_reporter.enrich_signal_dataframe(
            self._read_signal_csv(signal_path)
        )
        self._write_csv(
            signal_path,
            signals.to_dict("records"),
            FUTURES_ORB_SIGNAL_CSV_COLUMNS,
        )
        outcomes = self._read_outcome_csv(outcome_path)
        if not self.config.enable_futures_orb_paper_planning:
            self._write_csv(plan_path, [], FUTURES_ORB_PAPER_PLAN_COLUMNS)
            self._write_csv(
                management_path,
                [],
                FUTURES_ORB_PAPER_MANAGEMENT_COLUMNS,
            )
            self.research_reporter.write_research_reports(
                signal_path=signal_path,
                plan_path=plan_path,
                management_path=management_path,
                output_dir=output_dir,
                detection_time=detection_time_et.to_pydatetime(),
                bars_2min_by_signal_id=bars_2min_by_signal_id,
            )
            print("Futures ORB paper planning disabled.")
            return FuturesORBPaperPlannerResult(
                plan_path=plan_path,
                management_path=management_path,
                signal_count=len(signals),
                eligible_symbol_count=0,
                plan_count=0,
                skipped_count=0,
                skip_reason_counts={},
                total_planned_risk=0.0,
                management_row_count=0,
                planning_enabled=False,
                order_placement_enabled=bool(
                    self.config.enable_futures_orb_paper_order_placement
                ),
            )

        try:
            plan_rows, management_rows = self._build_plan_rows(
                signals,
                outcomes,
                detection_time=detection_time_et.to_pydatetime(),
                bars_2min_by_signal_id=bars_2min_by_signal_id or {},
                official_net_liquidation=official_net_liquidation,
                official_account_value_timestamp=official_account_value_timestamp,
                execution_sizing_by_trade_id=execution_sizing,
            )
        except Exception as exc:
            self.logger.exception("Futures ORB management simulation failed: %s", exc)
            print(f"Futures ORB management simulation failed safely: {exc}")
            plan_rows, management_rows = [], []

        plan_rows = self.research_reporter.enrich_plan_rows(
            plan_rows,
            signals,
            detection_time=detection_time_et.to_pydatetime(),
            bars_2min_by_signal_id=bars_2min_by_signal_id or {},
        )
        management_rows = [
            management_row
            for row in plan_rows
            for management_row in self._management_rows(row)
        ]
        self._write_csv(plan_path, plan_rows, FUTURES_ORB_PAPER_PLAN_COLUMNS)
        self._write_csv(
            management_path,
            management_rows,
            FUTURES_ORB_PAPER_MANAGEMENT_COLUMNS,
        )
        self.research_reporter.write_research_reports(
            signal_path=signal_path,
            plan_path=plan_path,
            management_path=management_path,
            output_dir=output_dir,
            detection_time=detection_time_et.to_pydatetime(),
            bars_2min_by_signal_id=bars_2min_by_signal_id or {},
        )

        planned_rows = [
            row for row in plan_rows if row["paper_order_status"] == "PLANNED_ONLY"
        ]
        skipped_rows = [
            row for row in plan_rows if row["paper_order_status"] != "PLANNED_ONLY"
        ]
        skip_reason_counts = self._skip_reason_counts(skipped_rows)
        total_risk = sum(
            float(row["actual_risk_dollars"] or 0.0) for row in planned_rows
        )
        eligible_symbols = {
            str(row["symbol"]).strip().upper()
            for row in plan_rows
            if str(row.get("signal_id", "")).strip()
        }

        print(f"Number of ORB signals found: {len(signals)}")
        print(f"Number of symbols with eligible signals: {len(eligible_symbols)}")
        print(f"Number of paper plans simulated: {len(planned_rows)}")
        print(f"Number of skipped signals: {len(skipped_rows)}")
        print(f"Skip reasons: {skip_reason_counts if skip_reason_counts else 'None'}")
        print(f"Selected stop models used: {self._selected_stop_model_counts(planned_rows)}")
        print(
            "Selected stop outcome columns used: "
            f"{self._selected_stop_outcome_columns_used(planned_rows)}"
        )
        print(
            "Number of selected stop hits detected: "
            f"{sum(1 for row in plan_rows if bool(row.get('selected_stop_hit')))}"
        )
        print(
            "Number of stopped trades with missing timestamps: "
            f"{sum(1 for row in plan_rows if row.get('selected_stop_hit_time_et') == 'UNKNOWN_STOP_TIME')}"
        )
        print(
            "Number of small-size trades where 1R was ignored correctly: "
            f"{sum(1 for row in plan_rows if 'SMALL_SIZE_1R_IGNORED_FOR_EXIT' in str(row.get('simulation_notes', '')))}"
        )
        print(
            "Number of active ORB paper trades being managed: "
            f"{sum(1 for row in plan_rows if bool(row.get('is_open_at_final_check')))}"
        )
        print(
            "Number of trades force-closed at EOD: "
            f"{sum(1 for row in plan_rows if bool(row.get('forced_eod_exit')))}"
        )
        print(
            "Number of unresolved trades after EOD: "
            f"{sum(1 for row in plan_rows if bool(row.get('unresolved_after_eod')))}"
        )
        print(
            "Total simulated P/L after EOD force close: "
            f"{self._round(self._sum_column(plan_rows, 'total_pnl_after_eod_force_close'))}"
        )
        print(f"Total planned ORB paper risk: {round(total_risk, 6)}")
        print(
            "Number of trades closed at stop: "
            f"{self._count_reason(plan_rows, 'CLOSED_STOP') + self._count_reason(plan_rows, 'CLOSED_STOP_TIME_UNKNOWN')}"
        )
        print(
            "Number of trades closed at 1.5R full exit: "
            f"{self._count_reason(plan_rows, 'CLOSED_TARGET_1_5R_FULL')}"
        )
        print(
            "Number of scale-out trades with first partial filled: "
            f"{sum(1 for row in plan_rows if bool(row.get('target_1_5R_hit')) and row.get('management_style') == 'SCALE_OUT_1_5R_2R_TRAIL')}"
        )
        print(
            "Number of scale-out trades with second partial filled: "
            f"{sum(1 for row in plan_rows if bool(row.get('target_2R_hit')) and row.get('management_style') == 'SCALE_OUT_1_5R_2R_TRAIL')}"
        )
        print(
            "Number of official 1.0 ATR runners open: "
            f"{sum(1 for row in plan_rows if row.get('runner_status') == 'OPEN_ATR_TRAIL')}"
        )
        print(
            "Total realized P/L from closed legs: "
            f"{self._round(self._sum_column(plan_rows, 'realized_pnl_simulated_closed_legs_only'))}"
        )
        print(
            "Total marked P/L including runners: "
            f"{self._round(self._sum_column(plan_rows, 'total_pnl_with_runner_marked_final'))}"
        )
        print(
            "Ambiguous same-bar events: "
            f"{sum(1 for row in plan_rows if 'AMBIGUOUS_SAME_BAR_SEQUENCE_ASSUMED_CONSERVATIVE' in str(row.get('simulation_notes', '')))}"
        )
        print("Futures ORB paper order placement is disabled.")
        if not planned_rows:
            print("No Futures ORB paper plans were created.")

        return FuturesORBPaperPlannerResult(
            plan_path=plan_path,
            management_path=management_path,
            signal_count=len(signals),
            eligible_symbol_count=len(eligible_symbols),
            plan_count=len(planned_rows),
            skipped_count=len(skipped_rows),
            skip_reason_counts=skip_reason_counts,
            total_planned_risk=round(total_risk, 6),
            management_row_count=len(management_rows),
            planning_enabled=True,
            order_placement_enabled=bool(
                self.config.enable_futures_orb_paper_order_placement
            ),
        )

    def _build_plan_rows(
        self,
        signals: pd.DataFrame,
        outcomes: pd.DataFrame,
        *,
        detection_time: datetime,
        bars_2min_by_signal_id: dict[str, pd.DataFrame],
        official_net_liquidation: float | None = None,
        official_account_value_timestamp: Any = None,
        execution_sizing_by_trade_id: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Build plan rows in true chronological signal order."""
        clean_signals = self._prepare_signals(signals)
        if clean_signals.empty:
            return [], []

        plan_rows: list[dict[str, Any]] = []
        active_trades: list[dict[str, Any]] = []
        cumulative_planned_risk = 0.0
        planned_count = 0
        research_symbols = self._research_symbols()
        outcomes_by_signal_id = self._outcomes_by_signal_id(outcomes)
        selected_signals: list[dict[str, Any]] = []

        for symbol in research_symbols:
            symbol_signals = clean_signals[clean_signals["symbol"] == symbol].copy()
            if symbol_signals.empty:
                continue

            selected_signal = self._select_priority_signal(symbol_signals)
            if selected_signal is None:
                continue
            selected_signals.append(selected_signal)

        selected_signals = sorted(
            selected_signals,
            key=lambda signal: (
                self._timestamp_sort_value(signal.get("breakout_candle_time")),
                str(signal.get("symbol", "")).strip().upper(),
                int(signal.get("orb_window_minutes", 0)),
            ),
        )
        print(f"Number of selected per-symbol ORB candidates: {len(selected_signals)}")
        if selected_signals:
            sorted_summary = ", ".join(
                f"{signal.get('symbol')}@{self._timestamp_text(self._as_et_timestamp_or_none(signal.get('breakout_candle_time')))}"
                for signal in selected_signals
            )
            print(f"Candidates sorted by signal_time: {sorted_summary}")

        for chronological_rank, selected_signal in enumerate(selected_signals, start=1):
            signal_id = str(selected_signal.get("signal_id", "")).strip()
            signal_time = self._as_et_timestamp(selected_signal.get("breakout_candle_time"))
            candidate = build_official_orb_execution_candidate(
                selected_signal,
                point_values=self.config.futures_point_values,
                candidate_source="OFFICIAL_THEORETICAL_PLANNER",
                detected_at=detection_time,
            )
            self._release_active_risk(active_trades, signal_time)
            active_risk_before = self._active_open_risk(active_trades)

            plan_row, risk_to_add, lifecycle = self._build_plan_row(
                selected_signal,
                outcome=outcomes_by_signal_id.get(signal_id, {}),
                bars_2min=bars_2min_by_signal_id.get(signal_id, pd.DataFrame()),
                detection_time=detection_time,
                planned_count=planned_count,
                cumulative_planned_risk=cumulative_planned_risk,
                active_open_risk=active_risk_before,
                chronological_rank=chronological_rank,
                official_net_liquidation=official_net_liquidation,
                official_account_value_timestamp=official_account_value_timestamp,
                persisted_execution_sizing=(
                    (execution_sizing_by_trade_id or {}).get(candidate.trade_id)
                ),
            )
            plan_rows.append(plan_row)
            print(
                "ORB paper candidate "
                f"{plan_row['symbol']} {plan_row['orb_window_minutes']}-min "
                f"at {plan_row['selected_signal_time_et']}: active risk before="
                f"{plan_row['active_open_risk_before_trade']}, status="
                f"{plan_row['paper_order_status']}"
            )
            if plan_row["paper_order_status"] == "PLANNED_ONLY":
                planned_count += 1
                cumulative_planned_risk += risk_to_add
                active_trades.append(
                    {
                        "row": plan_row,
                        "active_risk": risk_to_add,
                        "release_time": lifecycle["active_risk_release_time"],
                        "release_reason": lifecycle["active_risk_release_reason"],
                    }
                )

        self._release_active_risk(active_trades, self._as_et_timestamp(detection_time))
        management_rows = [
            management_row
            for row in plan_rows
            for management_row in self._management_rows(row)
        ]

        return plan_rows, management_rows

    def _build_plan_row(
        self,
        signal: dict[str, Any],
        *,
        outcome: dict[str, Any],
        bars_2min: pd.DataFrame,
        detection_time: datetime,
        planned_count: int,
        cumulative_planned_risk: float,
        active_open_risk: float,
        chronological_rank: int,
        official_net_liquidation: float | None = None,
        official_account_value_timestamp: Any = None,
        persisted_execution_sizing: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], float, dict[str, Any]]:
        """Create one planned or skipped paper-plan row from a selected signal."""
        detection_time_et = self._as_et_timestamp(detection_time)
        signal_time = self._as_et_timestamp_or_none(signal.get("breakout_candle_time"))
        date_text = str(signal["date"])
        symbol = str(signal["symbol"]).strip().upper()
        local_symbol = str(signal.get("local_symbol", symbol)).strip()
        contract_month = str(signal.get("contract_month", "")).strip()
        direction = str(signal.get("direction", "")).strip().upper()
        window = int(signal["orb_window_minutes"])
        signal_id = str(signal.get("signal_id", "")).strip()
        candidate = build_official_orb_execution_candidate(
            signal,
            point_values=self.config.futures_point_values,
            candidate_source="OFFICIAL_THEORETICAL_PLANNER",
            detected_at=detection_time_et.to_pydatetime(),
        )
        entry_price = candidate.entry_price
        stop_model = candidate.selected_stop_model_key
        stop_price = candidate.selected_stop_price
        risk_points = candidate.risk_distance
        point_value = candidate.point_value
        risk_dollars_per_contract = candidate.risk_per_contract
        risk_percent_for_trade = self.config.futures_orb_risk_percent_per_trade
        max_open_risk_percent_for_trade = (
            self.config.futures_orb_max_open_risk_percent
        )
        account_net_liquidation = self._as_float(official_net_liquidation)
        account_value_timestamp = self._timestamp_text(
            self._as_et_timestamp_or_none(official_account_value_timestamp)
        )
        sizing_source = "IBKR_NETLIQ"
        official_execution_comparable = (
            account_net_liquidation is not None and account_net_liquidation > 0
        )
        persisted = persisted_execution_sizing or {}
        persisted_contracts = self._as_float(persisted.get("contracts_requested"))
        persisted_budget = self._as_float(
            persisted.get("calculated_trade_risk_budget")
        )
        persisted_max_budget = self._as_float(
            persisted.get("calculated_max_open_risk_budget")
        )
        persisted_net_liquidation = self._as_float(
            persisted.get("account_net_liquidation_at_sizing")
        )
        persisted_risk_per_contract = self._as_float(
            persisted.get("risk_dollars_per_contract")
        )
        persisted_actual_risk = self._as_float(
            persisted.get("actual_initial_risk")
        )
        persisted_planned_risk = self._as_float(
            persisted.get("planned_initial_risk")
        )
        if persisted_contracts is not None and persisted_contracts >= 0:
            contracts = int(persisted_contracts)
            account_net_liquidation = persisted_net_liquidation
            account_value_timestamp = str(
                persisted.get("account_value_timestamp")
                or persisted.get("account_refresh_time")
                or ""
            ) or None
            risk_cap = persisted_budget or 0.0
            max_total_risk = persisted_max_budget or 0.0
            risk_dollars_per_contract = persisted_risk_per_contract
            # The persisted execution row contains both the immutable planned
            # risk and the later broker-fill risk. Simulation owns the planned
            # denominator and must never inherit post-fill slippage/resizing.
            actual_risk = (
                persisted_planned_risk
                if persisted_planned_risk is not None
                and persisted_planned_risk > 0
                else (
                    (persisted_risk_per_contract or 0.0) * contracts
                    if persisted_risk_per_contract is not None
                    else persisted_actual_risk or 0.0
                )
            )
            risk_percent_for_trade = self._as_float(
                persisted.get("risk_percent_per_trade")
            ) or risk_percent_for_trade
            max_open_risk_percent_for_trade = self._as_float(
                persisted.get("max_open_risk_percent")
            ) or max_open_risk_percent_for_trade
            dynamic_risk_allowed = contracts >= 1
            dynamic_risk_reason = ""
            sizing_source = "IBKR_NETLIQ"
            official_execution_comparable = (
                account_net_liquidation is not None
                and account_net_liquidation > 0
                and contracts >= 1
            )
        else:
            if account_net_liquidation is None or account_net_liquidation <= 0:
                account_net_liquidation = float(
                    self.config.futures_orb_simulation_account_size
                )
                sizing_source = "RESEARCH_FALLBACK"
                official_execution_comparable = False
                account_value_timestamp = None
            decision = calculate_official_futures_orb_size(
                net_liquidation=account_net_liquidation,
                entry_price=entry_price,
                stop_price=stop_price,
                point_value=point_value,
                risk_percent_per_trade=self.config.futures_orb_risk_percent_per_trade,
                max_open_risk_percent=self.config.futures_orb_max_open_risk_percent,
                active_open_risk=active_open_risk,
            )
            risk_cap = decision.trade_risk_budget
            max_total_risk = decision.max_open_risk_budget
            contracts = decision.contracts
            actual_risk = decision.actual_initial_risk
            dynamic_risk_allowed = decision.allowed
            dynamic_risk_reason = decision.rejection_reason
        status = "PLANNED_ONLY"
        skip_reason = ""
        active_symbols = set(self._active_paper_symbols())

        if not signal_id and self.config.futures_orb_paper_require_signal_detected:
            status = "SKIPPED_NO_SIGNAL"
            skip_reason = "No detected Futures ORB signal was available."
        elif symbol not in active_symbols:
            status = "SKIPPED_RESEARCH_ONLY_SYMBOL"
            skip_reason = "RESEARCH_ONLY_SYMBOL"
        elif (
            entry_price is None
            or stop_price is None
            or risk_points is None
            or risk_points <= 0
            or point_value is None
            or point_value <= 0
            or risk_dollars_per_contract is None
            or risk_dollars_per_contract <= 0
        ):
            status = "SKIPPED_INVALID_STOP"
            skip_reason = candidate.validation_reason or (
                "Selected stop produced missing, zero, or invalid risk."
            )
        elif not official_execution_comparable:
            status = "RESEARCH_FALLBACK_ONLY"
            skip_reason = "OFFICIAL_NETLIQ_UNAVAILABLE_RESEARCH_FALLBACK_ONLY"
        elif (
            contracts < 1
            and self.config.futures_orb_paper_skip_if_contracts_less_than_one
        ):
            status = "SKIPPED_CONTRACTS_LESS_THAN_ONE"
            skip_reason = "Risk too high: one contract exceeds configured risk cap."
        elif planned_count >= int(self.config.futures_orb_paper_max_trades_per_day):
            status = "SKIPPED_MAX_DAILY_TRADES"
            skip_reason = "Maximum Futures ORB paper trades for the day reached."
        elif not dynamic_risk_allowed and dynamic_risk_reason == "MAX_DYNAMIC_OPEN_RISK_EXCEEDED":
            status = "SKIPPED_MAX_TOTAL_OPEN_RISK"
            skip_reason = "Adding this plan would exceed dynamic max open ORB risk."
        elif not dynamic_risk_allowed:
            status = "SKIPPED_RISK_VALIDATION"
            skip_reason = dynamic_risk_reason or "Dynamic risk validation failed."

        trade_allowed = status == "PLANNED_ONLY"
        management = self._management_values(
            direction=direction,
            entry_price=entry_price,
            risk_points=risk_points,
            contracts=contracts,
            trade_allowed=trade_allowed,
        )
        lifecycle = self._lifecycle_from_market_data(
            signal=signal,
            outcome=outcome,
            bars_2min=bars_2min,
            stop_model=stop_model,
            management=management,
            direction=direction,
            entry_price=entry_price,
            stop_price=stop_price,
            point_value=point_value,
            contracts=contracts,
            actual_risk_dollars=actual_risk,
            risk_points=risk_points,
            trade_allowed=trade_allowed,
            detection_time=detection_time_et,
        )
        planned_cumulative_risk = (
            cumulative_planned_risk + actual_risk
            if trade_allowed
            else cumulative_planned_risk
        )
        active_open_risk_after_trade = (
            active_open_risk + actual_risk if trade_allowed else active_open_risk
        )
        paper_plan_id = self._paper_plan_id(
            date_text=date_text,
            symbol=symbol,
            local_symbol=local_symbol,
            window=window,
            direction=direction,
            signal_id=signal_id,
        )
        active_release_text = self._timestamp_text(
            lifecycle["active_risk_release_time"]
        )
        trade_close_text = self._timestamp_text(
            lifecycle["trade_close_time_simulated"]
        )
        row = {
            "date": date_text,
            "plan_created_time": self._timestamp_text(detection_time_et),
            "plan_created_time_et": self._timestamp_text(detection_time_et),
            "paper_plan_id": paper_plan_id,
            "symbol": symbol,
            "local_symbol": local_symbol,
            "contract_month": contract_month,
            "contract_con_id": signal.get("contract_con_id"),
            "strategy_name": STRATEGY_NAME,
            "orb_window_minutes": window,
            "direction": direction,
            "signal_id": signal_id,
            "signal_time": self._timestamp_text(signal_time),
            "signal_time_et": self._timestamp_text(signal_time),
            "signal_confirmed_time": self._timestamp_text(
                self._as_et_timestamp_or_none(
                    signal.get("signal_confirmed_time")
                    or candidate.signal_confirmed_time
                )
            ),
            "momentum_direction_at_confirmation": signal.get(
                "momentum_direction_at_confirmation"
            ),
            "momentum_asof_timestamp": signal.get("momentum_asof_timestamp"),
            "momentum_source_last_completed_bar": signal.get(
                "momentum_source_last_completed_bar"
            ),
            "cross_market_state_at_confirmation": signal.get(
                "cross_market_state_at_confirmation"
            ),
            "validation_status": signal.get("validation_status"),
            "validation_reason": signal.get("validation_reason"),
            "chronological_rank": chronological_rank,
            "selected_signal_time": self._timestamp_text(signal_time),
            "selected_signal_time_et": self._timestamp_text(signal_time),
            "entry_price": self._round_optional(entry_price),
            "selected_stop_model": STOP_MODEL_LABELS.get(stop_model or "", stop_model),
            "stop_price": self._round_optional(stop_price),
            "risk_points": self._round_optional(risk_points),
            "point_value": self._round_optional(point_value),
            "risk_dollars_per_contract": self._round_optional(
                risk_dollars_per_contract
            ),
            "account_net_liquidation_for_sizing": self._round_optional(
                account_net_liquidation
            ),
            "account_value_timestamp": account_value_timestamp,
            "risk_percent_per_trade": risk_percent_for_trade,
            "max_open_risk_percent": max_open_risk_percent_for_trade,
            "official_sizing_source": sizing_source,
            "sizing_source": sizing_source,
            "risk_budget": self._round(risk_cap),
            "planned_contracts": int(contracts),
            "official_execution_comparable": official_execution_comparable,
            "configured_risk_dollars_per_trade": self._round(risk_cap),
            "contracts": int(contracts),
            "simulation_planned_entry": self._round_optional(entry_price),
            "simulation_stop": self._round_optional(
                self._as_float(persisted.get("initial_broker_stop_price"))
                or self._as_float(persisted.get("stop_normalized"))
                or stop_price
            ),
            "simulation_quantity": int(contracts),
            "simulation_risk_per_contract": self._round_optional(
                risk_dollars_per_contract
            ),
            "simulation_initial_risk": self._round(actual_risk),
            "actual_risk_dollars": self._round(actual_risk),
            "max_total_open_risk_dollars": self._round(max_total_risk),
            "cumulative_planned_risk_dollars": self._round(planned_cumulative_risk),
            "active_open_risk_before_trade": self._round(active_open_risk),
            "active_open_risk_after_trade": self._round(active_open_risk_after_trade),
            "active_risk_released_time": active_release_text,
            "active_risk_released_time_et": active_release_text,
            "active_risk_release_reason": lifecycle["active_risk_release_reason"],
            "active_risk_after_release": None,
            "trade_close_time_simulated": trade_close_text,
            "trade_close_time_simulated_et": trade_close_text,
            "trade_close_reason_simulated": lifecycle["trade_close_reason_simulated"],
            "realized_pnl_simulated": self._round_optional(
                lifecycle["realized_pnl_simulated"]
            ),
            "marked_pnl_at_final_check": self._round_optional(
                lifecycle["marked_pnl_at_final_check"]
            ),
            "is_open_at_final_check": lifecycle["is_open_at_final_check"],
            "dynamic_risk_mode_enabled": True,
            "max_open_risk_rule_used": "DYNAMIC_ACTIVE_OPEN_RISK",
            "chronological_processing_notes": lifecycle["simulation_notes"],
            "trade_allowed": trade_allowed,
            "skip_reason": skip_reason,
            "order_placement_enabled": bool(
                self.config.enable_futures_orb_paper_order_placement
            ),
            "paper_order_status": status,
            "management_style": management["management_style"],
            "target_1_5R": self._round_optional(management["target_1_5R"]),
            "target_2R": self._round_optional(management["target_2R"]),
            "full_exit_target_R": management["full_exit_target_R"],
            "full_exit_target_price": self._round_optional(
                management["full_exit_target_price"]
            ),
            "target_1_5R_contracts": management["target_1_5R_contracts"],
            "target_2R_contracts": management["target_2R_contracts"],
            "runner_contracts": management["runner_contracts"],
            "stop_after_1_5R": self._round_optional(management["stop_after_1_5R"]),
            "stop_after_2R": self._round_optional(management["stop_after_2R"]),
            "runner_hard_stop": self._round_optional(management["runner_hard_stop"]),
            "runner_trail_mode": self.config.futures_orb_runner_trail_mode,
            "runner_trail_active": lifecycle["runner_trail_active"],
            "runner_trail_method": lifecycle["runner_trail_method"],
            "runner_atr_period": lifecycle["runner_atr_period"],
            "runner_atr_multiplier": lifecycle["runner_atr_multiplier"],
            "runner_trail_activation_time_et": self._timestamp_text(
                lifecycle["runner_trail_activation_time"]
            ),
            "runner_initial_protective_stop": self._round_optional(
                lifecycle["runner_initial_protective_stop"]
            ),
            "runner_current_trailing_stop": self._round_optional(
                lifecycle["runner_current_trailing_stop"]
            ),
            "runner_previous_trailing_stop": self._round_optional(
                lifecycle["runner_previous_trailing_stop"]
            ),
            "runner_trailing_stop_hit": lifecycle["runner_trailing_stop_hit"],
            "runner_trailing_stop_hit_time_et": self._timestamp_text(
                lifecycle["runner_trailing_stop_hit_time"]
            ),
            "runner_trailing_stop_exit_price": self._round_optional(
                lifecycle["runner_trailing_stop_exit_price"]
            ),
            "runner_trailing_stop_updates": lifecycle[
                "runner_trailing_stop_updates"
            ],
            "runner_max_favorable_R_after_activation": self._round_optional(
                lifecycle["runner_max_favorable_R_after_activation"]
            ),
            "target_1_5R_hit": lifecycle["target_1_5R_hit"],
            "target_2R_hit": lifecycle["target_2R_hit"],
            "selected_stop_hit": lifecycle["selected_stop_hit"],
            "breakeven_stop_hit": lifecycle["breakeven_stop_hit"],
            "runner_hard_stop_hit": lifecycle["runner_hard_stop_hit"],
            "target_1_5R_hit_time_et": self._timestamp_text(
                lifecycle["target_1_5R_hit_time"]
            ),
            "target_2R_hit_time_et": self._timestamp_text(
                lifecycle["target_2R_hit_time"]
            ),
            "selected_stop_hit_time_et": self._timestamp_text(
                lifecycle["selected_stop_hit_time"]
            ),
            "breakeven_stop_hit_time_et": self._timestamp_text(
                lifecycle["breakeven_stop_hit_time"]
            ),
            "runner_hard_stop_hit_time_et": self._timestamp_text(
                lifecycle["runner_hard_stop_hit_time"]
            ),
            "first_exit_event": lifecycle["first_exit_event"],
            "first_exit_event_time_et": self._timestamp_text(
                lifecycle["first_exit_event_time"]
            ),
            "final_checked_price": self._round_optional(lifecycle["final_checked_price"]),
            "final_checked_time_et": self._timestamp_text(
                lifecycle["final_checked_time"]
            ),
            "first_partial_pnl": self._round_optional(lifecycle["first_partial_pnl"]),
            "second_partial_pnl": self._round_optional(lifecycle["second_partial_pnl"]),
            "runner_realized_pnl": self._round_optional(
                lifecycle["runner_realized_pnl"]
            ),
            "runner_marked_pnl_at_final_check": self._round_optional(
                lifecycle["runner_marked_pnl_at_final_check"]
            ),
            "runner_locked_min_pnl": self._round_optional(
                lifecycle["runner_locked_min_pnl"]
            ),
            "realized_pnl_simulated_closed_legs_only": self._round_optional(
                lifecycle["realized_pnl_simulated_closed_legs_only"]
            ),
            "total_pnl_with_runner_marked_final": self._round_optional(
                lifecycle["total_pnl_with_runner_marked_final"]
            ),
            "total_min_locked_pnl_with_runner_hard_stop": self._round_optional(
                lifecycle["total_min_locked_pnl_with_runner_hard_stop"]
            ),
            "runner_eod_exit_pnl": self._round_optional(
                lifecycle["runner_eod_exit_pnl"]
            ),
            "total_pnl_after_eod_force_close": self._round_optional(
                lifecycle["total_pnl_after_eod_force_close"]
            ),
            "full_day_management_enabled": bool(
                self.config.enable_futures_orb_full_day_management
            ),
            "management_bar_size": (
                self.config.futures_orb_runner_management_bar_size
            ),
            "force_close_time_et": self.config.futures_orb_force_close_time_et,
            "force_close_price": self._round_optional(lifecycle["force_close_price"]),
            "force_close_time_actual_et": self._timestamp_text(
                lifecycle["force_close_time_actual"]
            ),
            "force_close_reason": lifecycle["force_close_reason"],
            "eod_exit_price_source": self.config.futures_orb_eod_exit_price_source,
            "unresolved_before_eod": lifecycle["unresolved_before_eod"],
            "unresolved_after_eod": lifecycle["unresolved_after_eod"],
            "final_trade_status": lifecycle["final_trade_status"],
            "final_trade_close_time_et": self._timestamp_text(
                lifecycle["final_trade_close_time"]
            ),
            "final_trade_close_price": self._round_optional(
                lifecycle["final_trade_close_price"]
            ),
            "final_realized_pnl_simulated": self._round_optional(
                lifecycle["final_realized_pnl_simulated"]
            ),
            "final_marked_pnl_simulated": self._round_optional(
                lifecycle["final_marked_pnl_simulated"]
            ),
            "final_total_pnl_simulated": self._round_optional(
                lifecycle["final_total_pnl_simulated"]
            ),
            "forced_eod_exit": lifecycle["forced_eod_exit"],
            "forced_eod_exit_time_et": self._timestamp_text(
                lifecycle["forced_eod_exit_time"]
            ),
            "is_open_after_eod": lifecycle["is_open_after_eod"],
            "final_notes": lifecycle["final_notes"],
            "runner_status": lifecycle["runner_status"],
            "simulation_notes": lifecycle["simulation_notes"],
            "notes": self._notes(trade_allowed, management["management_style"]),
        }
        return row, actual_risk if trade_allowed else 0.0, lifecycle

    def _lifecycle_from_market_data(
        self,
        *,
        signal: dict[str, Any],
        outcome: dict[str, Any],
        bars_2min: pd.DataFrame,
        stop_model: str | None,
        management: dict[str, Any],
        direction: str,
        entry_price: float | None,
        stop_price: float | None,
        point_value: float | None,
        contracts: int,
        actual_risk_dollars: float,
        risk_points: float | None,
        trade_allowed: bool,
        detection_time: pd.Timestamp,
    ) -> dict[str, Any]:
        """Build the simulated management lifecycle for one selected plan."""
        lifecycle = self._empty_lifecycle()
        if not trade_allowed:
            return lifecycle
        if (
            entry_price is None
            or stop_price is None
            or point_value is None
            or risk_points is None
            or risk_points <= 0
            or contracts <= 0
        ):
            return lifecycle

        signal_time = self._as_et_timestamp_or_none(signal.get("breakout_candle_time"))
        future_bars = self._prepare_simulation_bars(bars_2min, signal_time)
        if not future_bars.empty:
            return self._simulate_management_from_bars(
                future_bars=future_bars,
                detection_time=detection_time,
                signal_time=signal_time,
                management=management,
                direction=direction,
                entry_price=entry_price,
                stop_price=stop_price,
                point_value=point_value,
                contracts=contracts,
                actual_risk_dollars=actual_risk_dollars,
                risk_points=risk_points,
            )

        lifecycle = self._simulate_management_from_outcome(
            outcome=outcome,
            stop_model=stop_model,
            management=management,
            direction=direction,
            entry_price=entry_price,
            point_value=point_value,
            contracts=contracts,
            actual_risk_dollars=actual_risk_dollars,
            risk_points=risk_points,
            detection_time=detection_time,
            signal_time=signal_time,
        )
        if not outcome:
            lifecycle["simulation_notes"] = self._append_note(
                lifecycle["simulation_notes"],
                "INSUFFICIENT_EVENT_TIMESTAMPS_FOR_SIMULATION",
            )
        return lifecycle

    def _simulate_management_from_bars(
        self,
        *,
        future_bars: pd.DataFrame,
        detection_time: pd.Timestamp,
        signal_time: pd.Timestamp | None,
        management: dict[str, Any],
        direction: str,
        entry_price: float,
        stop_price: float,
        point_value: float,
        contracts: int,
        actual_risk_dollars: float,
        risk_points: float,
    ) -> dict[str, Any]:
        """Run a conservative bar-by-bar management state machine."""
        lifecycle = self._empty_lifecycle()
        force_close_time = self._force_close_timestamp(
            signal_time or self._as_et_timestamp(future_bars.iloc[0]["date"])
        )
        after_eod = (
            bool(self.config.enable_futures_orb_full_day_management)
            and detection_time >= force_close_time
        )
        simulation_bars = self._bars_for_management_window(
            future_bars,
            detection_time=detection_time,
            force_close_time=force_close_time,
        )
        if simulation_bars.empty:
            lifecycle["final_notes"] = "DATA_MISSING_FOR_EOD_FINALIZATION"
            lifecycle["final_trade_status"] = "DATA_MISSING_FOR_EOD_FINALIZATION"
            lifecycle["unresolved_after_eod"] = after_eod
            lifecycle["is_open_after_eod"] = after_eod
            lifecycle["simulation_notes"] = self._append_note(
                lifecycle["simulation_notes"],
                "DATA_MISSING_FOR_EOD_FINALIZATION",
            )
            return lifecycle

        final_bar = simulation_bars.iloc[-1]
        lifecycle["final_checked_price"] = self._as_float(final_bar["close"])
        lifecycle["final_checked_time"] = self._as_et_timestamp(final_bar["date"])
        lifecycle["force_close_time"] = force_close_time
        lifecycle["force_close_price"] = self._as_float(final_bar["close"])
        lifecycle["force_close_time_actual"] = self._as_et_timestamp(final_bar["date"])
        if after_eod and lifecycle["force_close_time_actual"] < force_close_time:
            lifecycle["simulation_notes"] = self._append_note(
                lifecycle["simulation_notes"],
                "EOD_EXIT_USED_LAST_AVAILABLE_BAR_BEFORE_CUTOFF",
            )

        if management["management_style"] == "FULL_EXIT_1_5R_SMALL_SIZE":
            return self._simulate_full_exit_from_bars(
                lifecycle=lifecycle,
                future_bars=simulation_bars,
                after_eod=after_eod,
                management=management,
                direction=direction,
                entry_price=entry_price,
                stop_price=stop_price,
                point_value=point_value,
                contracts=contracts,
                actual_risk_dollars=actual_risk_dollars,
            )

        if management["management_style"] != "SCALE_OUT_1_5R_2R_TRAIL":
            return lifecycle

        return self._simulate_scale_out_from_bars(
            lifecycle=lifecycle,
            future_bars=simulation_bars,
            after_eod=after_eod,
            management=management,
            direction=direction,
            entry_price=entry_price,
            stop_price=stop_price,
            point_value=point_value,
            actual_risk_dollars=actual_risk_dollars,
            risk_points=risk_points,
        )

    def _simulate_full_exit_from_bars(
        self,
        *,
        lifecycle: dict[str, Any],
        future_bars: pd.DataFrame,
        after_eod: bool,
        management: dict[str, Any],
        direction: str,
        entry_price: float,
        stop_price: float,
        point_value: float,
        contracts: int,
        actual_risk_dollars: float,
    ) -> dict[str, Any]:
        """Simulate small-size full exit at either stop or 1.5R target."""
        target_1_5r = float(management["target_1_5R"])
        for _, bar in future_bars.iterrows():
            bar_time = self._as_et_timestamp(bar["date"])
            stop_hit = self._touches_level(direction, bar, stop_price, "STOP")
            target_hit = self._touches_level(direction, bar, target_1_5r, "TARGET")
            if stop_hit and target_hit:
                lifecycle["simulation_notes"] = self._append_note(
                    lifecycle["simulation_notes"],
                    "AMBIGUOUS_SAME_BAR_SEQUENCE_ASSUMED_CONSERVATIVE",
                )
                return self._close_at_selected_stop(
                    lifecycle,
                    bar_time,
                    actual_risk_dollars,
                )
            if stop_hit:
                return self._close_at_selected_stop(
                    lifecycle,
                    bar_time,
                    actual_risk_dollars,
                )
            if target_hit:
                realized = contracts * (target_1_5r - entry_price) * point_value
                if direction == "SHORT":
                    realized = contracts * (entry_price - target_1_5r) * point_value
                lifecycle.update(
                    {
                        "target_1_5R_hit": True,
                        "target_1_5R_hit_time": bar_time,
                        "active_risk_release_time": bar_time,
                        "active_risk_release_reason": "CLOSED_TARGET_1_5R_FULL",
                        "trade_close_time_simulated": bar_time,
                        "trade_close_reason_simulated": "CLOSED_TARGET_1_5R_FULL",
                        "first_exit_event": "TARGET_1_5R",
                        "first_exit_event_time": bar_time,
                        "first_partial_pnl": realized,
                        "realized_pnl_simulated": realized,
                        "realized_pnl_simulated_closed_legs_only": realized,
                        "total_pnl_with_runner_marked_final": realized,
                        "total_min_locked_pnl_with_runner_hard_stop": realized,
                        "marked_pnl_at_final_check": 0.0,
                        "is_open_at_final_check": False,
                        "is_open_after_eod": False,
                        "unresolved_after_eod": False,
                        "final_trade_status": "CLOSED_TARGET_1_5R_FULL",
                        "final_trade_close_time": bar_time,
                        "final_trade_close_price": target_1_5r,
                        "final_realized_pnl_simulated": realized,
                        "final_marked_pnl_simulated": 0.0,
                        "final_total_pnl_simulated": realized,
                        "total_pnl_after_eod_force_close": realized,
                        "runner_status": "NO_RUNNER_SMALL_SIZE",
                    }
                )
                return lifecycle

        marked = self._marked_pnl_value(
            direction=direction,
            entry_price=entry_price,
            final_price=lifecycle["final_checked_price"],
            point_value=point_value,
            contracts=contracts,
        )
        if after_eod:
            return self._force_close_full_position(
                lifecycle,
                direction=direction,
                entry_price=entry_price,
                point_value=point_value,
                contracts=contracts,
                existing_realized_pnl=0.0,
                runner_contracts=0,
                force_reason="FORCED_EOD_EXIT",
            )

        lifecycle.update(
            {
                "trade_close_reason_simulated": "OPEN_UNRESOLVED_BEFORE_EOD",
                "realized_pnl_simulated": 0.0,
                "realized_pnl_simulated_closed_legs_only": 0.0,
                "marked_pnl_at_final_check": marked,
                "total_pnl_with_runner_marked_final": marked,
                "total_min_locked_pnl_with_runner_hard_stop": 0.0,
                "total_pnl_after_eod_force_close": None,
                "unresolved_before_eod": True,
                "unresolved_after_eod": False,
                "final_trade_status": "OPEN_BEFORE_EOD",
                "final_marked_pnl_simulated": marked,
                "is_open_at_final_check": True,
                "is_open_after_eod": False,
                "runner_status": "NO_RUNNER_SMALL_SIZE",
            }
        )
        return lifecycle

    def _simulate_scale_out_from_bars(
        self,
        *,
        lifecycle: dict[str, Any],
        future_bars: pd.DataFrame,
        after_eod: bool,
        management: dict[str, Any],
        direction: str,
        entry_price: float,
        stop_price: float,
        point_value: float,
        actual_risk_dollars: float,
        risk_points: float,
    ) -> dict[str, Any]:
        """Simulate partial exits and the official post-2R ATR runner."""
        target_1_5r = float(management["target_1_5R"])
        target_2r = float(management["target_2R"])
        runner_initial_protective_stop = float(management["runner_hard_stop"])
        runner_current_stop = runner_initial_protective_stop
        runner_previous_stop: float | None = None
        runner_trailing_updates = 0
        runner_max_favorable_r: float | None = None
        runner_atr_multiplier = float(
            self.config.futures_orb_runner_atr_multiplier
        )
        runner_min_locked_r = float(self.config.futures_orb_runner_min_locked_r)
        first_contracts = int(management["target_1_5R_contracts"])
        second_contracts = int(management["target_2R_contracts"])
        runner_contracts = int(management["runner_contracts"])
        first_partial_pnl = 0.0
        second_partial_pnl = 0.0
        runner_realized_pnl = 0.0
        state = "BEFORE_1_5R"

        for _, bar in future_bars.iterrows():
            bar_time = self._as_et_timestamp(bar["date"])
            if state == "BEFORE_1_5R":
                stop_hit = self._touches_level(direction, bar, stop_price, "STOP")
                target_1_5_hit = self._touches_level(
                    direction,
                    bar,
                    target_1_5r,
                    "TARGET",
                )
                if stop_hit and target_1_5_hit:
                    lifecycle["simulation_notes"] = self._append_note(
                        lifecycle["simulation_notes"],
                        "AMBIGUOUS_SAME_BAR_SEQUENCE_ASSUMED_CONSERVATIVE",
                    )
                    return self._close_at_selected_stop(
                        lifecycle,
                        bar_time,
                        actual_risk_dollars,
                    )
                if stop_hit:
                    return self._close_at_selected_stop(
                        lifecycle,
                        bar_time,
                        actual_risk_dollars,
                    )
                if target_1_5_hit:
                    first_partial_pnl = (
                        first_contracts * risk_points * 1.5 * point_value
                    )
                    lifecycle.update(
                        {
                            "target_1_5R_hit": True,
                            "target_1_5R_hit_time": bar_time,
                            "active_risk_release_time": bar_time,
                            "active_risk_release_reason": "CLOSED_BREAKEVEN_AFTER_1_5R",
                            "first_exit_event": "TARGET_1_5R",
                            "first_exit_event_time": bar_time,
                            "first_partial_pnl": first_partial_pnl,
                        }
                    )
                    state = "AFTER_1_5R"

            if state == "AFTER_1_5R":
                target_2_hit = self._touches_level(
                    direction,
                    bar,
                    target_2r,
                    "TARGET",
                )
                breakeven_hit = self._touches_level(
                    direction,
                    bar,
                    entry_price,
                    "STOP",
                )
                if target_2_hit and breakeven_hit:
                    lifecycle["simulation_notes"] = self._append_note(
                        lifecycle["simulation_notes"],
                        "AMBIGUOUS_SAME_BAR_SEQUENCE_ASSUMED_CONSERVATIVE",
                    )
                    lifecycle.update(
                        {
                            "breakeven_stop_hit": True,
                            "breakeven_stop_hit_time": bar_time,
                            "trade_close_time_simulated": bar_time,
                            "trade_close_reason_simulated": "CLOSED_BREAKEVEN_AFTER_1_5R",
                            "runner_status": "NOT_ACTIVE_BEFORE_2R",
                            "is_open_at_final_check": False,
                            "is_open_after_eod": False,
                            "unresolved_after_eod": False,
                            "final_trade_status": "CLOSED_BREAKEVEN_AFTER_1_5R",
                            "final_trade_close_time": bar_time,
                            "final_trade_close_price": entry_price,
                            "final_realized_pnl_simulated": first_partial_pnl,
                            "final_marked_pnl_simulated": 0.0,
                            "final_total_pnl_simulated": first_partial_pnl,
                        }
                    )
                    break
                if breakeven_hit:
                    lifecycle.update(
                        {
                            "breakeven_stop_hit": True,
                            "breakeven_stop_hit_time": bar_time,
                            "trade_close_time_simulated": bar_time,
                            "trade_close_reason_simulated": "CLOSED_BREAKEVEN_AFTER_1_5R",
                            "runner_status": "NOT_ACTIVE_BEFORE_2R",
                            "is_open_at_final_check": False,
                            "is_open_after_eod": False,
                            "unresolved_after_eod": False,
                            "final_trade_status": "CLOSED_BREAKEVEN_AFTER_1_5R",
                            "final_trade_close_time": bar_time,
                            "final_trade_close_price": entry_price,
                            "final_realized_pnl_simulated": first_partial_pnl,
                            "final_marked_pnl_simulated": 0.0,
                            "final_total_pnl_simulated": first_partial_pnl,
                        }
                    )
                    break
                if target_2_hit:
                    second_partial_pnl = (
                        second_contracts * risk_points * 2.0 * point_value
                    )
                    lifecycle.update(
                        {
                            "target_2R_hit": True,
                            "target_2R_hit_time": bar_time,
                            "second_partial_pnl": second_partial_pnl,
                            "runner_locked_min_pnl": (
                                runner_contracts
                                * risk_points
                                * runner_min_locked_r
                                * point_value
                            ),
                            "runner_trail_active": True,
                            "runner_trail_method": "ATR",
                            "runner_atr_period": int(
                                self.config.futures_orb_atr_period
                            ),
                            "runner_atr_multiplier": runner_atr_multiplier,
                            "runner_trail_activation_time": bar_time,
                            "runner_initial_protective_stop": (
                                runner_initial_protective_stop
                            ),
                            "runner_current_trailing_stop": (
                                runner_initial_protective_stop
                            ),
                            "runner_status": "OPEN_ATR_TRAIL",
                        }
                    )
                    state = "AFTER_2R"

            if state == "AFTER_2R":
                if direction == "LONG":
                    favorable_r = (
                        float(bar["high"]) - entry_price
                    ) / risk_points
                else:
                    favorable_r = (
                        entry_price - float(bar["low"])
                    ) / risk_points
                runner_max_favorable_r = max(
                    runner_max_favorable_r or favorable_r,
                    favorable_r,
                )

                atr_value = self._as_float(bar.get("atr"))
                if atr_value is not None and atr_value > 0:
                    previous_stop = runner_current_stop
                    _candidate_stop, runner_current_stop = (
                        ratchet_atr_trailing_stop(
                            direction=direction,
                            previous_stop=runner_current_stop,
                            minimum_protection_stop=(
                                runner_initial_protective_stop
                            ),
                            completed_bar_close=float(bar["close"]),
                            atr=atr_value,
                            atr_multiplier=runner_atr_multiplier,
                        )
                    )
                    runner_previous_stop = previous_stop
                    if abs(runner_current_stop - previous_stop) > 1e-12:
                        runner_trailing_updates += 1
                    lifecycle.update(
                        {
                            "runner_previous_trailing_stop": previous_stop,
                            "runner_current_trailing_stop": runner_current_stop,
                            "runner_trailing_stop_updates": (
                                runner_trailing_updates
                            ),
                            "runner_max_favorable_R_after_activation": (
                                runner_max_favorable_r
                            ),
                        }
                    )

                runner_stop_hit = self._touches_level(
                    direction,
                    bar,
                    runner_current_stop,
                    "STOP",
                )
                if runner_stop_hit:
                    lifecycle["simulation_notes"] = self._append_note(
                        lifecycle["simulation_notes"],
                        "ATR_TRAIL_UPDATED_THEN_STOP_TESTED_ON_SAME_COMPLETED_BAR_CONSERVATIVE",
                    )
                    runner_realized_pnl = self._marked_pnl_value(
                        direction=direction,
                        entry_price=entry_price,
                        final_price=runner_current_stop,
                        point_value=point_value,
                        contracts=runner_contracts,
                    ) or 0.0
                    lifecycle.update(
                        {
                            "runner_trailing_stop_hit": True,
                            "runner_trailing_stop_hit_time": bar_time,
                            "runner_trailing_stop_exit_price": (
                                runner_current_stop
                            ),
                            "trade_close_time_simulated": bar_time,
                            "trade_close_reason_simulated": "CLOSED_RUNNER_ATR_TRAIL",
                            "runner_realized_pnl": runner_realized_pnl,
                            "runner_status": "CLOSED_RUNNER_ATR_TRAIL",
                            "is_open_at_final_check": False,
                            "is_open_after_eod": False,
                            "unresolved_after_eod": False,
                            "final_trade_status": "CLOSED_RUNNER_ATR_TRAIL",
                            "final_trade_close_time": bar_time,
                            "final_trade_close_price": runner_current_stop,
                            "final_marked_pnl_simulated": 0.0,
                            "marked_pnl_at_final_check": 0.0,
                        }
                    )
                    break

        closed_legs = first_partial_pnl + second_partial_pnl
        runner_marked = 0.0
        if lifecycle["target_2R_hit"] and not lifecycle["runner_trailing_stop_hit"]:
            if after_eod:
                runner_eod = self._marked_pnl_value(
                    direction=direction,
                    entry_price=entry_price,
                    final_price=lifecycle["force_close_price"],
                    point_value=point_value,
                    contracts=runner_contracts,
                ) or 0.0
                lifecycle.update(
                    {
                        "forced_eod_exit": True,
                        "forced_eod_exit_time": lifecycle["force_close_time_actual"],
                        "force_close_reason": "FORCED_EOD_EXIT",
                        "trade_close_time_simulated": lifecycle["force_close_time_actual"],
                        "trade_close_reason_simulated": "FORCED_EOD_EXIT",
                        "runner_eod_exit_pnl": runner_eod,
                        "runner_realized_pnl": runner_eod,
                        "total_pnl_after_eod_force_close": closed_legs + runner_eod,
                        "runner_status": "FORCED_EOD_EXIT",
                        "final_trade_status": "FORCED_EOD_EXIT",
                        "final_trade_close_time": lifecycle["force_close_time_actual"],
                        "final_trade_close_price": lifecycle["force_close_price"],
                        "final_realized_pnl_simulated": closed_legs + runner_eod,
                        "final_marked_pnl_simulated": 0.0,
                        "final_total_pnl_simulated": closed_legs + runner_eod,
                        "is_open_at_final_check": False,
                        "is_open_after_eod": False,
                        "unresolved_after_eod": False,
                    }
                )
                runner_marked = runner_eod
                runner_realized_pnl = runner_eod
            else:
                runner_marked = self._marked_pnl_value(
                    direction=direction,
                    entry_price=entry_price,
                    final_price=lifecycle["final_checked_price"],
                    point_value=point_value,
                    contracts=runner_contracts,
                ) or 0.0
                lifecycle["trade_close_reason_simulated"] = (
                    "OPEN_RUNNER_ATR_TRAIL_AT_FINAL_CHECK"
                )
                lifecycle["runner_status"] = "OPEN_ATR_TRAIL"
                lifecycle["is_open_at_final_check"] = True
                lifecycle["unresolved_before_eod"] = True
                lifecycle["final_trade_status"] = "OPEN_BEFORE_EOD"
            lifecycle["runner_marked_pnl_at_final_check"] = runner_marked
            lifecycle["marked_pnl_at_final_check"] = runner_marked
        elif lifecycle["target_1_5R_hit"] and not lifecycle["trade_close_reason_simulated"]:
            marked_contracts = second_contracts + runner_contracts
            marked_remaining = self._marked_pnl_value(
                direction=direction,
                entry_price=entry_price,
                final_price=lifecycle["final_checked_price"],
                point_value=point_value,
                contracts=marked_contracts,
            )
            if after_eod:
                return self._force_close_full_position(
                    lifecycle,
                    direction=direction,
                    entry_price=entry_price,
                    point_value=point_value,
                    contracts=marked_contracts,
                    existing_realized_pnl=first_partial_pnl,
                    runner_contracts=runner_contracts,
                    force_reason="FORCED_EOD_EXIT",
                )
            lifecycle["marked_pnl_at_final_check"] = marked_remaining
            lifecycle["trade_close_reason_simulated"] = "OPEN_AFTER_1_5R_BEFORE_EOD"
            lifecycle["runner_status"] = "NOT_ACTIVE_BEFORE_2R"
            lifecycle["is_open_at_final_check"] = True
            lifecycle["unresolved_before_eod"] = True
            lifecycle["final_trade_status"] = "OPEN_BEFORE_EOD"
        elif not lifecycle["target_1_5R_hit"] and not lifecycle["selected_stop_hit"]:
            marked = self._marked_pnl_value(
                direction=direction,
                entry_price=entry_price,
                final_price=lifecycle["final_checked_price"],
                point_value=point_value,
                contracts=first_contracts + second_contracts + runner_contracts,
            )
            if after_eod:
                return self._force_close_full_position(
                    lifecycle,
                    direction=direction,
                    entry_price=entry_price,
                    point_value=point_value,
                    contracts=first_contracts + second_contracts + runner_contracts,
                    existing_realized_pnl=0.0,
                    runner_contracts=runner_contracts,
                    force_reason="FORCED_EOD_EXIT",
                )
            lifecycle.update(
                {
                    "trade_close_reason_simulated": "OPEN_UNRESOLVED_BEFORE_EOD",
                    "marked_pnl_at_final_check": marked,
                    "is_open_at_final_check": True,
                    "unresolved_before_eod": True,
                    "unresolved_after_eod": False,
                    "final_trade_status": "OPEN_BEFORE_EOD",
                    "runner_status": "NOT_ACTIVE_BEFORE_2R",
                }
            )

        total_realized = closed_legs + runner_realized_pnl
        total_marked = closed_legs + runner_realized_pnl
        if lifecycle["target_2R_hit"] and not lifecycle["runner_trailing_stop_hit"]:
            total_marked = closed_legs + runner_marked
        elif lifecycle["target_1_5R_hit"] and not lifecycle["trade_close_time_simulated"]:
            total_marked = first_partial_pnl + (
                lifecycle["marked_pnl_at_final_check"] or 0.0
            )
        min_locked = closed_legs + (lifecycle["runner_locked_min_pnl"] or 0.0)
        lifecycle.update(
            {
                "realized_pnl_simulated": total_realized,
                "realized_pnl_simulated_closed_legs_only": closed_legs,
                "runner_realized_pnl": runner_realized_pnl,
                "total_pnl_with_runner_marked_final": total_marked,
                "total_min_locked_pnl_with_runner_hard_stop": min_locked,
                "final_realized_pnl_simulated": total_realized,
                "final_marked_pnl_simulated": lifecycle["marked_pnl_at_final_check"],
                "final_total_pnl_simulated": total_marked,
                "total_pnl_after_eod_force_close": (
                    total_realized
                    if not lifecycle["forced_eod_exit"]
                    else lifecycle["total_pnl_after_eod_force_close"]
                ),
            }
        )
        return lifecycle

    def _force_close_full_position(
        self,
        lifecycle: dict[str, Any],
        *,
        direction: str,
        entry_price: float,
        point_value: float,
        contracts: int,
        existing_realized_pnl: float,
        runner_contracts: int,
        force_reason: str,
    ) -> dict[str, Any]:
        """Force-close remaining simulated contracts at the EOD close price."""
        force_price = lifecycle.get("force_close_price")
        force_time = lifecycle.get("force_close_time_actual")
        if force_price is None or force_time is None:
            lifecycle["simulation_notes"] = self._append_note(
                lifecycle["simulation_notes"],
                "DATA_MISSING_FOR_EOD_FINALIZATION",
            )
            lifecycle["final_notes"] = "DATA_MISSING_FOR_EOD_FINALIZATION"
            lifecycle["final_trade_status"] = "DATA_MISSING_FOR_EOD_FINALIZATION"
            lifecycle["unresolved_after_eod"] = True
            lifecycle["is_open_after_eod"] = True
            lifecycle["is_open_at_final_check"] = True
            return lifecycle

        eod_pnl = self._marked_pnl_value(
            direction=direction,
            entry_price=entry_price,
            final_price=float(force_price),
            point_value=point_value,
            contracts=contracts,
        ) or 0.0
        total_pnl = existing_realized_pnl + eod_pnl
        runner_eod_pnl = (
            self._marked_pnl_value(
                direction=direction,
                entry_price=entry_price,
                final_price=float(force_price),
                point_value=point_value,
                contracts=runner_contracts,
            )
            or 0.0
            if runner_contracts > 0
            else 0.0
        )
        lifecycle.update(
            {
                "forced_eod_exit": True,
                "forced_eod_exit_time": force_time,
                "force_close_reason": force_reason,
                "trade_close_time_simulated": force_time,
                "trade_close_reason_simulated": force_reason,
                "active_risk_release_time": (
                    lifecycle["active_risk_release_time"] or force_time
                ),
                "active_risk_release_reason": (
                    lifecycle["active_risk_release_reason"] or force_reason
                ),
                "realized_pnl_simulated": total_pnl,
                "realized_pnl_simulated_closed_legs_only": total_pnl,
                "marked_pnl_at_final_check": 0.0,
                "runner_eod_exit_pnl": runner_eod_pnl,
                "runner_realized_pnl": runner_eod_pnl,
                "runner_marked_pnl_at_final_check": None,
                "total_pnl_with_runner_marked_final": total_pnl,
                "total_min_locked_pnl_with_runner_hard_stop": total_pnl,
                "total_pnl_after_eod_force_close": total_pnl,
                "unresolved_before_eod": False,
                "unresolved_after_eod": False,
                "final_trade_status": force_reason,
                "final_trade_close_time": force_time,
                "final_trade_close_price": force_price,
                "final_realized_pnl_simulated": total_pnl,
                "final_marked_pnl_simulated": 0.0,
                "final_total_pnl_simulated": total_pnl,
                "is_open_at_final_check": False,
                "is_open_after_eod": False,
                "final_notes": "Forced EOD simulated exit; no order was placed.",
            }
        )
        if runner_contracts > 0:
            lifecycle["runner_status"] = "FORCED_EOD_EXIT"
        else:
            lifecycle["runner_status"] = "NO_RUNNER_SMALL_SIZE"
        return lifecycle

    def _simulate_management_from_outcome(
        self,
        *,
        outcome: dict[str, Any],
        stop_model: str | None,
        management: dict[str, Any],
        direction: str,
        entry_price: float,
        point_value: float,
        contracts: int,
        actual_risk_dollars: float,
        risk_points: float,
        detection_time: pd.Timestamp,
        signal_time: pd.Timestamp | None,
    ) -> dict[str, Any]:
        """Fallback simulation from the coarser ORB outcome summary CSV."""
        lifecycle = self._empty_lifecycle()
        fields = OUTCOME_FIELDS_BY_STOP_MODEL.get(stop_model or "", {})
        first_outcome = self._status(outcome.get(fields.get("first_outcome", "")))
        first_time = self._as_et_timestamp_or_none(outcome.get(fields.get("first_time", "")))
        stop_status = self._selected_stop_status_from_outcome(outcome, stop_model)
        selected_stop_time = self._selected_stop_time_from_outcome(
            outcome=outcome,
            stop_model=stop_model,
            first_outcome=first_outcome,
            first_time=first_time,
        )
        target_1_5_status = self._status(outcome.get(fields.get("target_1_5R", "")))
        target_2r_status = self._status(outcome.get(fields.get("target_2R", "")))
        final_time = self._as_et_timestamp_or_none(outcome.get("final_time_checked"))
        final_price = self._as_float(outcome.get("final_price_checked"))
        lifecycle["final_checked_time"] = final_time
        lifecycle["final_checked_price"] = final_price
        force_close_time = self._force_close_timestamp(signal_time or detection_time)
        lifecycle["force_close_time"] = force_close_time
        after_eod = (
            bool(self.config.enable_futures_orb_full_day_management)
            and detection_time >= force_close_time
        )
        lifecycle["marked_pnl_at_final_check"] = self._marked_pnl_value(
            direction=direction,
            entry_price=entry_price,
            final_price=final_price,
            point_value=point_value,
            contracts=contracts,
        )

        if first_outcome == "AMBIGUOUS":
            lifecycle["simulation_notes"] = self._append_note(
                lifecycle["simulation_notes"],
                "AMBIGUOUS_SAME_BAR_SEQUENCE_ASSUMED_CONSERVATIVE",
            )
            return self._close_at_selected_stop(
                lifecycle,
                first_time,
                actual_risk_dollars,
                time_unknown=first_time is None,
            )

        if first_outcome == "STOP_HIT":
            return self._close_at_selected_stop(
                lifecycle,
                selected_stop_time,
                actual_risk_dollars,
                time_unknown=selected_stop_time is None,
            )

        target_1_5_time_is_known = (
            target_1_5_status == "HIT"
            and first_time is not None
            and first_outcome in {"TARGET_1_5R_HIT", "TARGET_2R_HIT"}
        )
        if target_1_5_time_is_known:
            if management["management_style"] == "FULL_EXIT_1_5R_SMALL_SIZE":
                realized = actual_risk_dollars * 1.5
                lifecycle.update(
                    {
                        "target_1_5R_hit": True,
                        "target_1_5R_hit_time": first_time,
                        "active_risk_release_time": first_time,
                        "active_risk_release_reason": "CLOSED_TARGET_1_5R_FULL",
                        "trade_close_time_simulated": first_time,
                        "trade_close_reason_simulated": "CLOSED_TARGET_1_5R_FULL",
                        "first_exit_event": "TARGET_1_5R",
                        "first_exit_event_time": first_time,
                        "first_partial_pnl": realized,
                        "realized_pnl_simulated": realized,
                        "realized_pnl_simulated_closed_legs_only": realized,
                        "total_pnl_with_runner_marked_final": realized,
                        "total_min_locked_pnl_with_runner_hard_stop": realized,
                        "total_pnl_after_eod_force_close": realized,
                        "runner_status": "NO_RUNNER_SMALL_SIZE",
                        "is_open_after_eod": False,
                        "unresolved_after_eod": False,
                        "final_trade_status": "CLOSED_TARGET_1_5R_FULL",
                        "final_trade_close_time": first_time,
                        "final_trade_close_price": None,
                        "final_realized_pnl_simulated": realized,
                        "final_marked_pnl_simulated": 0.0,
                        "final_total_pnl_simulated": realized,
                        "is_open_at_final_check": False,
                    }
                )
                return lifecycle

            first_contracts = int(management["target_1_5R_contracts"])
            second_contracts = int(management["target_2R_contracts"])
            runner_contracts = int(management["runner_contracts"])
            first_partial = first_contracts * risk_points * 1.5 * point_value
            lifecycle.update(
                {
                    "target_1_5R_hit": True,
                    "target_1_5R_hit_time": first_time,
                    "active_risk_release_time": first_time,
                    "active_risk_release_reason": "CLOSED_BREAKEVEN_AFTER_1_5R",
                    "first_exit_event": "TARGET_1_5R",
                    "first_exit_event_time": first_time,
                    "first_partial_pnl": first_partial,
                    "realized_pnl_simulated_closed_legs_only": first_partial,
                    "realized_pnl_simulated": first_partial,
                    "runner_status": "NOT_ACTIVE_BEFORE_2R",
                    "is_open_at_final_check": True,
                }
            )
            if first_outcome == "TARGET_2R_HIT" and target_2r_status == "HIT":
                second_partial = second_contracts * risk_points * 2.0 * point_value
                runner_locked = (
                    runner_contracts
                    * risk_points
                    * float(self.config.futures_orb_runner_min_locked_r)
                    * point_value
                )
                runner_marked = self._marked_pnl_value(
                    direction=direction,
                    entry_price=entry_price,
                    final_price=final_price,
                    point_value=point_value,
                    contracts=runner_contracts,
                ) or 0.0
                lifecycle.update(
                    {
                        "target_2R_hit": True,
                        "target_2R_hit_time": first_time,
                        "second_partial_pnl": second_partial,
                        "runner_locked_min_pnl": runner_locked,
                        "runner_trail_active": True,
                        "runner_trail_method": "ATR",
                        "runner_atr_period": int(
                            self.config.futures_orb_atr_period
                        ),
                        "runner_atr_multiplier": float(
                            self.config.futures_orb_runner_atr_multiplier
                        ),
                        "runner_trail_activation_time": first_time,
                        "runner_initial_protective_stop": management[
                            "runner_hard_stop"
                        ],
                        "runner_current_trailing_stop": management[
                            "runner_hard_stop"
                        ],
                        "runner_marked_pnl_at_final_check": runner_marked,
                        "marked_pnl_at_final_check": runner_marked,
                        "realized_pnl_simulated_closed_legs_only": (
                            first_partial + second_partial
                        ),
                        "realized_pnl_simulated": first_partial + second_partial,
                        "total_pnl_with_runner_marked_final": (
                            first_partial + second_partial + runner_marked
                        ),
                        "total_min_locked_pnl_with_runner_hard_stop": (
                            first_partial + second_partial + runner_locked
                        ),
                        "trade_close_reason_simulated": (
                            "OPEN_RUNNER_ATR_TRAIL_AT_FINAL_CHECK"
                        ),
                        "runner_status": "OPEN_ATR_TRAIL",
                        "final_trade_status": "OPEN_BEFORE_EOD",
                        "final_marked_pnl_simulated": runner_marked,
                        "final_total_pnl_simulated": (
                            first_partial + second_partial + runner_marked
                        ),
                    }
                )
                if after_eod:
                    lifecycle["simulation_notes"] = self._append_note(
                        lifecycle["simulation_notes"],
                        "DATA_MISSING_FOR_EOD_FINALIZATION",
                    )
                    lifecycle.update(
                        {
                            "trade_close_reason_simulated": (
                                "DATA_MISSING_FOR_EOD_FINALIZATION"
                            ),
                            "final_trade_status": (
                                "DATA_MISSING_FOR_EOD_FINALIZATION"
                            ),
                            "final_notes": (
                                "No completed two-minute management bars were "
                                "available to finalize the official ATR runner."
                            ),
                            "unresolved_after_eod": True,
                            "is_open_after_eod": True,
                            "is_open_at_final_check": True,
                        }
                    )
            else:
                if target_2r_status == "HIT":
                    lifecycle["simulation_notes"] = self._append_note(
                        lifecycle["simulation_notes"],
                        "INSUFFICIENT_EVENT_TIMESTAMPS_FOR_SIMULATION",
                    )
                lifecycle["total_pnl_with_runner_marked_final"] = first_partial + (
                    lifecycle["marked_pnl_at_final_check"] or 0.0
                )
                lifecycle["total_min_locked_pnl_with_runner_hard_stop"] = first_partial
                lifecycle["trade_close_reason_simulated"] = (
                    "OPEN_AFTER_1_5R_AT_FINAL_CHECK"
                )
            return lifecycle

        if stop_status == "HIT":
            if management["management_style"] == "FULL_EXIT_1_5R_SMALL_SIZE":
                if first_outcome == "TARGET_1R_HIT":
                    lifecycle["simulation_notes"] = self._append_note(
                        lifecycle["simulation_notes"],
                        "SMALL_SIZE_1R_IGNORED_FOR_EXIT",
                    )
                return self._close_at_selected_stop(
                    lifecycle,
                    selected_stop_time,
                    actual_risk_dollars,
                    time_unknown=selected_stop_time is None,
                )

            if target_1_5_status != "HIT":
                return self._close_at_selected_stop(
                    lifecycle,
                    selected_stop_time,
                    actual_risk_dollars,
                    time_unknown=selected_stop_time is None,
                )

        if stop_status == "HIT" or target_1_5_status == "HIT":
            lifecycle["simulation_notes"] = self._append_note(
                lifecycle["simulation_notes"],
                "INSUFFICIENT_EVENT_TIMESTAMPS_FOR_SIMULATION",
            )
        if after_eod:
            lifecycle["simulation_notes"] = self._append_note(
                lifecycle["simulation_notes"],
                "DATA_MISSING_FOR_EOD_FINALIZATION",
            )
            lifecycle.update(
                {
                    "trade_close_reason_simulated": "DATA_MISSING_FOR_EOD_FINALIZATION",
                    "final_trade_status": "DATA_MISSING_FOR_EOD_FINALIZATION",
                    "final_notes": "No full-day management bars were available for EOD finalization.",
                    "unresolved_after_eod": True,
                    "is_open_after_eod": True,
                    "is_open_at_final_check": True,
                }
            )
            return lifecycle
        lifecycle.update(
            {
                "trade_close_reason_simulated": "OPEN_UNRESOLVED_BEFORE_EOD",
                "realized_pnl_simulated": 0.0,
                "realized_pnl_simulated_closed_legs_only": 0.0,
                "total_pnl_with_runner_marked_final": lifecycle[
                    "marked_pnl_at_final_check"
                ],
                "total_min_locked_pnl_with_runner_hard_stop": 0.0,
                "unresolved_before_eod": True,
                "unresolved_after_eod": False,
                "final_trade_status": "OPEN_BEFORE_EOD",
                "final_marked_pnl_simulated": lifecycle["marked_pnl_at_final_check"],
                "is_open_at_final_check": True,
            }
        )
        return lifecycle

    def _close_at_selected_stop(
        self,
        lifecycle: dict[str, Any],
        event_time: pd.Timestamp | None,
        actual_risk_dollars: float,
        *,
        time_unknown: bool = False,
    ) -> dict[str, Any]:
        """Apply a conservative full-position stop outcome."""
        if event_time is None or time_unknown:
            lifecycle["simulation_notes"] = self._append_note(
                lifecycle["simulation_notes"],
                "SELECTED_STOP_HIT_BUT_TIMESTAMP_MISSING",
            )
            lifecycle["simulation_notes"] = self._append_note(
                lifecycle["simulation_notes"],
                "RISK_RELEASE_TIME_UNKNOWN_NOT_USED_FOR_EARLY_RELEASE",
            )
        selected_stop_time = "UNKNOWN_STOP_TIME" if event_time is None or time_unknown else event_time
        lifecycle.update(
            {
                "selected_stop_hit": True,
                "selected_stop_hit_time": selected_stop_time,
                "active_risk_release_time": None if time_unknown else event_time,
                "active_risk_release_reason": "STOP_HIT",
                "trade_close_time_simulated": selected_stop_time,
                "trade_close_reason_simulated": (
                    "CLOSED_STOP_TIME_UNKNOWN" if time_unknown else "CLOSED_STOP"
                ),
                "first_exit_event": "SELECTED_STOP",
                "first_exit_event_time": selected_stop_time,
                "realized_pnl_simulated": -actual_risk_dollars,
                "realized_pnl_simulated_closed_legs_only": -actual_risk_dollars,
                "total_pnl_with_runner_marked_final": -actual_risk_dollars,
                "total_min_locked_pnl_with_runner_hard_stop": -actual_risk_dollars,
                "marked_pnl_at_final_check": 0.0,
                "runner_status": "NO_RUNNER_STOPPED",
                "is_open_at_final_check": False,
                "is_open_after_eod": False,
                "unresolved_after_eod": False,
                "final_trade_status": (
                    "CLOSED_STOP_TIME_UNKNOWN" if time_unknown else "CLOSED_STOP"
                ),
                "final_trade_close_time": selected_stop_time,
                "final_trade_close_price": None,
                "final_realized_pnl_simulated": -actual_risk_dollars,
                "final_marked_pnl_simulated": 0.0,
                "final_total_pnl_simulated": -actual_risk_dollars,
                "total_pnl_after_eod_force_close": -actual_risk_dollars,
            }
        )
        return lifecycle

    @staticmethod
    def _empty_lifecycle() -> dict[str, Any]:
        """Return all simulation/reporting fields with safe defaults."""
        return {
            "active_risk_release_time": None,
            "active_risk_release_reason": "",
            "trade_close_time_simulated": None,
            "trade_close_reason_simulated": "",
            "realized_pnl_simulated": None,
            "marked_pnl_at_final_check": None,
            "is_open_at_final_check": False,
            "target_1_5R_hit": False,
            "target_2R_hit": False,
            "selected_stop_hit": False,
            "breakeven_stop_hit": False,
            "runner_hard_stop_hit": False,
            "runner_trail_active": False,
            "runner_trail_method": "",
            "runner_atr_period": None,
            "runner_atr_multiplier": None,
            "runner_trail_activation_time": None,
            "runner_initial_protective_stop": None,
            "runner_current_trailing_stop": None,
            "runner_previous_trailing_stop": None,
            "runner_trailing_stop_hit": False,
            "runner_trailing_stop_hit_time": None,
            "runner_trailing_stop_exit_price": None,
            "runner_trailing_stop_updates": 0,
            "runner_max_favorable_R_after_activation": None,
            "target_1_5R_hit_time": None,
            "target_2R_hit_time": None,
            "selected_stop_hit_time": None,
            "breakeven_stop_hit_time": None,
            "runner_hard_stop_hit_time": None,
            "first_exit_event": "",
            "first_exit_event_time": None,
            "final_checked_price": None,
            "final_checked_time": None,
            "first_partial_pnl": 0.0,
            "second_partial_pnl": 0.0,
            "runner_realized_pnl": 0.0,
            "runner_marked_pnl_at_final_check": None,
            "runner_locked_min_pnl": 0.0,
            "runner_eod_exit_pnl": 0.0,
            "realized_pnl_simulated_closed_legs_only": None,
            "total_pnl_with_runner_marked_final": None,
            "total_min_locked_pnl_with_runner_hard_stop": None,
            "total_pnl_after_eod_force_close": None,
            "force_close_time": None,
            "force_close_price": None,
            "force_close_time_actual": None,
            "force_close_reason": "",
            "unresolved_before_eod": False,
            "unresolved_after_eod": False,
            "final_trade_status": "",
            "final_trade_close_time": None,
            "final_trade_close_price": None,
            "final_realized_pnl_simulated": None,
            "final_marked_pnl_simulated": None,
            "final_total_pnl_simulated": None,
            "forced_eod_exit": False,
            "forced_eod_exit_time": None,
            "is_open_after_eod": False,
            "final_notes": "",
            "runner_status": "",
            "simulation_notes": "",
        }

    def _release_active_risk(
        self,
        active_trades: list[dict[str, Any]],
        as_of: pd.Timestamp,
    ) -> None:
        """Release active risk for any simulated trade event up to ``as_of``."""
        for trade in sorted(
            active_trades,
            key=lambda value: (
                value["release_time"] is None,
                value["release_time"] or self._max_timestamp(),
            ),
        ):
            release_time = trade.get("release_time")
            if release_time is None or release_time > as_of:
                continue
            if float(trade.get("active_risk", 0.0)) <= 0:
                continue
            trade["active_risk"] = 0.0
            row = trade["row"]
            release_text = self._timestamp_text(release_time)
            row["active_risk_released_time"] = release_text
            row["active_risk_released_time_et"] = release_text
            row["active_risk_release_reason"] = trade.get("release_reason", "")
            row["active_risk_after_release"] = self._round(
                self._active_open_risk(active_trades)
            )
            print(
                "Released ORB paper active risk for "
                f"{row['symbol']} at {row['active_risk_released_time_et']} "
                f"({row['active_risk_release_reason']})."
            )

    @staticmethod
    def _active_open_risk(active_trades: list[dict[str, Any]]) -> float:
        """Return current dynamic open risk from still-active paper trades."""
        return sum(float(trade.get("active_risk", 0.0)) for trade in active_trades)

    def _management_values(
        self,
        *,
        direction: str,
        entry_price: float | None,
        risk_points: float | None,
        contracts: int,
        trade_allowed: bool,
    ) -> dict[str, Any]:
        """Calculate full-exit or staged-exit management values."""
        empty = {
            "management_style": "N/A",
            "target_1_5R": None,
            "target_2R": None,
            "full_exit_target_R": None,
            "full_exit_target_price": None,
            "target_1_5R_contracts": 0,
            "target_2R_contracts": 0,
            "runner_contracts": 0,
            "stop_after_1_5R": None,
            "stop_after_2R": None,
            "runner_hard_stop": None,
        }
        if not trade_allowed or entry_price is None or risk_points is None:
            return empty

        target_1_5r = self._price_at_r(direction, entry_price, risk_points, 1.5)
        target_2r = self._price_at_r(direction, entry_price, risk_points, 2.0)
        small_threshold = int(self.config.futures_orb_paper_small_size_contract_threshold)
        if contracts < small_threshold:
            return {
                **empty,
                "management_style": "FULL_EXIT_1_5R_SMALL_SIZE",
                "target_1_5R": target_1_5r,
                "target_2R": target_2r,
                "full_exit_target_R": float(
                    self.config.futures_orb_paper_exit_full_target_r_when_small_size
                ),
                "full_exit_target_price": target_1_5r,
                "target_1_5R_contracts": contracts,
            }

        allocation = self._scale_out_allocation(contracts)
        stop_after_2r = self._price_at_r(
            direction,
            entry_price,
            risk_points,
            float(self.config.futures_orb_paper_stop_after_second_partial_r),
        )
        runner_hard_stop = self._price_at_r(
            direction,
            entry_price,
            risk_points,
            float(self.config.futures_orb_runner_min_locked_r),
        )
        return {
            **empty,
            "management_style": "SCALE_OUT_1_5R_2R_TRAIL",
            "target_1_5R": target_1_5r,
            "target_2R": target_2r,
            "target_1_5R_contracts": allocation["target_1_5R_contracts"],
            "target_2R_contracts": allocation["target_2R_contracts"],
            "runner_contracts": allocation["runner_contracts"],
            "stop_after_1_5R": entry_price,
            "stop_after_2R": stop_after_2r,
            "runner_hard_stop": runner_hard_stop,
        }

    def _management_rows(self, plan: dict[str, Any]) -> list[dict[str, Any]]:
        """Create optional leg-level rows for a planned ORB paper trade."""
        if plan["paper_order_status"] != "PLANNED_ONLY":
            return []
        base = {
            "paper_plan_id": plan["paper_plan_id"],
            "date": plan["date"],
            "symbol": plan["symbol"],
            "local_symbol": plan["local_symbol"],
            "contract_month": plan["contract_month"],
            "direction": plan["direction"],
            "chronological_rank": plan["chronological_rank"],
            "full_day_management_enabled": plan["full_day_management_enabled"],
            "force_close_time_et": plan["force_close_time_et"],
            "orb_quality_score": plan.get("orb_quality_score"),
            "orb_quality_bucket": plan.get("orb_quality_bucket"),
            "runner_trail_method": plan.get("runner_trail_method"),
            "runner_current_trailing_stop": plan.get(
                "runner_current_trailing_stop"
            ),
            "runner_trailing_stop_hit": plan.get("runner_trailing_stop_hit"),
            "runner_trailing_stop_hit_time_et": plan.get(
                "runner_trailing_stop_hit_time_et"
            ),
        }
        if plan["management_style"] == "FULL_EXIT_1_5R_SMALL_SIZE":
            filled = plan["trade_close_reason_simulated"] == "CLOSED_TARGET_1_5R_FULL"
            stopped = plan["trade_close_reason_simulated"] in {
                "CLOSED_STOP",
                "CLOSED_STOP_TIME_UNKNOWN",
            }
            forced = bool(plan.get("forced_eod_exit"))
            fill_time = (
                plan["trade_close_time_simulated_et"]
                if filled or stopped or forced
                else None
            )
            leg_status = (
                "FILLED"
                if filled
                else "STOPPED"
                if stopped
                else "FORCED_EOD_EXIT"
                if forced
                else "OPEN_UNRESOLVED"
            )
            missing_time_note = (
                " Selected stop was hit but the exact stop timestamp was missing."
                if plan.get("selected_stop_hit_time_et") == "UNKNOWN_STOP_TIME"
                else ""
            )
            return [
                {
                    **base,
                    "leg_number": 1,
                    "leg_type": "FULL_EXIT_1_5R",
                    "contracts": plan["contracts"],
                    "target_R": 1.5,
                    "target_price": plan["full_exit_target_price"],
                    "simulated_leg_fill_time": fill_time,
                    "simulated_leg_fill_time_et": fill_time,
                    "simulated_leg_status": leg_status,
                    "simulated_leg_pnl": (
                        plan["realized_pnl_simulated_closed_legs_only"]
                        if filled or stopped or forced
                        else 0.0
                    ),
                    "stop_action_after_fill": "NONE",
                    "new_stop_price_after_fill": None,
                    "active_risk_before_leg": plan["actual_risk_dollars"],
                    "active_risk_after_leg": 0.0 if filled or stopped or forced else plan["actual_risk_dollars"],
                    "simulated_stop_after_leg": None,
                    "leg_fill_time_et": fill_time,
                    "leg_exit_reason": plan["trade_close_reason_simulated"],
                    "leg_exit_price": plan["final_trade_close_price"],
                    "leg_pnl": (
                        plan["realized_pnl_simulated_closed_legs_only"]
                        if filled or stopped or forced
                        else 0.0
                    ),
                    "leg_status": leg_status,
                    "forced_eod_exit": forced,
                    "notes": (
                        "Small-size ORB plan exits the full paper position at "
                        f"1.5R or selected stop.{missing_time_note}"
                    ),
                }
            ]

        first_filled = bool(plan["target_1_5R_hit"])
        second_filled = bool(plan["target_2R_hit"])
        runner_hit = bool(plan["runner_trailing_stop_hit"])
        forced = bool(plan.get("forced_eod_exit"))
        force_close_time = plan.get("forced_eod_exit_time_et") or plan.get(
            "force_close_time_actual_et"
        )
        force_close_price = self._as_float(plan.get("force_close_price"))
        entry_price = self._as_float(plan.get("entry_price"))
        point_value = self._as_float(plan.get("point_value"))
        first_contracts = int(plan["target_1_5R_contracts"] or 0)
        second_contracts = int(plan["target_2R_contracts"] or 0)
        runner_contracts = int(plan["runner_contracts"] or 0)

        def forced_leg_pnl(contracts: int) -> float:
            pnl = self._marked_pnl_value(
                direction=plan["direction"],
                entry_price=entry_price,
                final_price=force_close_price,
                point_value=point_value,
                contracts=contracts,
            )
            return self._round_optional(pnl) or 0.0

        first_forced = bool(forced and not first_filled and first_contracts > 0)
        second_forced = bool(forced and not second_filled and second_contracts > 0)
        runner_forced = bool(forced and not runner_hit and runner_contracts > 0)
        first_time = plan["target_1_5R_hit_time_et"] if first_filled else force_close_time if first_forced else None
        second_time = plan["target_2R_hit_time_et"] if second_filled else force_close_time if second_forced else None
        runner_time = (
            plan["runner_trailing_stop_hit_time_et"]
            if runner_hit
            else force_close_time
            if runner_forced
            else None
        )
        first_status = (
            "FILLED"
            if first_filled
            else "FORCED_EOD_EXIT"
            if first_forced
            else "PENDING_OR_STOPPED"
        )
        second_status = (
            "FILLED"
            if second_filled
            else "FORCED_EOD_EXIT"
            if second_forced
            else "PENDING_OR_NOT_ACTIVE"
        )
        runner_status = (
            "FILLED_ATR_TRAIL"
            if runner_hit
            else "FORCED_EOD_EXIT"
            if runner_forced
            else "OPEN_ATR_TRAIL"
            if second_filled
            else "NOT_ACTIVE"
        )
        first_pnl = (
            plan["first_partial_pnl"]
            if first_filled
            else forced_leg_pnl(first_contracts)
            if first_forced
            else 0.0
        )
        second_pnl = (
            plan["second_partial_pnl"]
            if second_filled
            else forced_leg_pnl(second_contracts)
            if second_forced
            else 0.0
        )
        runner_pnl = (
            plan["runner_realized_pnl"]
            if runner_hit
            else forced_leg_pnl(runner_contracts)
            if runner_forced
            else 0.0
        )
        return [
            {
                **base,
                "leg_number": 1,
                "leg_type": "PARTIAL_EXIT_1_5R",
                "contracts": first_contracts,
                "target_R": 1.5,
                "target_price": plan["target_1_5R"],
                "simulated_leg_fill_time": first_time,
                "simulated_leg_fill_time_et": first_time,
                "simulated_leg_status": first_status,
                "simulated_leg_pnl": first_pnl,
                "stop_action_after_fill": "MOVE_STOP_TO_BREAKEVEN" if first_filled else "NONE",
                "new_stop_price_after_fill": plan["stop_after_1_5R"] if first_filled else None,
                "active_risk_before_leg": plan["actual_risk_dollars"],
                "active_risk_after_leg": 0.0 if first_filled or first_forced else plan["actual_risk_dollars"],
                "simulated_stop_after_leg": plan["stop_after_1_5R"] if first_filled else None,
                "leg_fill_time_et": first_time,
                "leg_exit_reason": (
                    "TARGET_1_5R"
                    if first_filled
                    else "FORCED_EOD_EXIT"
                    if first_forced
                    else ""
                ),
                "leg_exit_price": (
                    plan["target_1_5R"]
                    if first_filled
                    else force_close_price
                    if first_forced
                    else None
                ),
                "leg_pnl": first_pnl,
                "leg_status": first_status,
                "forced_eod_exit": first_forced,
                "notes": "First partial; remaining paper stop moves to breakeven.",
            },
            {
                **base,
                "leg_number": 2,
                "leg_type": "PARTIAL_EXIT_2R",
                "contracts": second_contracts,
                "target_R": 2.0,
                "target_price": plan["target_2R"],
                "simulated_leg_fill_time": second_time,
                "simulated_leg_fill_time_et": second_time,
                "simulated_leg_status": second_status,
                "simulated_leg_pnl": second_pnl,
                "stop_action_after_fill": (
                    "ACTIVATE_1_0_ATR_TRAIL" if second_filled else "NONE"
                ),
                "new_stop_price_after_fill": (
                    plan["runner_initial_protective_stop"]
                    if second_filled
                    else None
                ),
                "active_risk_before_leg": 0.0 if first_filled else plan["actual_risk_dollars"],
                "active_risk_after_leg": 0.0 if first_filled or second_forced else plan["actual_risk_dollars"],
                "simulated_stop_after_leg": (
                    plan["runner_initial_protective_stop"]
                    if second_filled
                    else None
                ),
                "leg_fill_time_et": second_time,
                "leg_exit_reason": (
                    "TARGET_2R"
                    if second_filled
                    else "FORCED_EOD_EXIT"
                    if second_forced
                    else ""
                ),
                "leg_exit_price": (
                    plan["target_2R"]
                    if second_filled
                    else force_close_price
                    if second_forced
                    else None
                ),
                "leg_pnl": second_pnl,
                "leg_status": second_status,
                "forced_eod_exit": second_forced,
                "notes": (
                    "Second partial; the official runner activates its 1.0 ATR "
                    "trail with at least +1.5R protection."
                ),
            },
            {
                **base,
                "leg_number": 3,
                "leg_type": "RUNNER_ATR_TRAIL",
                "contracts": runner_contracts,
                "target_R": None,
                "target_price": None,
                "simulated_leg_fill_time": runner_time,
                "simulated_leg_fill_time_et": runner_time,
                "simulated_leg_status": runner_status,
                "simulated_leg_pnl": runner_pnl,
                "stop_action_after_fill": (
                    "MANAGE_WITH_1_0_ATR_TRAIL" if second_filled else "NONE"
                ),
                "new_stop_price_after_fill": (
                    plan["runner_current_trailing_stop"]
                    if second_filled
                    else None
                ),
                "active_risk_before_leg": 0.0,
                "active_risk_after_leg": 0.0,
                "simulated_stop_after_leg": (
                    plan["runner_current_trailing_stop"]
                    if second_filled
                    else None
                ),
                "leg_fill_time_et": runner_time,
                "leg_exit_reason": (
                    "RUNNER_ATR_TRAIL"
                    if runner_hit
                    else "FORCED_EOD_EXIT"
                    if runner_forced
                    else ""
                ),
                "leg_exit_price": (
                    plan["runner_trailing_stop_exit_price"]
                    if runner_hit
                    else force_close_price
                    if runner_forced
                    else None
                ),
                "leg_pnl": runner_pnl,
                "leg_status": runner_status,
                "forced_eod_exit": runner_forced,
                "notes": (
                    "Official runner uses a ratcheting 1.0 ATR stop after 2R; "
                    "actual IBKR order placement remains disabled."
                ),
            },
        ]

    def _prepare_signals(self, signals: pd.DataFrame) -> pd.DataFrame:
        """Normalize signal rows for deterministic priority-ladder selection."""
        if signals.empty:
            return pd.DataFrame(columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS)
        dataframe = signals.copy()
        dataframe["symbol"] = dataframe["symbol"].astype(str).str.strip().str.upper()
        dataframe["orb_window_minutes"] = pd.to_numeric(
            dataframe["orb_window_minutes"],
            errors="coerce",
        )
        dataframe = dataframe.dropna(subset=["symbol", "orb_window_minutes", "signal_id"])
        dataframe["orb_window_minutes"] = dataframe["orb_window_minutes"].astype(int)
        dataframe["breakout_sort_time"] = dataframe["breakout_candle_time"].map(
            self._timestamp_sort_value
        )
        dataframe = dataframe.sort_values(
            ["symbol", "orb_window_minutes", "breakout_sort_time", "signal_id"]
        )
        return dataframe.drop_duplicates(subset=["signal_id"], keep="first")

    def _load_persisted_execution_sizing(
        self,
        output_dir: Path,
        date_text: str,
    ) -> dict[str, dict[str, Any]]:
        """Reuse the original broker sizing snapshot for existing official trades."""
        state_path = output_dir / f"futures_orb_execution_state_{date_text}.json"
        if not state_path.exists():
            return {}
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.logger.warning(
                "Could not reuse persisted Futures ORB execution sizing: %s",
                exc,
            )
            return {}
        rows: dict[str, dict[str, Any]] = {}
        for state_trade_id, trade in (state.get("trades", {}) or {}).items():
            trade_id = str(trade.get("trade_id") or state_trade_id or "").strip()
            timestamp = str(
                trade.get("account_value_timestamp")
                or trade.get("account_refresh_time")
                or ""
            ).strip()
            required_positive = (
                self._as_float(trade.get("account_net_liquidation_at_sizing")),
                self._as_float(trade.get("calculated_trade_risk_budget")),
                self._as_float(trade.get("calculated_max_open_risk_budget")),
                self._as_float(trade.get("risk_dollars_per_contract")),
            )
            contracts = self._as_float(trade.get("contracts_requested"))
            actual_risk = self._as_float(trade.get("actual_initial_risk"))
            valid_snapshot = (
                bool(trade_id)
                and bool(timestamp)
                and all(value is not None and value > 0 for value in required_positive)
                and contracts is not None
                and contracts >= 0
                and actual_risk is not None
                and actual_risk >= 0
            )
            if valid_snapshot:
                rows[trade_id] = trade
        return rows

    def _select_priority_signal(self, symbol_signals: pd.DataFrame) -> dict[str, Any] | None:
        """Apply the 15/20/25 ORB priority ladder for one symbol."""
        return select_priority_orb_signal(
            symbol_signals,
            use_priority_ladder=self.config.futures_orb_paper_use_priority_ladder,
        )

    def _scale_out_allocation(self, contracts: int) -> dict[str, int]:
        """Allocate contracts across 1.5R, 2R, and runner legs."""
        runner_contracts = max(1, math.floor(contracts / 3))
        target_2r_contracts = max(1, math.floor(contracts / 3))
        target_1_5r_contracts = contracts - target_2r_contracts - runner_contracts
        if (
            target_1_5r_contracts < 1
            or target_2r_contracts < 1
            or runner_contracts < 1
            or target_1_5r_contracts + target_2r_contracts + runner_contracts
            != contracts
        ):
            raise ValueError(f"Invalid ORB paper contract allocation: {contracts}")
        return {
            "target_1_5R_contracts": target_1_5r_contracts,
            "target_2R_contracts": target_2r_contracts,
            "runner_contracts": runner_contracts,
        }

    def _prepare_simulation_bars(
        self,
        bars: pd.DataFrame,
        signal_time: pd.Timestamp | None,
    ) -> pd.DataFrame:
        """Normalize two-minute OHLC bars and keep bars after the entry signal."""
        if bars is None or bars.empty or signal_time is None:
            return pd.DataFrame()
        required = {"date", "open", "high", "low", "close"}
        if not required.issubset(bars.columns):
            return pd.DataFrame()
        clean = bars.copy()
        clean["date"] = clean["date"].map(self._as_et_timestamp_or_none)
        for column in ("open", "high", "low", "close"):
            clean[column] = pd.to_numeric(clean[column], errors="coerce")
        clean = clean.dropna(subset=list(required)).sort_values("date")
        clean = add_average_true_range(
            clean,
            int(self.config.futures_orb_atr_period),
        )
        clean = clean[clean["date"] > signal_time]
        return clean.reset_index(drop=True)

    def _bars_for_management_window(
        self,
        bars: pd.DataFrame,
        *,
        detection_time: pd.Timestamp,
        force_close_time: pd.Timestamp,
    ) -> pd.DataFrame:
        """Keep simulated management bars through now or the EOD cutoff."""
        if bars.empty:
            return bars
        end_time = min(detection_time, force_close_time)
        return bars[bars["date"] <= end_time].copy().reset_index(drop=True)

    def _force_close_timestamp(self, reference: pd.Timestamp) -> pd.Timestamp:
        """Return today's force-close cutoff in America/New_York."""
        reference_et = self._as_et_timestamp(reference)
        force_close_time = datetime.strptime(
            self.config.futures_orb_force_close_time_et,
            "%H:%M:%S",
        ).time()
        return pd.Timestamp(
            datetime.combine(reference_et.date(), force_close_time),
            tz=EASTERN,
        )

    def _point_value(
        self,
        symbol: str,
        signal: dict[str, Any],
        risk_points: float | None,
    ) -> float | None:
        """Resolve point value from config, falling back to signal dollar risk."""
        configured = self._as_float(self.config.futures_point_values.get(symbol))
        if configured is not None and configured > 0:
            return configured
        if risk_points is None or risk_points <= 0:
            return None
        for column in (
            "risk_1_5_atr_dollars",
            "risk_2_0_atr_dollars",
            "risk_midpoint_dollars",
            "risk_opposite_dollars",
        ):
            risk_dollars = self._as_float(signal.get(column))
            if risk_dollars is not None and risk_dollars > 0:
                return risk_dollars / risk_points
        return None

    @staticmethod
    def _price_at_r(
        direction: str,
        entry_price: float,
        risk_points: float,
        r_multiple: float,
    ) -> float:
        """Calculate a LONG or SHORT target/stop price at an R multiple."""
        if direction == "LONG":
            return entry_price + risk_points * r_multiple
        return entry_price - risk_points * r_multiple

    def _research_symbols(self) -> list[str]:
        """Return all configured ORB research symbols in deterministic order."""
        symbols = (
            self.config.futures_orb_research_symbols
            or self.config.futures_orb_symbols
        )
        normalized = [
            str(symbol).strip().upper()
            for symbol in symbols
            if str(symbol).strip()
        ]
        return list(dict.fromkeys(normalized))

    def _active_paper_symbols(self) -> list[str]:
        """Return symbols manually enabled for official ORB paper trades."""
        symbols = (
            self.config.futures_orb_paper_active_symbols
            or self.config.futures_orb_paper_allowed_symbols
        )
        normalized = [
            str(symbol).strip().upper()
            for symbol in symbols
            if str(symbol).strip()
        ]
        return list(dict.fromkeys(normalized))

    def _allowed_symbols(self) -> list[str]:
        """Backward-compatible alias for the active paper-symbol list."""
        return self._active_paper_symbols()

    @staticmethod
    def _paper_plan_id(
        *,
        date_text: str,
        symbol: str,
        local_symbol: str,
        window: int,
        direction: str,
        signal_id: str,
    ) -> str:
        """Build a stable ID so repeated bot cycles do not duplicate plans."""
        return "|".join(
            (
                str(date_text).strip(),
                str(symbol).strip().upper(),
                str(local_symbol).strip(),
                str(window),
                str(direction).strip().upper(),
                str(signal_id).strip(),
            )
        )

    @staticmethod
    def _notes(trade_allowed: bool, management_style: str) -> str:
        """Return concise review notes for the plan CSV."""
        if not trade_allowed:
            return "Skipped paper plan; no order was created or submitted."
        if management_style == "SCALE_OUT_1_5R_2R_TRAIL":
            return (
                "Paper-only ORB plan. Runner trailing is research-only; no IBKR "
                "orders are submitted."
            )
        return "Paper-only ORB plan with full exit at 1.5R; no IBKR orders are submitted."

    @staticmethod
    def _skip_reason_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        """Count skipped plan rows by status for console logging."""
        counts: dict[str, int] = {}
        for row in rows:
            status = str(row.get("paper_order_status", "")).strip()
            counts[status] = counts.get(status, 0) + 1
        return counts

    @staticmethod
    def _outcomes_by_signal_id(outcomes: pd.DataFrame) -> dict[str, dict[str, Any]]:
        """Return outcome rows keyed by signal ID."""
        if outcomes.empty or "signal_id" not in outcomes.columns:
            return {}
        rows: dict[str, dict[str, Any]] = {}
        for _, row in outcomes.iterrows():
            signal_id = str(row.get("signal_id", "")).strip()
            if signal_id:
                rows[signal_id] = row.to_dict()
        return rows

    def _selected_stop_status_from_outcome(
        self,
        outcome: dict[str, Any],
        stop_model: str | None,
    ) -> str:
        """Return HIT/NOT_HIT for the stop model selected by the paper plan."""
        for column in self._selected_stop_status_columns(stop_model):
            status = self._status(outcome.get(column))
            if status in {"HIT", "STOP_HIT", "TRUE", "YES", "1"}:
                return "HIT"
            if status in {"NOT_HIT", "FALSE", "NO", "0"}:
                return "NOT_HIT"
            if status:
                return status
        return ""

    def _selected_stop_time_from_outcome(
        self,
        *,
        outcome: dict[str, Any],
        stop_model: str | None,
        first_outcome: str,
        first_time: pd.Timestamp | None,
    ) -> pd.Timestamp | None:
        """Return the selected stop-hit timestamp when the outcome CSV has one."""
        for column in self._selected_stop_time_columns(stop_model):
            timestamp = self._as_et_timestamp_or_none(outcome.get(column))
            if timestamp is not None:
                return timestamp
        if first_outcome in {"STOP_HIT", "AMBIGUOUS"}:
            return first_time
        return None

    @staticmethod
    def _selected_stop_status_columns(stop_model: str | None) -> list[str]:
        """Return likely status columns for the selected ATR stop model."""
        if not stop_model:
            return []
        return [
            f"outcome_stop_{stop_model}",
            f"selected_stop_outcome_{stop_model}",
            f"selected_stop_hit_{stop_model}",
            f"stop_hit_{stop_model}",
            f"stop_{stop_model}_hit",
            f"stop_{stop_model}_status",
        ]

    @staticmethod
    def _selected_stop_time_columns(stop_model: str | None) -> list[str]:
        """Return likely timestamp columns for the selected ATR stop model."""
        if not stop_model:
            return []
        return [
            "selected_stop_hit_time_et",
            "selected_stop_hit_time",
            "selected_stop_time_et",
            "selected_stop_time",
            f"stop_hit_time_{stop_model}",
            f"stop_{stop_model}_hit_time",
            f"stop_{stop_model}_time",
            f"outcome_stop_{stop_model}_time",
            f"outcome_stop_time_{stop_model}",
            f"selected_stop_hit_time_{stop_model}",
        ]

    @staticmethod
    def _stop_outcome_column_for_model(selected_stop_model: object) -> str:
        """Return the standard outcome column used for a displayed stop model."""
        text = str(selected_stop_model or "").strip().upper()
        if text == "1.5_ATR":
            return "outcome_stop_1_5_atr"
        if text == "2.0_ATR":
            return "outcome_stop_2_0_atr"
        return ""

    def _selected_stop_model_counts(self, rows: list[dict[str, Any]]) -> str:
        """Return model counts for console logging."""
        counts: dict[str, int] = {}
        for row in rows:
            model = str(row.get("selected_stop_model", "")).strip()
            if not model:
                continue
            counts[model] = counts.get(model, 0) + 1
        return str(counts) if counts else "None"

    def _selected_stop_outcome_columns_used(self, rows: list[dict[str, Any]]) -> str:
        """Return selected stop outcome columns represented in this run."""
        columns = {
            self._stop_outcome_column_for_model(row.get("selected_stop_model"))
            for row in rows
            if row.get("selected_stop_model")
        }
        columns.discard("")
        return ", ".join(sorted(columns)) if columns else "None"

    @staticmethod
    def _read_outcome_csv(csv_path: Path | None) -> pd.DataFrame:
        """Read optional ORB outcome CSVs without coupling to monitor internals."""
        if csv_path is None or not csv_path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    @staticmethod
    def _read_signal_csv(csv_path: Path) -> pd.DataFrame:
        """Read ORB signal CSVs with stable columns."""
        if not csv_path.exists():
            return pd.DataFrame(columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS)
        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS)
        return dataframe.reindex(columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS)

    @staticmethod
    def _timestamp_sort_value(value: object) -> pd.Timestamp:
        """Return a deterministic UTC timestamp for sorting selected signals."""
        timestamp = FuturesORBPaperTradePlanner._as_et_timestamp_or_none(value)
        if timestamp is None:
            return FuturesORBPaperTradePlanner._max_timestamp()
        return timestamp.tz_convert("UTC")

    @staticmethod
    def _as_et_timestamp(value: object) -> pd.Timestamp:
        """Convert a timestamp-like value to America/New_York time."""
        timestamp = FuturesORBPaperTradePlanner._as_et_timestamp_or_none(value)
        if timestamp is None:
            return FuturesORBPaperTradePlanner._max_timestamp().tz_convert(EASTERN)
        return timestamp

    @staticmethod
    def _as_et_timestamp_or_none(value: object) -> pd.Timestamp | None:
        """Convert timestamp-like values to timezone-aware Eastern timestamps."""
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        timestamp = pd.to_datetime(value, errors="coerce")
        if pd.isna(timestamp):
            return None
        timestamp = pd.Timestamp(timestamp)
        if timestamp.tzinfo is None:
            return timestamp.tz_localize(EASTERN)
        return timestamp.tz_convert(EASTERN)

    @staticmethod
    def _max_timestamp() -> pd.Timestamp:
        """Return a timezone-aware high timestamp for stable sorting."""
        return pd.Timestamp("2262-04-11T23:47:16.854775807Z")

    @staticmethod
    def _timestamp_text(value: pd.Timestamp | None) -> str | None:
        """Return ISO 8601 Eastern text with an explicit UTC offset."""
        if value is None:
            return None
        if isinstance(value, str) and value.strip().upper() == "UNKNOWN_STOP_TIME":
            return "UNKNOWN_STOP_TIME"
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        timestamp = FuturesORBPaperTradePlanner._as_et_timestamp(value)
        return timestamp.to_pydatetime().isoformat(timespec="seconds")

    @staticmethod
    def _status(value: object) -> str:
        """Normalize outcome status values from CSV cells."""
        if value is None:
            return ""
        try:
            if pd.isna(value):
                return ""
        except (TypeError, ValueError):
            pass
        return str(value).strip().upper()

    @staticmethod
    def _append_note(existing: str, note: str) -> str:
        """Append a semicolon-separated simulation note once."""
        notes = [part.strip() for part in str(existing or "").split(";") if part.strip()]
        if note not in notes:
            notes.append(note)
        return "; ".join(notes)

    def _marked_pnl_value(
        self,
        *,
        direction: str,
        entry_price: float | None,
        final_price: float | None,
        point_value: float | None,
        contracts: int,
    ) -> float | None:
        """Estimate marked P/L from the final checked price when available."""
        if (
            entry_price is None
            or final_price is None
            or point_value is None
            or contracts <= 0
        ):
            return None
        if direction == "LONG":
            pnl_points = final_price - entry_price
        else:
            pnl_points = entry_price - final_price
        return pnl_points * point_value * contracts

    @staticmethod
    def _touches_level(
        direction: str,
        bar: pd.Series,
        level: float,
        level_type: str,
    ) -> bool:
        """Return whether a bar touched a target or stop level."""
        if direction == "LONG":
            return (
                float(bar["high"]) >= level
                if level_type == "TARGET"
                else float(bar["low"]) <= level
            )
        return (
            float(bar["low"]) <= level
            if level_type == "TARGET"
            else float(bar["high"]) >= level
        )

    @staticmethod
    def _count_reason(rows: list[dict[str, Any]], reason: str) -> int:
        """Count plan rows by simulated close reason."""
        return sum(
            1
            for row in rows
            if str(row.get("trade_close_reason_simulated", "")).strip() == reason
        )

    @staticmethod
    def _sum_column(rows: list[dict[str, Any]], column: str) -> float:
        """Sum numeric values from one plan column."""
        total = 0.0
        for row in rows:
            value = pd.to_numeric(row.get(column), errors="coerce")
            if not pd.isna(value):
                total += float(value)
        return total

    @staticmethod
    def _write_csv(csv_path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
        """Write stable headers even when no paper plans are created."""
        dataframe = pd.DataFrame(rows, columns=columns).drop_duplicates()
        dataframe = dataframe.reindex(columns=columns)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_csv(csv_path, index=False)

    @staticmethod
    def _as_float(value: object) -> float | None:
        """Convert numeric CSV/config values to float while preserving blanks."""
        if value is None:
            return None
        numeric = pd.to_numeric(value, errors="coerce")
        if pd.isna(numeric):
            return None
        return float(numeric)

    @staticmethod
    def _round(value: object) -> float:
        """Round numeric output for CSV readability."""
        return round(float(value), 6)

    @staticmethod
    def _round_optional(value: object) -> float | None:
        """Round optional numeric output while preserving blanks."""
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        return round(float(value), 6)
