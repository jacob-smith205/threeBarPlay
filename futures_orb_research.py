"""Research-only reporting for Futures ORB paper trades.

This module deliberately sits downstream of ORB detection and paper planning.
It adds quality scores, summary reports, symbol performance, scenario studies,
runner comparisons, and loss classification without changing which signals or
paper trades are selected.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig
from futures_indicators import (
    add_average_true_range,
    ratchet_atr_trailing_stop,
)


EASTERN = ZoneInfo("America/New_York")


ORB_QUALITY_COLUMNS = [
    "orb_quality_score",
    "quality_score_at_confirmation",
    "orb_quality_bucket",
    "orb_quality_notes",
    "quality_momentum_score",
    "quality_range_score",
    "quality_breakout_score",
    "quality_cross_market_score",
    "quality_risk_efficiency_score",
    "quality_time_score",
    "range_size_bucket",
    "range_too_small_flag",
    "range_too_large_flag",
    "breakout_distance_points",
    "breakout_distance_atr_multiple",
    "breakout_strength_label",
    "cross_market_confirming_count",
    "cross_market_conflicting_count",
    "cross_market_neutral_count",
    "cross_market_confirmation_score",
    "cross_market_confirmation_label",
    "risk_efficiency_score",
    "risk_to_cap_ratio",
    "risk_efficiency_label",
    "trigger_minutes_after_open",
    "time_quality_score",
    "time_quality_label",
]


PAPER_PLAN_RESEARCH_COLUMNS = [
    "trade_R",
    "loss_classification",
    "loss_classification_detail",
    "max_favorable_R_before_loss",
    "max_adverse_R_before_close",
    "bars_until_stop",
    "minutes_until_stop",
    "reached_0_5R",
    "reached_1R",
    "reached_1_5R",
    "reached_2R",
    "eod_finalization_check_passed",
    "eod_finalization_error",
    "eod_finalization_notes",
]


PAPER_DAILY_SUMMARY_COLUMNS = [
    "row_type",
    "date",
    "total_orb_signals",
    "selected_paper_trades",
    "allowed_trades",
    "skipped_trades",
    "winning_trades",
    "losing_trades",
    "breakeven_trades",
    "forced_eod_exits",
    "closed_stop_count",
    "closed_target_count",
    "closed_breakeven_count",
    "closed_runner_atr_trail_count",
    "closed_runner_hard_stop_count",
    "total_realized_pnl",
    "total_R",
    "average_R_per_trade",
    "best_trade_symbol",
    "worst_trade_symbol",
    "notes",
    "symbol",
    "direction",
    "orb_window_minutes",
    "entry_time_et",
    "entry_price",
    "selected_stop_model",
    "stop_price",
    "contracts",
    "actual_risk_dollars",
    "final_trade_status",
    "final_trade_close_time_et",
    "final_trade_close_price",
    "final_total_pnl_simulated",
    "trade_R",
    "forced_eod_exit",
    "orb_quality_score",
    "orb_quality_bucket",
]


SYMBOL_PERFORMANCE_COLUMNS = [
    "symbol",
    "total_selected_trades",
    "wins",
    "losses",
    "breakeven_trades",
    "forced_eod_exits",
    "win_rate",
    "total_pnl",
    "average_pnl",
    "total_R",
    "average_R",
    "best_trade_pnl",
    "worst_trade_pnl",
    "max_drawdown_dollars",
    "max_drawdown_R",
    "last_5_trades_pnl",
    "last_10_trades_pnl",
    "last_5_average_R",
    "last_10_average_R",
    "best_orb_window",
    "worst_orb_window",
    "best_stop_model",
    "worst_stop_model",
    "current_status",
    "status_reason",
    "last_updated_date",
]


ALTERNATIVE_SCENARIO_COLUMNS = [
    "date",
    "scenario_name",
    "selected_trade_count",
    "selected_symbols",
    "total_planned_risk",
    "total_pnl",
    "total_R",
    "wins",
    "losses",
    "breakeven_trades",
    "forced_eod_exits",
    "notes",
]


RUNNER_COMPARISON_COLUMNS = [
    "date",
    "paper_plan_id",
    "symbol",
    "direction",
    "entry_time_et",
    "entry_price",
    "contracts",
    "actual_risk_dollars",
    "risk_points",
    "runner_contracts",
    "method_name",
    "method_exit_time_et",
    "method_exit_price",
    "runner_points",
    "runner_R",
    "runner_pnl",
    "total_trade_pnl_with_method",
    "total_trade_R_with_method",
    "method_notes",
    "max_favorable_price",
    "max_favorable_time_et",
    "max_favorable_R",
    "max_adverse_price",
    "max_adverse_time_et",
    "max_adverse_R",
]


RUNNER_METHODS = [
    "OFFICIAL_1_0_ATR_TRAIL",
    "FIXED_1_5R_HARD_STOP",
    "EOD_ONLY_EXIT",
    "STOP_AFTER_2R_AT_1R",
    "TWO_MIN_1_BAR_LOW_HIGH_TRAIL",
    "TWO_MIN_2_BAR_LOW_HIGH_TRAIL",
    "TWO_MIN_3_BAR_LOW_HIGH_TRAIL",
    "ONE_POINT_FIVE_ATR_TRAIL",
    "MEASURED_MOVE_EXIT",
    "MAX_FAVORABLE_EXIT",
]


def combined_plan_research_columns() -> list[str]:
    """Columns appended to the official paper plan CSV for research tracking."""
    return ORB_QUALITY_COLUMNS + PAPER_PLAN_RESEARCH_COLUMNS


def lookahead_conflicted_signal_ids(base_dir: Path) -> set[str]:
    """Return legacy candidate IDs that have both detected and rejected states.

    Older detector runs could evaluate one historical breakout with changing
    current momentum.  A candidate appearing as both ``DETECTED`` and
    ``REJECTED`` is therefore excluded from cumulative research statistics
    until that date is rebuilt deterministically from raw bars.  This audit is
    read-only: it never edits the historical diagnostics or broker records.
    """
    paths = {
        path.resolve()
        for pattern in (
            "data_*/futures_orb_diagnostics_*_all.csv",
            "futures_orb_diagnostics_*_all.csv",
        )
        for path in base_dir.glob(pattern)
    }
    states_by_candidate: dict[str, set[str]] = {}
    for path in sorted(paths):
        try:
            diagnostics = pd.read_csv(path)
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
        for row in diagnostics.to_dict("records"):
            status = _clean_audit_text(row.get("status")).upper()
            if status not in {"DETECTED", "REJECTED"}:
                continue
            candidate_id = _diagnostic_candidate_id(row)
            if candidate_id:
                states_by_candidate.setdefault(candidate_id, set()).add(status)
    return {
        candidate_id
        for candidate_id, states in states_by_candidate.items()
        if {"DETECTED", "REJECTED"}.issubset(states)
    }


def exclude_lookahead_conflicted_rows(
    dataframe: pd.DataFrame,
    conflicted_signal_ids: set[str],
) -> tuple[pd.DataFrame, int]:
    """Remove audited legacy conflicts from research calculations only."""
    if (
        dataframe.empty
        or not conflicted_signal_ids
        or "signal_id" not in dataframe.columns
    ):
        return dataframe.copy(), 0
    contaminated = dataframe["signal_id"].astype(str).isin(conflicted_signal_ids)
    return dataframe.loc[~contaminated].copy(), int(contaminated.sum())


def _diagnostic_candidate_id(row: dict[str, Any]) -> str:
    """Recover the stable candidate ID from new or legacy diagnostics."""
    persisted = _clean_audit_text(row.get("candidate_id"))
    if persisted:
        return persisted

    window = pd.to_numeric(row.get("orb_window_minutes"), errors="coerce")
    if pd.isna(window) or float(window) != int(float(window)):
        return ""
    values = (
        _clean_audit_text(row.get("symbol")).upper(),
        _clean_audit_text(row.get("local_symbol")),
        _clean_audit_text(row.get("contract_month")),
        str(int(float(window))),
        _audit_timestamp_text(row.get("opening_range_start")),
        _audit_timestamp_text(row.get("opening_range_end")),
        _clean_audit_text(row.get("direction_checked")).upper(),
        _audit_timestamp_text(row.get("candidate_breakout_time")),
    )
    return "|".join(values) if all(values) else ""


def _clean_audit_text(value: Any) -> str:
    """Normalize optional CSV values without treating NaN as real text."""
    if value is None or value is pd.NA:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _audit_timestamp_text(value: Any) -> str:
    """Normalize a historical diagnostic timestamp exactly like signal IDs."""
    timestamp = pd.to_datetime(value, errors="coerce")
    return "" if pd.isna(timestamp) else pd.Timestamp(timestamp).isoformat()


class FuturesORBResearchReporter:
    """Create ORB research fields and reports without affecting trade selection."""

    def __init__(
        self,
        scanner_config: ScannerConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = scanner_config
        self.logger = logger or logging.getLogger(__name__)

    def enrich_signal_dataframe(
        self,
        signals: pd.DataFrame,
        momentum_direction_by_symbol: dict[str, str] | None = None,
    ) -> pd.DataFrame:
        """Append research-only ORB quality columns to signal rows."""
        dataframe = signals.copy()
        missing_columns = [
            column for column in ORB_QUALITY_COLUMNS if column not in dataframe.columns
        ]
        if missing_columns:
            additions = pd.DataFrame(
                {column: None for column in missing_columns},
                index=dataframe.index,
            )
            dataframe = pd.concat([dataframe, additions], axis=1)
        for column in ORB_QUALITY_COLUMNS:
            dataframe[column] = dataframe[column].astype("object")
        if dataframe.empty:
            return dataframe

        momentum_map = {
            str(symbol).strip().upper(): str(direction or "NEUTRAL").strip().upper()
            for symbol, direction in (momentum_direction_by_symbol or {}).items()
        }
        for index, row in dataframe.iterrows():
            fields = self.quality_fields(row.to_dict(), momentum_map)
            for column, value in fields.items():
                dataframe.at[index, column] = value
        return dataframe

    def enrich_signal_rows(
        self,
        signal_rows: list[dict[str, Any]],
        momentum_direction_by_symbol: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return signal dictionaries with ORB quality fields populated."""
        dataframe = self.enrich_signal_dataframe(
            pd.DataFrame(signal_rows),
            momentum_direction_by_symbol,
        )
        return dataframe.to_dict("records")

    def enrich_plan_rows(
        self,
        plan_rows: list[dict[str, Any]],
        signals: pd.DataFrame,
        *,
        detection_time: datetime,
        bars_2min_by_signal_id: dict[str, pd.DataFrame] | None = None,
    ) -> list[dict[str, Any]]:
        """Append quality, loss classification, and EOD validation to plans."""
        if not plan_rows:
            return plan_rows

        enriched_signals = self.enrich_signal_dataframe(signals)
        signals_by_id = {
            str(row.get("signal_id", "")).strip(): row
            for row in enriched_signals.to_dict("records")
            if str(row.get("signal_id", "")).strip()
        }
        bars_by_id = bars_2min_by_signal_id or {}
        enriched_rows: list[dict[str, Any]] = []
        for plan in plan_rows:
            row = dict(plan)
            signal = signals_by_id.get(str(row.get("signal_id", "")).strip(), {})
            for column in ORB_QUALITY_COLUMNS:
                row[column] = signal.get(column)

            metrics = self._trade_path_metrics(
                row,
                bars_by_id.get(str(row.get("signal_id", "")).strip(), pd.DataFrame()),
                detection_time=detection_time,
            )
            row.update(metrics)
            row.update(self._loss_classification(row, metrics))
            row.update(self._eod_validation_fields(row, detection_time))
            enriched_rows.append(row)
        return enriched_rows

    def write_research_reports(
        self,
        *,
        signal_path: Path,
        plan_path: Path,
        management_path: Path,
        output_dir: Path,
        detection_time: datetime,
        bars_2min_by_signal_id: dict[str, pd.DataFrame] | None = None,
    ) -> dict[str, Path]:
        """Write official paper summaries and research-only comparison files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        detection_time_et = self._as_et_timestamp(detection_time)
        date_text = detection_time_et.strftime("%Y%m%d")
        signals = self._read_csv(signal_path)
        plans = self._read_csv(plan_path)
        management = self._read_csv(management_path)
        base_dir = output_dir.parent if output_dir.name.startswith("data_") else output_dir
        conflicted_signal_ids = lookahead_conflicted_signal_ids(base_dir)
        signals, excluded_signals = exclude_lookahead_conflicted_rows(
            signals,
            conflicted_signal_ids,
        )
        plans, excluded_plans = exclude_lookahead_conflicted_rows(
            plans,
            conflicted_signal_ids,
        )
        if excluded_signals or excluded_plans:
            self.logger.warning(
                "Excluded lookahead-conflicted Futures ORB rows from daily "
                "research reports: signals=%s, plans=%s. Historical CSVs were "
                "not modified.",
                excluded_signals,
                excluded_plans,
            )

        paper_summary_path = (
            output_dir / f"futures_orb_paper_daily_summary_{date_text}.csv"
        )
        scenarios_path = (
            output_dir / f"futures_orb_alternative_scenarios_{date_text}.csv"
        )
        runner_path = (
            output_dir / f"futures_orb_runner_comparison_{date_text}_all.csv"
        )
        performance_path = self._rolling_performance_path(output_dir)

        self._write_csv(
            paper_summary_path,
            self._paper_daily_summary_rows(signals, plans, date_text),
            PAPER_DAILY_SUMMARY_COLUMNS,
        )
        self._write_csv(
            scenarios_path,
            self._alternative_scenario_rows(plans, date_text),
            ALTERNATIVE_SCENARIO_COLUMNS,
        )
        self._write_csv(
            runner_path,
            self._runner_comparison_rows(
                plans,
                signals,
                bars_2min_by_signal_id or {},
                date_text,
            ),
            RUNNER_COMPARISON_COLUMNS,
        )
        self._write_csv(
            performance_path,
            self._symbol_performance_rows(output_dir, plans, date_text),
            SYMBOL_PERFORMANCE_COLUMNS,
        )

        print(f"Futures ORB official paper summary saved: {paper_summary_path.name}")
        print(f"Futures ORB symbol performance updated: {performance_path.name}")
        print(f"Futures ORB alternative scenarios saved: {scenarios_path.name}")
        print(f"Futures ORB runner comparison saved: {runner_path.name}")
        return {
            "paper_summary": paper_summary_path,
            "symbol_performance": performance_path,
            "alternative_scenarios": scenarios_path,
            "runner_comparison": runner_path,
        }

    def quality_fields(
        self,
        row: dict[str, Any],
        momentum_direction_by_symbol: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Calculate a 0-10 ORB quality score for research review."""
        direction = str(row.get("direction", "") or "").strip().upper()
        symbol = str(row.get("symbol", "") or "").strip().upper()
        momentum = str(row.get("futures_momentum_direction", "") or "").strip().upper()
        if not momentum:
            momentum = "NEUTRAL"

        momentum_score = self._momentum_score(direction, momentum)
        range_score, range_bucket, range_small, range_large = self._range_score(
            self._as_float(row.get("opening_range_size_atr_multiple"))
        )
        breakout_fields = self._breakout_score(row)
        cross_fields = self._existing_cross_market_fields(row)
        if cross_fields is None:
            asof_momentum = self._cross_market_state_map(row)
            cross_fields = self._cross_market_score(
                symbol,
                direction,
                (
                    asof_momentum
                    if asof_momentum is not None
                    else momentum_direction_by_symbol or {}
                ),
            )
        risk_fields = self._risk_efficiency_score(row)
        time_fields = self._time_quality_score(row)

        score = (
            momentum_score
            + range_score
            + breakout_fields["quality_breakout_score"]
            + cross_fields["quality_cross_market_score"]
            + risk_fields["quality_risk_efficiency_score"]
            + time_fields["quality_time_score"]
        )
        notes = "; ".join(
            [
                f"momentum={momentum}",
                f"range={range_bucket}",
                f"breakout={breakout_fields['breakout_strength_label']}",
                f"cross_market={cross_fields['cross_market_confirmation_label']}",
                f"risk={risk_fields['risk_efficiency_label']}",
                f"time={time_fields['time_quality_label']}",
            ]
        )
        return {
            "orb_quality_score": int(score),
            "quality_score_at_confirmation": int(score),
            "orb_quality_bucket": self._quality_bucket(score),
            "orb_quality_notes": notes,
            "quality_momentum_score": momentum_score,
            "quality_range_score": range_score,
            "quality_breakout_score": breakout_fields["quality_breakout_score"],
            "quality_cross_market_score": cross_fields["quality_cross_market_score"],
            "quality_risk_efficiency_score": risk_fields[
                "quality_risk_efficiency_score"
            ],
            "quality_time_score": time_fields["quality_time_score"],
            "range_size_bucket": range_bucket,
            "range_too_small_flag": range_small,
            "range_too_large_flag": range_large,
            **breakout_fields,
            **cross_fields,
            **risk_fields,
            **time_fields,
        }

    def _existing_cross_market_fields(
        self,
        row: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Reuse saved cross-market scores when no fresh momentum map is present."""
        score = self._as_float(row.get("cross_market_confirmation_score"))
        label = row.get("cross_market_confirmation_label")
        if score is None or pd.isna(label):
            return None
        return {
            "quality_cross_market_score": int(score),
            "cross_market_confirming_count": int(
                self._as_float(row.get("cross_market_confirming_count")) or 0
            ),
            "cross_market_conflicting_count": int(
                self._as_float(row.get("cross_market_conflicting_count")) or 0
            ),
            "cross_market_neutral_count": int(
                self._as_float(row.get("cross_market_neutral_count")) or 0
            ),
            "cross_market_confirmation_score": int(score),
            "cross_market_confirmation_label": str(label),
        }

    @staticmethod
    def _cross_market_state_map(row: dict[str, Any]) -> dict[str, str] | None:
        """Read the frozen as-of-confirmation peer momentum snapshot."""
        raw = row.get("cross_market_state_at_confirmation")
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            return None
        try:
            values = raw if isinstance(raw, dict) else json.loads(str(raw))
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        if not isinstance(values, dict):
            return None
        return {
            str(symbol).strip().upper(): str(direction or "NEUTRAL").strip().upper()
            for symbol, direction in values.items()
            if str(symbol).strip()
        }

    def _paper_daily_summary_rows(
        self,
        signals: pd.DataFrame,
        plans: pd.DataFrame,
        date_text: str,
    ) -> list[dict[str, Any]]:
        """Build summary and detail rows from official paper plan results."""
        selected = self._selected_plans(plans)
        allowed = self._allowed_plans(selected)
        active_symbols = {
            str(symbol).strip().upper()
            for symbol in (
                getattr(self.config, "futures_orb_paper_active_symbols", ())
                or getattr(self.config, "futures_orb_paper_allowed_symbols", ())
            )
            if str(symbol).strip()
        }
        skipped = selected.drop(index=allowed.index, errors="ignore").copy()
        if active_symbols and not skipped.empty:
            skipped = skipped[
                skipped.get("symbol", pd.Series(dtype=str))
                .astype(str)
                .str.upper()
                .isin(active_symbols)
            ]
        pnls = allowed["final_total_pnl_simulated"].map(self._as_float)
        trade_rs = allowed["trade_R"].map(self._as_float) if "trade_R" in allowed else []
        win_mask = pnls.map(lambda value: value is not None and value > 0)
        loss_mask = pnls.map(lambda value: value is not None and value < 0)
        breakeven_mask = pnls.map(lambda value: value is not None and abs(value) < 1e-9)
        best_symbol = ""
        worst_symbol = ""
        if not allowed.empty and pnls.notna().any():
            best_symbol = str(allowed.loc[pnls.idxmax(), "symbol"])
            worst_symbol = str(allowed.loc[pnls.idxmin(), "symbol"])

        rows = [
            self._summary_empty_row(
                row_type="SUMMARY",
                date=date_text,
                total_orb_signals=len(signals),
                selected_paper_trades=len(allowed) + len(skipped),
                allowed_trades=len(allowed),
                skipped_trades=len(skipped),
                winning_trades=int(win_mask.sum()),
                losing_trades=int(loss_mask.sum()),
                breakeven_trades=int(breakeven_mask.sum()),
                forced_eod_exits=int(allowed["forced_eod_exit"].map(self._as_bool).sum())
                if "forced_eod_exit" in allowed
                else 0,
                closed_stop_count=self._count_reason(allowed, "CLOSED_STOP")
                + self._count_reason(allowed, "CLOSED_STOP_TIME_UNKNOWN"),
                closed_target_count=self._count_reason(allowed, "CLOSED_TARGET_1_5R_FULL"),
                closed_breakeven_count=self._count_reason(
                    allowed,
                    "CLOSED_BREAKEVEN_AFTER_1_5R",
                ),
                closed_runner_atr_trail_count=self._count_reason(
                    allowed,
                    "CLOSED_RUNNER_ATR_TRAIL",
                ),
                closed_runner_hard_stop_count=self._count_reason(
                    allowed,
                    "CLOSED_RUNNER_HARD_STOP_RESEARCH_ONLY",
                ),
                total_realized_pnl=self._round_optional(pnls.sum()),
                total_R=self._round_optional(pd.Series(trade_rs).sum()),
                average_R_per_trade=self._round_optional(pd.Series(trade_rs).mean()),
                best_trade_symbol=best_symbol,
                worst_trade_symbol=worst_symbol,
                notes=(
                    "Official paper results from futures_orb_paper_trade_plans; "
                    "research outcomes may differ."
                ),
            )
        ]

        for _, trade in allowed.iterrows():
            rows.append(
                self._summary_empty_row(
                    row_type="TRADE",
                    date=date_text,
                    symbol=trade.get("symbol"),
                    direction=trade.get("direction"),
                    orb_window_minutes=trade.get("orb_window_minutes"),
                    entry_time_et=trade.get("selected_signal_time_et"),
                    entry_price=trade.get("entry_price"),
                    selected_stop_model=trade.get("selected_stop_model"),
                    stop_price=trade.get("stop_price"),
                    contracts=trade.get("contracts"),
                    actual_risk_dollars=trade.get("actual_risk_dollars"),
                    final_trade_status=trade.get("final_trade_status"),
                    final_trade_close_time_et=trade.get("final_trade_close_time_et"),
                    final_trade_close_price=trade.get("final_trade_close_price"),
                    final_total_pnl_simulated=trade.get("final_total_pnl_simulated"),
                    trade_R=trade.get("trade_R"),
                    forced_eod_exit=trade.get("forced_eod_exit"),
                    orb_quality_score=trade.get("orb_quality_score"),
                    orb_quality_bucket=trade.get("orb_quality_bucket"),
                )
            )
        return rows

    def _alternative_scenario_rows(
        self,
        plans: pd.DataFrame,
        date_text: str,
    ) -> list[dict[str, Any]]:
        """Compare research-only alternate selection models."""
        allowed = self._allowed_plans(plans)
        sorted_allowed = self._sort_plans_by_time(allowed)
        scenarios = {
            "CURRENT_MODEL": sorted_allowed,
            "FIRST_ORB_ONLY": sorted_allowed.head(1),
            "MAX_TWO_ORBS": sorted_allowed.head(2),
            "HIGHEST_QUALITY_ORB_ONLY": self._highest_quality(sorted_allowed),
            "QUALITY_SCORE_6_PLUS_ONLY": sorted_allowed[
                sorted_allowed["orb_quality_score"].map(self._as_float).fillna(0) >= 6
            ],
            "QUALITY_SCORE_8_PLUS_ONLY": sorted_allowed[
                sorted_allowed["orb_quality_score"].map(self._as_float).fillna(0) >= 8
            ],
        }
        rows: list[dict[str, Any]] = []
        for name, dataframe in scenarios.items():
            rows.append(self._scenario_row(date_text, name, dataframe))
        return rows

    def _symbol_performance_rows(
        self,
        output_dir: Path,
        current_plans: pd.DataFrame,
        date_text: str,
    ) -> list[dict[str, Any]]:
        """Build cumulative symbol performance from historical plan CSVs."""
        base_dir = output_dir.parent if output_dir.name.startswith("data_") else output_dir
        frames: list[pd.DataFrame] = []
        plan_paths = sorted(
            base_dir.glob("data_*/futures_orb_paper_trade_plans_*_all.csv")
        )
        for path in plan_paths:
            try:
                frames.append(pd.read_csv(path))
            except (OSError, pd.errors.EmptyDataError):
                continue
        if not current_plans.empty:
            frames.append(current_plans)
        if frames:
            all_plans = pd.concat(frames, ignore_index=True)
        else:
            all_plans = pd.DataFrame()
        all_plans = self._ensure_performance_columns(all_plans)
        conflicted_signal_ids = lookahead_conflicted_signal_ids(base_dir)
        all_plans, excluded_count = exclude_lookahead_conflicted_rows(
            all_plans,
            conflicted_signal_ids,
        )
        if excluded_count:
            self.logger.warning(
                "Excluded %s lookahead-conflicted Futures ORB plan row(s) "
                "from cumulative official performance; historical CSVs were "
                "not modified.",
                excluded_count,
            )
        allowed = self._allowed_plans(all_plans).drop_duplicates(
            subset=["paper_plan_id"],
            keep="last",
        )
        has_prior_daily_history = False
        if not allowed.empty and "date" in allowed:
            plan_dates = allowed["date"].astype(str).str.replace("-", "", regex=False)
            has_prior_daily_history = bool((plan_dates < date_text).any())

        fallback = pd.DataFrame()
        if not has_prior_daily_history and not conflicted_signal_ids:
            fallback = self._latest_performance_snapshot(base_dir, output_dir)
        elif not has_prior_daily_history and conflicted_signal_ids:
            self.logger.warning(
                "Skipped legacy cumulative performance fallback because it may "
                "contain lookahead-conflicted Futures ORB rows."
            )

        rows: list[dict[str, Any]] = []
        symbols = list(
            getattr(self.config, "futures_orb_research_symbols", ())
            or getattr(self.config, "futures_orb_symbols", ())
            or ()
        )
        for symbol in symbols:
            symbol_trades = allowed[
                allowed.get("symbol", pd.Series(dtype=str)).astype(str).str.upper()
                == symbol
            ].copy()
            current_row = self._symbol_performance_row(
                symbol,
                symbol_trades,
                date_text,
            )
            if not fallback.empty:
                prior_rows = fallback[
                    fallback.get("symbol", pd.Series(dtype=str))
                    .astype(str)
                    .str.upper()
                    == symbol
                ]
                if not prior_rows.empty:
                    current_row = self._merge_performance_snapshot(
                        prior_rows.iloc[-1].to_dict(),
                        current_row,
                        date_text,
                    )
            rows.append(current_row)
        return rows

    def _latest_performance_snapshot(
        self,
        base_dir: Path,
        output_dir: Path,
    ) -> pd.DataFrame:
        """Load the newest cumulative snapshot when daily plan history is absent."""
        current_path = self._rolling_performance_path(output_dir)
        candidates = sorted(
            base_dir.glob("data_*/futures_orb_symbol_performance.csv"),
            reverse=True,
        )
        if current_path.exists():
            candidates.insert(0, current_path)
        seen: set[Path] = set()
        for path in candidates:
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            snapshot = self._read_csv(path)
            if not snapshot.empty:
                self.logger.warning(
                    "Historical ORB plan CSVs unavailable; using cumulative "
                    "symbol-performance fallback %s.",
                    path,
                )
                return snapshot.reindex(columns=SYMBOL_PERFORMANCE_COLUMNS)
        return pd.DataFrame(columns=SYMBOL_PERFORMANCE_COLUMNS)

    def _merge_performance_snapshot(
        self,
        prior: dict[str, Any],
        current: dict[str, Any],
        date_text: str,
    ) -> dict[str, Any]:
        """Merge one new trading date into an aggregate fallback without repeats."""
        prior_date = str(prior.get("last_updated_date", "") or "").replace("-", "")
        if prior_date >= date_text:
            return {column: prior.get(column) for column in SYMBOL_PERFORMANCE_COLUMNS}

        prior_count = int(self._as_float(prior.get("total_selected_trades")) or 0)
        current_count = int(self._as_float(current.get("total_selected_trades")) or 0)
        if current_count == 0:
            merged = {column: prior.get(column) for column in SYMBOL_PERFORMANCE_COLUMNS}
            merged["last_updated_date"] = date_text
            return merged

        total_count = prior_count + current_count
        total_pnl = (self._as_float(prior.get("total_pnl")) or 0.0) + (
            self._as_float(current.get("total_pnl")) or 0.0
        )
        total_r = (self._as_float(prior.get("total_R")) or 0.0) + (
            self._as_float(current.get("total_R")) or 0.0
        )
        merged = dict(prior)
        for column in ("wins", "losses", "breakeven_trades", "forced_eod_exits"):
            merged[column] = int(self._as_float(prior.get(column)) or 0) + int(
                self._as_float(current.get(column)) or 0
            )
        merged.update(
            {
                "symbol": current.get("symbol") or prior.get("symbol"),
                "total_selected_trades": total_count,
                "win_rate": self._round_optional(
                    float(merged["wins"]) / total_count if total_count else 0.0
                ),
                "total_pnl": self._round_optional(total_pnl),
                "average_pnl": self._round_optional(
                    total_pnl / total_count if total_count else 0.0
                ),
                "total_R": self._round_optional(total_r),
                "average_R": self._round_optional(
                    total_r / total_count if total_count else 0.0
                ),
                "last_updated_date": date_text,
            }
        )
        status, reason = self._research_status(
            total_count,
            total_r / total_count if total_count else 0.0,
        )
        merged["current_status"] = status
        merged["status_reason"] = reason
        return {column: merged.get(column) for column in SYMBOL_PERFORMANCE_COLUMNS}

    def _ensure_performance_columns(self, plans: pd.DataFrame) -> pd.DataFrame:
        """Backfill research columns when reading older daily plan CSVs."""
        dataframe = plans.copy()
        required_columns = (
            "trade_R",
            "forced_eod_exit",
            "final_total_pnl_simulated",
            "actual_risk_dollars",
            "selected_stop_model",
            "orb_window_minutes",
            "selected_signal_time_et",
            "symbol",
            "paper_order_status",
            "paper_plan_id",
        )
        missing_columns = [
            column for column in required_columns if column not in dataframe.columns
        ]
        if missing_columns:
            additions = pd.DataFrame(
                {column: None for column in missing_columns},
                index=dataframe.index,
            )
            dataframe = pd.concat([dataframe, additions], axis=1)
        dataframe["trade_R"] = dataframe["trade_R"].astype("object")
        risk_column = (
            "simulation_initial_risk"
            if "simulation_initial_risk" in dataframe.columns
            else "actual_risk_dollars"
        )
        risk = dataframe[risk_column].map(self._as_float)
        pnl = dataframe["final_total_pnl_simulated"].map(self._as_float)
        missing_trade_r = dataframe["trade_R"].map(self._as_float).isna()
        dataframe.loc[missing_trade_r, "trade_R"] = [
            self._round_optional(pnl_value / risk_value)
            if risk_value and risk_value > 0 and pnl_value is not None
            else None
            for pnl_value, risk_value in zip(pnl[missing_trade_r], risk[missing_trade_r])
        ]
        return dataframe

    def _runner_comparison_rows(
        self,
        plans: pd.DataFrame,
        signals: pd.DataFrame,
        bars_by_signal_id: dict[str, pd.DataFrame],
        date_text: str,
    ) -> list[dict[str, Any]]:
        """Compare research-only runner exit methods for selected paper trades."""
        allowed = self._allowed_plans(plans)
        signals_by_id = {
            str(row.get("signal_id", "")).strip(): row
            for row in signals.to_dict("records")
            if str(row.get("signal_id", "")).strip()
        }
        rows: list[dict[str, Any]] = []
        for _, plan in allowed.iterrows():
            plan_dict = plan.to_dict()
            signal_id = str(plan_dict.get("signal_id", "")).strip()
            signal = signals_by_id.get(signal_id, {})
            bars = self._prepare_bars(
                bars_by_signal_id.get(signal_id, pd.DataFrame()),
                self._as_et_timestamp_or_none(plan_dict.get("selected_signal_time_et")),
            )
            path_stats = self._max_favorable_adverse(plan_dict, bars)
            for method in RUNNER_METHODS:
                rows.append(
                    self._runner_method_row(
                        date_text,
                        plan_dict,
                        signal,
                        bars,
                        method,
                        path_stats,
                    )
                )
        return rows

    def _runner_method_row(
        self,
        date_text: str,
        plan: dict[str, Any],
        signal: dict[str, Any],
        bars: pd.DataFrame,
        method: str,
        path_stats: dict[str, Any],
    ) -> dict[str, Any]:
        """Create one alternate runner-method row for one planned trade."""
        runner_contracts = int(self._as_float(plan.get("runner_contracts")) or 0)
        risk_points = self._as_float(plan.get("risk_points"))
        point_value = self._as_float(plan.get("point_value")) or 0.0
        entry_price = self._as_float(plan.get("entry_price"))
        official_total = self._as_float(plan.get("final_total_pnl_simulated")) or 0.0
        closed_legs = (
            (self._as_float(plan.get("first_partial_pnl")) or 0.0)
            + (self._as_float(plan.get("second_partial_pnl")) or 0.0)
        )
        if runner_contracts <= 0 or not self._as_bool(plan.get("target_2R_hit")):
            return self._runner_empty_row(
                date_text,
                plan,
                method,
                official_total,
                "No active runner for this selected paper trade.",
                path_stats,
            )

        exit_time, exit_price, notes = self._simulate_runner_exit(
            plan,
            signal,
            bars,
            method,
        )
        runner_points = self._directional_points(
            str(plan.get("direction", "")).upper(),
            entry_price,
            exit_price,
        )
        runner_r = (
            runner_points / risk_points
            if runner_points is not None and risk_points and risk_points > 0
            else None
        )
        runner_pnl = (
            runner_points * point_value * runner_contracts
            if runner_points is not None
            else 0.0
        )
        total_trade_pnl = closed_legs + runner_pnl
        actual_risk = self._simulation_risk(plan)
        return {
            "date": date_text,
            "paper_plan_id": plan.get("paper_plan_id"),
            "symbol": plan.get("symbol"),
            "direction": plan.get("direction"),
            "entry_time_et": plan.get("selected_signal_time_et"),
            "entry_price": plan.get("entry_price"),
            "contracts": plan.get("contracts"),
            "actual_risk_dollars": plan.get("actual_risk_dollars"),
            "risk_points": plan.get("risk_points"),
            "runner_contracts": runner_contracts,
            "method_name": method,
            "method_exit_time_et": self._timestamp_text(exit_time),
            "method_exit_price": self._round_optional(exit_price),
            "runner_points": self._round_optional(runner_points),
            "runner_R": self._round_optional(runner_r),
            "runner_pnl": self._round_optional(runner_pnl),
            "total_trade_pnl_with_method": self._round_optional(total_trade_pnl),
            "total_trade_R_with_method": self._round_optional(
                total_trade_pnl / actual_risk if actual_risk > 0 else None
            ),
            "method_notes": notes,
            **path_stats,
        }

    def _simulate_runner_exit(
        self,
        plan: dict[str, Any],
        signal: dict[str, Any],
        bars: pd.DataFrame,
        method: str,
    ) -> tuple[pd.Timestamp | None, float | None, str]:
        """Compare the official runner with retained research alternatives."""
        direction = str(plan.get("direction", "") or "").upper()
        two_r_time = self._as_et_timestamp_or_none(plan.get("target_2R_hit_time_et"))
        if two_r_time is not None and not bars.empty:
            runner_bars = bars[bars["date"] >= two_r_time].copy().reset_index(drop=True)
        else:
            runner_bars = bars.copy()
        if runner_bars.empty:
            return (
                self._as_et_timestamp_or_none(plan.get("final_trade_close_time_et")),
                self._as_float(plan.get("final_trade_close_price")),
                "No full-day 2-minute runner bars available; using official final close.",
            )

        eod_time = self._as_et_timestamp_or_none(plan.get("force_close_time_actual_et"))
        eod_price = self._as_float(plan.get("force_close_price"))
        if eod_price is None:
            last_bar = runner_bars.iloc[-1]
            eod_time = self._as_et_timestamp_or_none(last_bar.get("date"))
            eod_price = self._as_float(last_bar.get("close"))

        if method == "OFFICIAL_1_0_ATR_TRAIL":
            if self._as_bool(plan.get("runner_trailing_stop_hit")):
                return (
                    self._as_et_timestamp_or_none(
                        plan.get("runner_trailing_stop_hit_time_et")
                    ),
                    self._as_float(plan.get("runner_trailing_stop_exit_price")),
                    "Official 1.0 ATR runner trail exit.",
                )
            if self._as_bool(plan.get("forced_eod_exit")):
                return eod_time, eod_price, "Official ATR runner remained open until EOD."
            official_time = self._as_et_timestamp_or_none(
                plan.get("final_checked_time_et")
            )
            official_price = self._as_float(plan.get("final_checked_price"))
            return (
                official_time or eod_time,
                official_price if official_price is not None else eod_price,
                "Official ATR runner remains open; marked at the latest completed bar.",
            )

        if method == "FIXED_1_5R_HARD_STOP":
            stop_price = self._as_float(
                plan.get("runner_initial_protective_stop")
            )
            if stop_price is None:
                stop_price = self._as_float(plan.get("runner_hard_stop"))
            hit = self._first_stop_hit(runner_bars, direction, stop_price)
            if hit is not None:
                return hit[0], stop_price, "Research scenario: fixed +1.5R runner stop."
            return eod_time, eod_price, "Fixed +1.5R stop not hit; EOD exit used."

        if method == "EOD_ONLY_EXIT":
            return eod_time, eod_price, "Research scenario: runner exits only at EOD."

        if method == "STOP_AFTER_2R_AT_1R":
            stop_price = self._as_float(plan.get("stop_after_2R"))
            hit = self._first_stop_hit(runner_bars, direction, stop_price)
            if hit is not None:
                return hit[0], stop_price, "Research scenario: +1R stop after 2R."
            return eod_time, eod_price, "No +1R stop hit; EOD exit used."

        if method.startswith("TWO_MIN_"):
            lookback = int(method.split("_")[2])
            hit = self._bar_low_high_trail_exit(runner_bars, direction, lookback)
            if hit is not None:
                return hit
            return eod_time, eod_price, f"No {lookback}-bar close trail hit; EOD exit used."

        if method == "ONE_POINT_FIVE_ATR_TRAIL":
            initial_protection = self._as_float(
                plan.get("runner_initial_protective_stop")
            )
            if initial_protection is None:
                initial_protection = self._as_float(plan.get("runner_hard_stop"))
            multiple = 1.5
            hit = self._atr_trail_exit(
                runner_bars,
                direction,
                initial_protection,
                multiple,
            )
            if hit is not None:
                return hit
            return eod_time, eod_price, f"No {multiple} ATR trail hit; EOD exit used."

        if method == "MEASURED_MOVE_EXIT":
            target = self._as_float(signal.get("measured_move_target"))
            hit = self._first_target_hit(runner_bars, direction, target)
            if hit is not None:
                return hit[0], target, "Measured move target reached."
            return eod_time, eod_price, "Measured move not reached; EOD exit used."

        if method == "MAX_FAVORABLE_EXIT":
            hit = self._max_favorable_exit(runner_bars, direction)
            if hit is not None:
                return hit
            return eod_time, eod_price, "No favorable bar data; EOD exit used."

        return eod_time, eod_price, "Unknown runner method; EOD exit used."

    def _trade_path_metrics(
        self,
        plan: dict[str, Any],
        bars: pd.DataFrame,
        *,
        detection_time: datetime,
    ) -> dict[str, Any]:
        """Measure official trade movement only through the simulated close."""
        if not self._as_bool(plan.get("trade_allowed")) or str(
            plan.get("paper_order_status", "")
        ).strip() != "PLANNED_ONLY":
            return {
                "max_favorable_R_before_loss": None,
                "max_adverse_R_before_close": None,
                "bars_until_stop": None,
                "minutes_until_stop": None,
                "reached_0_5R": False,
                "reached_1R": False,
                "reached_1_5R": False,
                "reached_2R": False,
                "trade_R": None,
                "max_favorable_price": None,
                "max_adverse_price": None,
            }

        signal_time = self._as_et_timestamp_or_none(plan.get("selected_signal_time_et"))
        prepared = self._prepare_bars(bars, signal_time)
        close_time = self._as_et_timestamp_or_none(
            plan.get("final_trade_close_time_et")
        )
        if close_time is None:
            close_time = self._as_et_timestamp_or_none(
                plan.get("final_checked_time_et")
            )
        if close_time is None:
            close_time = self._as_et_timestamp(detection_time)
        if not prepared.empty:
            prepared = prepared[prepared["date"] <= close_time].copy()
        risk_points = self._as_float(plan.get("risk_points"))
        entry_price = self._as_float(plan.get("entry_price"))
        path_stats = self._max_favorable_adverse(plan, prepared)
        max_favorable_r = self._as_float(path_stats.get("max_favorable_R")) or 0.0
        max_adverse_r = self._as_float(path_stats.get("max_adverse_R"))
        stop_time = self._as_et_timestamp_or_none(plan.get("selected_stop_hit_time_et"))
        if stop_time is None and "STOP" in str(plan.get("trade_close_reason_simulated", "")):
            stop_time = self._as_et_timestamp_or_none(
                plan.get("trade_close_time_simulated_et")
            )
        bars_until_stop = None
        minutes_until_stop = None
        if stop_time is not None and signal_time is not None:
            if not prepared.empty and "date" in prepared:
                bars_until_stop = len(prepared[prepared["date"] <= stop_time])
            minutes_until_stop = (stop_time - signal_time).total_seconds() / 60.0

        return {
            "max_favorable_R_before_loss": self._round_optional(max_favorable_r),
            "max_adverse_R_before_close": self._round_optional(max_adverse_r),
            "bars_until_stop": bars_until_stop,
            "minutes_until_stop": self._round_optional(minutes_until_stop),
            "reached_0_5R": bool(max_favorable_r >= 0.5),
            "reached_1R": bool(max_favorable_r >= 1.0),
            "reached_1_5R": bool(max_favorable_r >= 1.5)
            or self._as_bool(plan.get("target_1_5R_hit")),
            "reached_2R": bool(max_favorable_r >= 2.0)
            or self._as_bool(plan.get("target_2R_hit")),
            "trade_R": self._round_optional(
                (self._as_float(plan.get("final_total_pnl_simulated")) or 0.0)
                / self._simulation_risk(plan)
                if self._simulation_risk(plan) > 0
                else None
            ),
            "max_favorable_price": path_stats.get("max_favorable_price"),
            "max_adverse_price": path_stats.get("max_adverse_price"),
        }

    def _loss_classification(
        self,
        plan: dict[str, Any],
        metrics: dict[str, Any],
    ) -> dict[str, str]:
        """Classify selected paper-trade outcome for later review."""
        if not self._as_bool(plan.get("trade_allowed")) or str(
            plan.get("paper_order_status", "")
        ).strip() != "PLANNED_ONLY":
            return {
                "loss_classification": "SKIPPED_NOT_TRADED",
                "loss_classification_detail": str(
                    plan.get("skip_reason", "") or "Planner restriction"
                ),
            }

        pnl = self._as_float(plan.get("final_total_pnl_simulated"))
        reason = str(plan.get("trade_close_reason_simulated", "") or "")
        status = str(plan.get("final_trade_status", "") or "")
        forced = self._as_bool(plan.get("forced_eod_exit"))
        stop_hit = self._as_bool(plan.get("selected_stop_hit")) or "STOP" in reason
        bars_until_stop = self._as_float(metrics.get("bars_until_stop"))
        reached_0_5r = bool(metrics.get("reached_0_5R"))
        reached_1r = bool(metrics.get("reached_1R"))
        reached_1_5r = bool(metrics.get("reached_1_5R"))

        if status == "OPEN_BEFORE_EOD" or self._as_bool(plan.get("unresolved_after_eod")):
            label = "UNRESOLVED_SHOULD_NOT_HAPPEN"
            detail = "Trade is still open/unresolved in official paper plan."
        elif pnl is not None and abs(pnl) < 1e-9:
            label = "BREAKEVEN_AFTER_TARGET"
            detail = "Final simulated paper P/L is breakeven."
        elif pnl is not None and pnl > 0:
            if forced:
                label = "WIN_EOD_FORCE_EXIT"
                detail = "Paper trade was force-closed profitably at EOD."
            else:
                label = "WIN_TARGET_SCALEOUT"
                detail = "Paper trade closed profitably through target/scale-out logic."
        elif "BREAKEVEN" in reason:
            label = "BREAKEVEN_AFTER_TARGET"
            detail = "First target hit and remaining trade closed at breakeven."
        elif stop_hit:
            if bars_until_stop is not None and 1 <= bars_until_stop <= 3:
                label = "LOSS_IMMEDIATE_FAKEOUT"
                detail = "Stopped within one to three candles after entry."
            elif not reached_0_5r:
                label = "LOSS_NO_FOLLOW_THROUGH"
                detail = "Stopped before reaching 0.5R favorable movement."
            elif reached_1r and not reached_1_5r:
                label = "LOSS_REACHED_1R_THEN_FAILED"
                detail = "Reached 1R but not 1.5R before failing."
            elif reached_0_5r and not reached_1r:
                label = "LOSS_REACHED_0_5R_THEN_FAILED"
                detail = "Reached 0.5R but not 1R before failing."
            else:
                label = "LOSS_SLOW_FAILURE"
                detail = "Stopped after a slower failure pattern."
        elif pnl is not None and pnl < 0:
            label = "LOSS_SLOW_FAILURE"
            detail = "Final simulated paper P/L is negative."
        else:
            label = "UNRESOLVED_SHOULD_NOT_HAPPEN"
            detail = "Outcome could not be classified from official paper fields."

        return {
            "loss_classification": label,
            "loss_classification_detail": detail,
        }

    def _eod_validation_fields(
        self,
        plan: dict[str, Any],
        detection_time: datetime,
    ) -> dict[str, Any]:
        """Flag any official paper plan left open after the force-close cutoff."""
        detection = self._as_et_timestamp(detection_time)
        cutoff = self._force_close_timestamp(detection)
        after_cutoff = detection >= cutoff
        open_before_eod = str(plan.get("final_trade_status", "") or "") == "OPEN_BEFORE_EOD"
        unresolved = self._as_bool(plan.get("unresolved_after_eod"))
        failed = bool(after_cutoff and (open_before_eod or unresolved))
        notes = (
            "EOD_FINALIZATION_ERROR: trade remained open or unresolved after cutoff."
            if failed
            else "EOD validation passed or cutoff has not occurred yet."
        )
        return {
            "eod_finalization_check_passed": not failed,
            "eod_finalization_error": "EOD_FINALIZATION_ERROR" if failed else "",
            "eod_finalization_notes": notes,
        }

    def _momentum_score(self, direction: str, momentum: str) -> int:
        if not direction or momentum in {"NEUTRAL", "MIXED", "UNKNOWN", ""}:
            return 1
        return 2 if direction == momentum else 0

    def _range_score(
        self,
        range_atr: float | None,
    ) -> tuple[int, str, bool, bool]:
        if range_atr is None:
            return 0, "UNKNOWN", False, False
        if range_atr < 1.5:
            return 0, "VERY_SMALL", True, False
        if range_atr < 2.0:
            return 1, "SMALL", False, False
        if range_atr <= 3.5:
            return 2, "NORMAL", False, False
        if range_atr <= 4.5:
            return 1, "LARGE", False, False
        return 0, "VERY_LARGE", False, True

    def _breakout_score(self, row: dict[str, Any]) -> dict[str, Any]:
        direction = str(row.get("direction", "") or "").strip().upper()
        close = self._as_float(row.get("breakout_candle_close"))
        high = self._as_float(row.get("opening_range_high"))
        low = self._as_float(row.get("opening_range_low"))
        atr = self._as_float(row.get("atr_value"))
        close_location = self._as_float(row.get("breakout_close_location_percent"))
        if close_location is not None and close_location > 1:
            close_location = close_location / 100.0
        if direction == "LONG" and close is not None and high is not None:
            distance = close - high
        elif direction == "SHORT" and close is not None and low is not None:
            distance = low - close
        else:
            distance = None
        distance_atr = distance / atr if distance is not None and atr and atr > 0 else None
        positive = distance is not None and distance > 0
        strong_close = close_location is not None and close_location >= 0.75
        if positive and strong_close and (distance_atr is None or distance_atr >= 0.10):
            score = 2
            label = "STRONG_CLOSE_BEYOND_RANGE"
        elif positive:
            score = 1
            label = "MODEST_CLOSE_BEYOND_RANGE"
        else:
            score = 0
            label = "BARELY_VALID_BREAKOUT"
        return {
            "quality_breakout_score": score,
            "breakout_distance_points": self._round_optional(distance),
            "breakout_distance_atr_multiple": self._round_optional(distance_atr),
            "breakout_strength_label": label,
        }

    def _cross_market_score(
        self,
        symbol: str,
        direction: str,
        momentum_direction_by_symbol: dict[str, str],
    ) -> dict[str, Any]:
        confirming = 0
        conflicting = 0
        neutral = 0
        symbols = list(getattr(self.config, "futures_orb_symbols", ()) or [])
        for other_symbol in symbols:
            normalized = str(other_symbol).strip().upper()
            if normalized == symbol:
                continue
            momentum = str(momentum_direction_by_symbol.get(normalized, "NEUTRAL")).upper()
            if momentum == direction:
                confirming += 1
            elif momentum in {"LONG", "SHORT"}:
                conflicting += 1
            else:
                neutral += 1
        if confirming == 0 and conflicting == 0:
            score = 1
            label = "UNAVAILABLE_OR_NEUTRAL"
        elif confirming > conflicting and confirming >= neutral:
            score = 2
            label = "MAJORITY_CONFIRMING"
        elif conflicting > confirming and conflicting >= neutral:
            score = 0
            label = "MAJORITY_CONFLICTING"
        else:
            score = 1
            label = "MIXED_OR_NEUTRAL"
        return {
            "quality_cross_market_score": score,
            "cross_market_confirming_count": confirming,
            "cross_market_conflicting_count": conflicting,
            "cross_market_neutral_count": neutral,
            "cross_market_confirmation_score": score,
            "cross_market_confirmation_label": label,
        }

    def _risk_efficiency_score(self, row: dict[str, Any]) -> dict[str, Any]:
        window = int(self._as_float(row.get("orb_window_minutes")) or 0)
        if window == 15:
            risk = self._as_float(row.get("risk_1_5_atr_dollars"))
        else:
            risk = self._as_float(row.get("risk_2_0_atr_dollars"))
        cap = float(self.config.futures_orb_paper_risk_dollars_per_trade)
        ratio = risk / cap if risk is not None and cap > 0 else None
        if ratio is None:
            score = 0
            label = "UNKNOWN"
        elif ratio <= 0.75:
            score = 1
            label = "COMFORTABLY_WITHIN_CAP"
        else:
            score = 0
            label = "CLOSE_TO_CAP_OR_AWKWARD"
        return {
            "quality_risk_efficiency_score": score,
            "risk_efficiency_score": score,
            "risk_to_cap_ratio": self._round_optional(ratio),
            "risk_efficiency_label": label,
        }

    def _time_quality_score(self, row: dict[str, Any]) -> dict[str, Any]:
        signal_time = self._as_et_timestamp_or_none(row.get("breakout_candle_time"))
        minutes_after_open = None
        if signal_time is not None:
            session_start = pd.Timestamp(
                datetime.combine(
                    signal_time.date(),
                    time.fromisoformat(self.config.futures_orb_session_start),
                ),
                tz=EASTERN,
            )
            minutes_after_open = (signal_time - session_start).total_seconds() / 60.0
        if minutes_after_open is not None and 0 <= minutes_after_open <= 45:
            score = 1
            label = "CLEAN_EARLY_TRIGGER"
        else:
            score = 0
            label = "LATE_OR_UNKNOWN_TRIGGER"
        return {
            "quality_time_score": score,
            "time_quality_score": score,
            "trigger_minutes_after_open": self._round_optional(minutes_after_open),
            "time_quality_label": label,
        }

    def _scenario_row(
        self,
        date_text: str,
        name: str,
        dataframe: pd.DataFrame,
    ) -> dict[str, Any]:
        pnls = dataframe["final_total_pnl_simulated"].map(self._as_float) if not dataframe.empty else pd.Series(dtype=float)
        trade_rs = dataframe["trade_R"].map(self._as_float) if "trade_R" in dataframe else pd.Series(dtype=float)
        return {
            "date": date_text,
            "scenario_name": name,
            "selected_trade_count": len(dataframe),
            "selected_symbols": ",".join(dataframe.get("symbol", pd.Series(dtype=str)).astype(str).tolist()),
            "total_planned_risk": self._round_optional(
                dataframe.get("actual_risk_dollars", pd.Series(dtype=float)).map(self._as_float).sum()
                if not dataframe.empty
                else 0.0
            ),
            "total_pnl": self._round_optional(pnls.sum()),
            "total_R": self._round_optional(pd.Series(trade_rs).sum()),
            "wins": int(pnls.map(lambda value: value is not None and value > 0).sum()),
            "losses": int(pnls.map(lambda value: value is not None and value < 0).sum()),
            "breakeven_trades": int(
                pnls.map(lambda value: value is not None and abs(value) < 1e-9).sum()
            ),
            "forced_eod_exits": int(
                dataframe.get("forced_eod_exit", pd.Series(dtype=bool)).map(self._as_bool).sum()
            )
            if not dataframe.empty
            else 0,
            "notes": "Research-only scenario; actual paper selection unchanged.",
        }

    def _symbol_performance_row(
        self,
        symbol: str,
        trades: pd.DataFrame,
        date_text: str,
    ) -> dict[str, Any]:
        if trades.empty:
            return {
                **{column: None for column in SYMBOL_PERFORMANCE_COLUMNS},
                "symbol": symbol,
                "current_status": "ACTIVE",
                "status_reason": "No selected ORB paper trades yet.",
                "last_updated_date": date_text,
            }
        sorted_trades = self._sort_plans_by_time(trades)
        pnl = sorted_trades["final_total_pnl_simulated"].map(self._as_float).fillna(0.0)
        trade_r = sorted_trades["trade_R"].map(self._as_float).fillna(0.0)
        cumulative_pnl = pnl.cumsum()
        cumulative_r = trade_r.cumsum()
        drawdown_pnl = cumulative_pnl - cumulative_pnl.cummax()
        drawdown_r = cumulative_r - cumulative_r.cummax()
        avg_r = float(trade_r.mean()) if len(trade_r) else 0.0
        status, reason = self._research_status(len(sorted_trades), avg_r)
        return {
            "symbol": symbol,
            "total_selected_trades": len(sorted_trades),
            "wins": int((pnl > 0).sum()),
            "losses": int((pnl < 0).sum()),
            "breakeven_trades": int((pnl == 0).sum()),
            "forced_eod_exits": int(sorted_trades["forced_eod_exit"].map(self._as_bool).sum()),
            "win_rate": self._round_optional((pnl > 0).sum() / len(pnl)),
            "total_pnl": self._round_optional(pnl.sum()),
            "average_pnl": self._round_optional(pnl.mean()),
            "total_R": self._round_optional(trade_r.sum()),
            "average_R": self._round_optional(avg_r),
            "best_trade_pnl": self._round_optional(pnl.max()),
            "worst_trade_pnl": self._round_optional(pnl.min()),
            "max_drawdown_dollars": self._round_optional(drawdown_pnl.min()),
            "max_drawdown_R": self._round_optional(drawdown_r.min()),
            "last_5_trades_pnl": self._round_optional(pnl.tail(5).sum()),
            "last_10_trades_pnl": self._round_optional(pnl.tail(10).sum()),
            "last_5_average_R": self._round_optional(trade_r.tail(5).mean()),
            "last_10_average_R": self._round_optional(trade_r.tail(10).mean()),
            "best_orb_window": self._best_group(sorted_trades, "orb_window_minutes"),
            "worst_orb_window": self._worst_group(sorted_trades, "orb_window_minutes"),
            "best_stop_model": self._best_group(sorted_trades, "selected_stop_model"),
            "worst_stop_model": self._worst_group(sorted_trades, "selected_stop_model"),
            "current_status": status,
            "status_reason": reason,
            "last_updated_date": date_text,
        }

    def _research_status(self, trade_count: int, average_r: float) -> tuple[str, str]:
        if trade_count >= 30 and average_r < -0.20:
            return "DISABLED_RESEARCH_ONLY", "30+ trades and still strongly negative."
        if trade_count >= 20 and average_r < -0.20:
            return "PROBATION", "20+ trades and strongly negative expectancy."
        if trade_count >= 10 and average_r < 0:
            return "WATCH", "10+ trades and negative expectancy."
        return "ACTIVE", "Default research status; no actual symbol disablement."

    def _selected_plans(self, plans: pd.DataFrame) -> pd.DataFrame:
        if plans.empty:
            return plans.copy()
        return plans[plans.get("signal_id", pd.Series(dtype=str)).astype(str).str.strip() != ""].copy()

    def _allowed_plans(self, plans: pd.DataFrame) -> pd.DataFrame:
        selected = self._selected_plans(plans)
        if selected.empty or "paper_order_status" not in selected:
            return selected.iloc[0:0].copy()
        allowed = selected["paper_order_status"] == "PLANNED_ONLY"
        if "trade_allowed" in selected:
            allowed &= selected["trade_allowed"].map(self._as_bool)
        return selected[allowed].copy()

    def _sort_plans_by_time(self, plans: pd.DataFrame) -> pd.DataFrame:
        if plans.empty:
            return plans.copy()
        sorted_plans = plans.copy()
        sorted_plans["_sort_time"] = sorted_plans.get(
            "selected_signal_time_et",
            pd.Series(dtype=str),
        ).map(self._as_et_timestamp_or_none)
        sorted_plans["_sort_rank"] = sorted_plans.get(
            "chronological_rank",
            pd.Series(dtype=float),
        ).map(self._as_float)
        return sorted_plans.sort_values(
            ["_sort_time", "_sort_rank", "symbol"],
            na_position="last",
        ).drop(columns=["_sort_time", "_sort_rank"], errors="ignore")

    def _highest_quality(self, plans: pd.DataFrame) -> pd.DataFrame:
        if plans.empty:
            return plans
        sorted_plans = self._sort_plans_by_time(plans).copy()
        sorted_plans["_quality"] = sorted_plans["orb_quality_score"].map(
            self._as_float
        ).fillna(-1)
        return sorted_plans.sort_values(
            ["_quality", "selected_signal_time_et"],
            ascending=[False, True],
        ).head(1).drop(columns=["_quality"], errors="ignore")

    def _summary_empty_row(self, **values: Any) -> dict[str, Any]:
        row = {column: None for column in PAPER_DAILY_SUMMARY_COLUMNS}
        row.update(values)
        return row

    def _runner_empty_row(
        self,
        date_text: str,
        plan: dict[str, Any],
        method: str,
        official_total: float,
        notes: str,
        path_stats: dict[str, Any],
    ) -> dict[str, Any]:
        actual_risk = self._simulation_risk(plan)
        return {
            "date": date_text,
            "paper_plan_id": plan.get("paper_plan_id"),
            "symbol": plan.get("symbol"),
            "direction": plan.get("direction"),
            "entry_time_et": plan.get("selected_signal_time_et"),
            "entry_price": plan.get("entry_price"),
            "contracts": plan.get("contracts"),
            "actual_risk_dollars": plan.get("actual_risk_dollars"),
            "risk_points": plan.get("risk_points"),
            "runner_contracts": plan.get("runner_contracts"),
            "method_name": method,
            "method_exit_time_et": None,
            "method_exit_price": None,
            "runner_points": None,
            "runner_R": None,
            "runner_pnl": 0.0,
            "total_trade_pnl_with_method": self._round_optional(official_total),
            "total_trade_R_with_method": self._round_optional(
                official_total / actual_risk if actual_risk > 0 else None
            ),
            "method_notes": notes,
            **path_stats,
        }

    def _prepare_bars(
        self,
        bars: pd.DataFrame,
        start_time: pd.Timestamp | None,
    ) -> pd.DataFrame:
        if bars is None or bars.empty or "date" not in bars:
            return pd.DataFrame()
        dataframe = bars.copy()
        dataframe["date"] = pd.to_datetime(dataframe["date"], errors="coerce")
        if dataframe["date"].dt.tz is None:
            dataframe["date"] = dataframe["date"].dt.tz_localize(
                EASTERN,
                ambiguous="NaT",
                nonexistent="shift_forward",
            )
        else:
            dataframe["date"] = dataframe["date"].dt.tz_convert(EASTERN)
        for column in ("open", "high", "low", "close"):
            dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")
        dataframe = dataframe.dropna(subset=["date", "open", "high", "low", "close"])
        dataframe = dataframe.sort_values("date").reset_index(drop=True)
        dataframe = add_average_true_range(
            dataframe,
            int(self.config.futures_orb_atr_period),
        )
        if start_time is not None:
            dataframe = dataframe[dataframe["date"] >= start_time]
        return dataframe.reset_index(drop=True)

    def _max_favorable_adverse(
        self,
        plan: dict[str, Any],
        bars: pd.DataFrame,
    ) -> dict[str, Any]:
        entry = self._as_float(plan.get("entry_price"))
        risk_points = self._as_float(plan.get("risk_points"))
        direction = str(plan.get("direction", "") or "").upper()
        empty = {
            "max_favorable_price": None,
            "max_favorable_time_et": None,
            "max_favorable_R": None,
            "max_adverse_price": None,
            "max_adverse_time_et": None,
            "max_adverse_R": None,
        }
        if bars.empty or entry is None or not risk_points or risk_points <= 0:
            return empty
        if direction == "LONG":
            favorable_index = (bars["high"] - entry).idxmax()
            adverse_index = (entry - bars["low"]).idxmax()
            favorable_price = float(bars.loc[favorable_index, "high"])
            adverse_price = float(bars.loc[adverse_index, "low"])
            favorable_points = favorable_price - entry
            adverse_points = entry - adverse_price
        else:
            favorable_index = (entry - bars["low"]).idxmax()
            adverse_index = (bars["high"] - entry).idxmax()
            favorable_price = float(bars.loc[favorable_index, "low"])
            adverse_price = float(bars.loc[adverse_index, "high"])
            favorable_points = entry - favorable_price
            adverse_points = adverse_price - entry
        return {
            "max_favorable_price": self._round_optional(favorable_price),
            "max_favorable_time_et": self._timestamp_text(
                bars.loc[favorable_index, "date"]
            ),
            "max_favorable_R": self._round_optional(favorable_points / risk_points),
            "max_adverse_price": self._round_optional(adverse_price),
            "max_adverse_time_et": self._timestamp_text(
                bars.loc[adverse_index, "date"]
            ),
            "max_adverse_R": self._round_optional(adverse_points / risk_points),
        }

    def _first_stop_hit(
        self,
        bars: pd.DataFrame,
        direction: str,
        stop_price: float | None,
    ) -> tuple[pd.Timestamp, float] | None:
        if stop_price is None:
            return None
        for _, bar in bars.iterrows():
            if direction == "LONG" and float(bar["low"]) <= stop_price:
                return self._as_et_timestamp(bar["date"]), stop_price
            if direction == "SHORT" and float(bar["high"]) >= stop_price:
                return self._as_et_timestamp(bar["date"]), stop_price
        return None

    def _first_target_hit(
        self,
        bars: pd.DataFrame,
        direction: str,
        target_price: float | None,
    ) -> tuple[pd.Timestamp, float] | None:
        if target_price is None:
            return None
        for _, bar in bars.iterrows():
            if direction == "LONG" and float(bar["high"]) >= target_price:
                return self._as_et_timestamp(bar["date"]), target_price
            if direction == "SHORT" and float(bar["low"]) <= target_price:
                return self._as_et_timestamp(bar["date"]), target_price
        return None

    def _bar_low_high_trail_exit(
        self,
        bars: pd.DataFrame,
        direction: str,
        lookback: int,
    ) -> tuple[pd.Timestamp, float, str] | None:
        if len(bars) <= lookback:
            return None
        for index in range(lookback, len(bars)):
            prior = bars.iloc[index - lookback]
            current = bars.iloc[index]
            if direction == "LONG":
                threshold = float(prior["low"])
                if float(current["close"]) < threshold:
                    return (
                        self._as_et_timestamp(current["date"]),
                        float(current["close"]),
                        f"Closed below prior {lookback}-bar low.",
                    )
            else:
                threshold = float(prior["high"])
                if float(current["close"]) > threshold:
                    return (
                        self._as_et_timestamp(current["date"]),
                        float(current["close"]),
                        f"Closed above prior {lookback}-bar high.",
                    )
        return None

    def _atr_trail_exit(
        self,
        bars: pd.DataFrame,
        direction: str,
        initial_protection_stop: float | None,
        multiple: float,
    ) -> tuple[pd.Timestamp, float, str] | None:
        """Simulate a close-based dynamic ATR trail on completed bars."""
        if initial_protection_stop is None or bars.empty:
            return None
        trail = float(initial_protection_stop)
        for _, bar in bars.iterrows():
            atr = self._as_float(bar.get("atr"))
            close = self._as_float(bar.get("close"))
            if atr is None or atr <= 0 or close is None:
                continue
            _candidate, trail = ratchet_atr_trailing_stop(
                direction=direction,
                previous_stop=trail,
                minimum_protection_stop=float(initial_protection_stop),
                completed_bar_close=close,
                atr=atr,
                atr_multiplier=multiple,
            )
            if direction == "LONG" and float(bar["low"]) <= trail:
                return (
                    self._as_et_timestamp(bar["date"]),
                    trail,
                    f"Dynamic {multiple} ATR trail hit on a completed 2-minute bar.",
                )
            if direction == "SHORT" and float(bar["high"]) >= trail:
                return (
                    self._as_et_timestamp(bar["date"]),
                    trail,
                    f"Dynamic {multiple} ATR trail hit on a completed 2-minute bar.",
                )
        return None

    def _max_favorable_exit(
        self,
        bars: pd.DataFrame,
        direction: str,
    ) -> tuple[pd.Timestamp, float, str] | None:
        if bars.empty:
            return None
        if direction == "LONG":
            index = bars["high"].idxmax()
            price = float(bars.loc[index, "high"])
        else:
            index = bars["low"].idxmin()
            price = float(bars.loc[index, "low"])
        return (
            self._as_et_timestamp(bars.loc[index, "date"]),
            price,
            "Research best-case max favorable exit.",
        )

    def _directional_points(
        self,
        direction: str,
        entry_price: float | None,
        exit_price: float | None,
    ) -> float | None:
        if entry_price is None or exit_price is None:
            return None
        return exit_price - entry_price if direction == "LONG" else entry_price - exit_price

    def _best_group(self, dataframe: pd.DataFrame, group_column: str) -> Any:
        if dataframe.empty or group_column not in dataframe:
            return None
        grouped = dataframe.groupby(group_column)["trade_R"].apply(
            lambda values: pd.to_numeric(values, errors="coerce").mean()
        )
        if grouped.empty:
            return None
        return grouped.idxmax()

    def _worst_group(self, dataframe: pd.DataFrame, group_column: str) -> Any:
        if dataframe.empty or group_column not in dataframe:
            return None
        grouped = dataframe.groupby(group_column)["trade_R"].apply(
            lambda values: pd.to_numeric(values, errors="coerce").mean()
        )
        if grouped.empty:
            return None
        return grouped.idxmin()

    def _count_reason(self, dataframe: pd.DataFrame, reason: str) -> int:
        if dataframe.empty or "trade_close_reason_simulated" not in dataframe:
            return 0
        return int(
            (
                dataframe["trade_close_reason_simulated"].astype(str).str.upper()
                == reason.upper()
            ).sum()
        )

    def _quality_bucket(self, score: int | float) -> str:
        if score >= 8:
            return "A"
        if score >= 6:
            return "B"
        if score >= 4:
            return "C"
        return "D"

    def _force_close_timestamp(self, reference: datetime | pd.Timestamp) -> pd.Timestamp:
        timestamp = self._as_et_timestamp(reference)
        close_time = time.fromisoformat(self.config.futures_orb_force_close_time_et)
        return pd.Timestamp(datetime.combine(timestamp.date(), close_time), tz=EASTERN)

    def _rolling_performance_path(self, output_dir: Path) -> Path:
        return output_dir / "futures_orb_symbol_performance.csv"

    def _write_csv(self, path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=columns).reindex(columns=columns).to_csv(
            path,
            index=False,
        )

    def _read_csv(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    def _simulation_risk(self, plan: dict[str, Any]) -> float:
        """Return the simulation-owned immutable risk denominator."""
        return (
            self._as_float(plan.get("simulation_initial_risk"))
            or self._as_float(plan.get("actual_risk_dollars"))
            or 0.0
        )

    @staticmethod
    def _as_float(value: Any) -> float | None:
        if value is None:
            return None
        numeric = pd.to_numeric(value, errors="coerce")
        if pd.isna(numeric):
            return None
        return float(numeric)

    @staticmethod
    def _as_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        text = str(value).strip().lower()
        return text in {"true", "1", "yes", "y"}

    @staticmethod
    def _as_et_timestamp(value: Any) -> pd.Timestamp:
        timestamp = FuturesORBResearchReporter._as_et_timestamp_or_none(value)
        if timestamp is None:
            return pd.Timestamp.now(tz=EASTERN)
        return timestamp

    @staticmethod
    def _as_et_timestamp_or_none(value: Any) -> pd.Timestamp | None:
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        text = str(value).strip()
        if not text or text == "UNKNOWN_STOP_TIME":
            return None
        timestamp = pd.Timestamp(text)
        if pd.isna(timestamp):
            return None
        if timestamp.tzinfo is None:
            return timestamp.tz_localize(EASTERN)
        return timestamp.tz_convert(EASTERN)

    @staticmethod
    def _timestamp_text(value: Any) -> str | None:
        timestamp = FuturesORBResearchReporter._as_et_timestamp_or_none(value)
        return timestamp.isoformat() if timestamp is not None else None

    @staticmethod
    def _round_optional(value: Any) -> float | None:
        numeric = FuturesORBResearchReporter._as_float(value)
        return round(numeric, 6) if numeric is not None else None
