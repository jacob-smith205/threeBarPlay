"""MNQ/MYM full-day Futures ORB shadow planning and performance reporting.

This adapter deliberately reuses the official Futures ORB paper simulator so
the priority ladder, stop mapping, scale-outs, breakeven move, and ATR runner
stay identical. Its inputs and outputs are isolated from the MES/M2K official
planner and it has no reference to the IBKR order API.
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import ScannerConfig
from futures_orb_detector import FUTURES_ORB_SIGNAL_CSV_COLUMNS
from futures_orb_paper_planner import FuturesORBPaperTradePlanner
from futures_orb_research import (
    exclude_lookahead_conflicted_rows,
    lookahead_conflicted_signal_ids,
)


SHADOW_MODE = "SHADOW_ONLY"


class FuturesORBShadowPlanner:
    """Create separate full-day MNQ/MYM hypothetical plans and statistics."""

    def __init__(
        self,
        config: ScannerConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

    def create_daily_files(
        self,
        *,
        signal_path: Path,
        outcome_path: Path,
        output_dir: Path,
        detection_time: datetime,
        bars_by_signal_id: dict[str, pd.DataFrame],
        account_net_liquidation: float | None = None,
        account_value_timestamp: datetime | None = None,
    ) -> Path:
        """Run the existing planner on shadow symbols only and save isolation logs."""
        output_dir.mkdir(parents=True, exist_ok=True)
        date_text = detection_time.strftime("%Y%m%d")
        shadow_path = output_dir / f"futures_orb_shadow_trade_plans_{date_text}_all.csv"
        symbols = {symbol.upper() for symbol in self.config.futures_orb_shadow_symbols}

        signals = self._read_csv(signal_path)
        if not signals.empty and "symbol" in signals:
            signals = signals[
                signals["symbol"].astype(str).str.upper().isin(symbols)
            ].copy()
        base_dir = (
            output_dir.parent if output_dir.name.startswith("data_") else output_dir
        )
        conflicted_signal_ids = lookahead_conflicted_signal_ids(base_dir)
        signals, excluded_signals = exclude_lookahead_conflicted_rows(
            signals,
            conflicted_signal_ids,
        )
        if excluded_signals:
            self.logger.warning(
                "Excluded %s lookahead-conflicted Futures ORB signal row(s) "
                "from shadow planning; historical CSVs were not modified.",
                excluded_signals,
            )
        signal_ids = set(signals.get("signal_id", pd.Series(dtype=str)).dropna().astype(str))
        outcomes = self._read_csv(outcome_path)
        if not outcomes.empty and "signal_id" in outcomes:
            outcomes = outcomes[outcomes["signal_id"].astype(str).isin(signal_ids)].copy()

        risk_percent = float(self.config.futures_orb_risk_percent_per_trade)
        has_ibkr_snapshot = (
            account_net_liquidation is not None
            and account_net_liquidation > 0
            and account_value_timestamp is not None
        )
        fallback_account_value = (
            float(self.config.futures_orb_paper_risk_dollars_per_trade)
            / risk_percent
        )
        sizing_account_value = (
            float(account_net_liquidation)
            if has_ibkr_snapshot
            else fallback_account_value
        )
        sizing_source = "IBKR_NETLIQ" if has_ibkr_snapshot else "RESEARCH_FALLBACK"
        risk_budget = sizing_account_value * risk_percent
        max_open_risk_percent = float(self.config.futures_orb_max_open_risk_percent)
        max_open_risk_dollars = sizing_account_value * max_open_risk_percent

        shadow_config = replace(
            self.config,
            futures_orb_research_symbols=tuple(symbols),
            futures_orb_symbols=tuple(symbols),
            futures_orb_paper_active_symbols=tuple(symbols),
            futures_orb_paper_allowed_symbols=tuple(symbols),
            futures_orb_paper_risk_dollars_per_trade=risk_budget,
            futures_orb_paper_max_total_open_risk_dollars=max_open_risk_dollars,
            futures_orb_max_open_risk_percent=max_open_risk_percent,
            futures_orb_paper_max_trades_per_day=max(1, len(symbols)),
            enable_futures_orb_paper_order_placement=False,
        )

        with tempfile.TemporaryDirectory(prefix="orb_shadow_") as temporary:
            temporary_dir = Path(temporary)
            temporary_signal = temporary_dir / signal_path.name
            temporary_outcome = temporary_dir / outcome_path.name
            signals.reindex(columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS).to_csv(
                temporary_signal, index=False
            )
            outcomes.to_csv(temporary_outcome, index=False)
            planner_result = FuturesORBPaperTradePlanner(
                shadow_config,
                self.logger,
            ).create_daily_plan_files(
                signal_path=temporary_signal,
                outcome_path=temporary_outcome,
                output_dir=temporary_dir,
                detection_time=detection_time,
                bars_2min_by_signal_id={
                    signal_id: bars
                    for signal_id, bars in bars_by_signal_id.items()
                    if signal_id in signal_ids
                },
                official_net_liquidation=sizing_account_value,
                official_account_value_timestamp=(
                    account_value_timestamp if has_ibkr_snapshot else None
                ),
            )
            plans = self._read_csv(planner_result.plan_path)

        if not plans.empty and "symbol" in plans:
            plans = plans[plans["symbol"].astype(str).str.upper().isin(symbols)].copy()
        plans["account_net_liquidation_for_sizing"] = sizing_account_value
        plans["account_value_timestamp"] = (
            account_value_timestamp.isoformat() if has_ibkr_snapshot else None
        )
        plans["official_sizing_source"] = sizing_source
        plans["sizing_source"] = sizing_source
        plans["official_execution_comparable"] = False
        plans["risk_budget"] = risk_budget
        plans["max_open_risk_percent"] = max_open_risk_percent
        plans["max_total_open_risk_dollars"] = max_open_risk_dollars
        shadow_fields = pd.DataFrame(
            {
                "mode": SHADOW_MODE,
                "broker_order_allowed": False,
                "consumes_official_risk": False,
                "consumes_official_trade_slot": False,
                "hypothetical_account_net_liquidation": sizing_account_value,
                "hypothetical_risk_budget": risk_budget,
            },
            index=plans.index,
        )
        plans = pd.concat(
            [plans.drop(columns=list(shadow_fields.columns), errors="ignore"), shadow_fields],
            axis=1,
        )
        plans.to_csv(shadow_path, index=False)

        self._write_daily_summary(plans, output_dir, date_text)
        self._write_symbol_performance(output_dir)
        print(
            "Futures ORB shadow plans: "
            f"{len(plans)} row(s), symbols={', '.join(sorted(symbols))}, "
            "broker orders=False."
        )
        return shadow_path

    def _write_daily_summary(
        self,
        plans: pd.DataFrame,
        output_dir: Path,
        date_text: str,
    ) -> None:
        active = self._active_shadow_rows(plans)
        summary = self._performance_rows(active)
        if summary.empty:
            summary = pd.DataFrame(
                columns=[
                    "symbol", "shadow_trade_count", "wins", "losses",
                    "breakevens", "win_rate", "total_R", "average_R",
                    "total_hypothetical_pnl", "average_pnl", "latest_date",
                ]
            )
        summary.insert(0, "date", datetime.strptime(date_text, "%Y%m%d").date())
        summary.to_csv(
            output_dir / f"futures_orb_shadow_daily_summary_{date_text}.csv",
            index=False,
        )

    def _write_symbol_performance(self, output_dir: Path) -> None:
        base_dir = output_dir.parent if output_dir.name.startswith("data_") else output_dir
        files = sorted(base_dir.glob("data_*/futures_orb_shadow_trade_plans_*_all.csv"))
        if not files:
            files = sorted(output_dir.glob("futures_orb_shadow_trade_plans_*_all.csv"))
        frames = [self._read_csv(path) for path in files]
        frames = [frame for frame in frames if not frame.empty]
        all_plans = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        conflicted_signal_ids = lookahead_conflicted_signal_ids(base_dir)
        all_plans, excluded_count = exclude_lookahead_conflicted_rows(
            all_plans,
            conflicted_signal_ids,
        )
        if excluded_count:
            self.logger.warning(
                "Excluded %s lookahead-conflicted Futures ORB shadow plan "
                "row(s) from cumulative research performance; historical CSVs "
                "were not modified.",
                excluded_count,
            )
        performance = self._performance_rows(self._active_shadow_rows(all_plans))
        performance.to_csv(
            output_dir / "futures_orb_shadow_symbol_performance.csv",
            index=False,
        )

    def _performance_rows(self, plans: pd.DataFrame) -> pd.DataFrame:
        columns = [
            "symbol", "shadow_trade_count", "wins", "losses", "breakevens",
            "win_rate", "total_R", "average_R", "total_hypothetical_pnl",
            "average_pnl", "max_drawdown_R", "max_drawdown_dollars", "last_5_R",
            "last_10_R", "best_window", "worst_window", "best_stop_model",
            "latest_date",
        ]
        if plans.empty:
            return pd.DataFrame(columns=columns)
        working = plans.copy()
        working["_pnl"] = pd.to_numeric(
            working.get("final_total_pnl_simulated"), errors="coerce"
        ).fillna(0.0)
        risk_source = (
            working["simulation_initial_risk"]
            if "simulation_initial_risk" in working.columns
            else working.get("actual_risk_dollars")
        )
        risk = pd.to_numeric(risk_source, errors="coerce")
        working["_R"] = working["_pnl"] / risk.where(risk > 0)
        working["_date"] = pd.to_datetime(working.get("date"), errors="coerce")
        rows: list[dict[str, Any]] = []
        for symbol, group in working.sort_values("_date").groupby("symbol"):
            r_values = group["_R"].fillna(0.0)
            pnl_values = group["_pnl"].fillna(0.0)
            cumulative_r = r_values.cumsum()
            cumulative_pnl = pnl_values.cumsum()
            by_window = group.groupby("orb_window_minutes")["_R"].mean()
            stop_models = group.groupby("selected_stop_model")["_R"].mean()
            wins = int((pnl_values > 0).sum())
            losses = int((pnl_values < 0).sum())
            breakevens = int((pnl_values == 0).sum())
            count = len(group)
            rows.append(
                {
                    "symbol": symbol,
                    "shadow_trade_count": count,
                    "wins": wins,
                    "losses": losses,
                    "breakevens": breakevens,
                    "win_rate": wins / count if count else 0.0,
                    "total_R": r_values.sum(),
                    "average_R": r_values.mean(),
                    "total_hypothetical_pnl": pnl_values.sum(),
                    "average_pnl": pnl_values.mean(),
                    "max_drawdown_R": (cumulative_r.cummax() - cumulative_r).max(),
                    "max_drawdown_dollars": (
                        cumulative_pnl.cummax() - cumulative_pnl
                    ).max(),
                    "last_5_R": r_values.tail(5).sum(),
                    "last_10_R": r_values.tail(10).sum(),
                    "best_window": by_window.idxmax() if not by_window.empty else None,
                    "worst_window": by_window.idxmin() if not by_window.empty else None,
                    "best_stop_model": (
                        stop_models.idxmax() if not stop_models.empty else None
                    ),
                    "latest_date": group["_date"].max(),
                }
            )
        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def _active_shadow_rows(plans: pd.DataFrame) -> pd.DataFrame:
        if plans.empty:
            return plans
        if "paper_order_status" not in plans:
            return plans
        return plans[plans["paper_order_status"].astype(str) == "PLANNED_ONLY"].copy()

    @staticmethod
    def _read_csv(path: Path) -> pd.DataFrame:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
            return pd.DataFrame()
