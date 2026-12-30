"""Coordinate Bull Flag / Bear Flag monitoring and daily CSV ledgers.

This module is intentionally separate from the existing 3-Bar / 4-Bar Play
monitor. It uses the finalized stock watchlist and scanner direction bias, then
delegates all flag pattern decisions to ``FlagSetupDetector``. It never creates
paper trade plans and never places orders.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from config import DELAYED_DATA_MINUTES, STOCK_OUTCOME_TRACKING_END_TIME, USE_DELAYED_DATA_TEST_MODE, dated_output_dir
from data_manager import IBDataManager
from flag_setup_detector import (
    FLAG_SETUP_DIAGNOSTIC_CSV_COLUMNS,
    FLAG_SETUP_SIGNAL_CSV_COLUMNS,
    STRATEGY_NAME,
    FlagSetupDetector,
    FlagSetupDiagnostic,
    FlagSetupSignal,
)


@dataclass(frozen=True, slots=True)
class FlagSignalSaveResult:
    """Counts and path produced by duplicate-aware flag signal persistence."""

    daily_path: Path
    new_signal_count: int
    duplicate_signal_count: int
    daily_signal_count: int


@dataclass(frozen=True, slots=True)
class FlagDiagnosticSaveResult:
    """Counts and path produced by duplicate-aware diagnostic persistence."""

    daily_path: Path
    generated_count: int
    new_unique_count: int
    duplicate_count: int
    daily_diagnostic_count: int


@dataclass(frozen=True, slots=True)
class FlagOutcomeSaveResult:
    """Counts and path produced while updating flag outcome tracking."""

    daily_path: Path
    outcomes_checked: int
    new_outcomes_created: int
    unresolved_outcomes_updated: int
    target_hit_count: int
    stop_hit_count: int
    measured_move_hit_count: int
    unresolved_count: int
    daily_outcome_count: int


@dataclass(frozen=True, slots=True)
class FlagTickerMonitorResult:
    """Bars, signals, and diagnostics produced for one finalized ticker."""

    total_bar_count: int
    session_bar_count: int
    session_bars: pd.DataFrame
    signals: list[FlagSetupSignal]
    diagnostics: list[FlagSetupDiagnostic]


@dataclass(frozen=True, slots=True)
class FlagSetupOutcome:
    """Evaluation-only outcome row for one detected Bull/Bear Flag setup."""

    flag_setup_id: str
    date: str
    symbol: str
    direction: str
    strategy_name: str
    setup_type: str
    breakout_time: datetime
    entry_price: float
    stop_a: float
    stop_b: float
    target_1_5R_stop_a: float
    target_2R_stop_a: float
    target_1_5R_stop_b: float
    target_2R_stop_b: float
    measured_move_target: float
    outcome_stop_a: str
    outcome_stop_b: str
    outcome_1_5R_stop_a: str
    outcome_2R_stop_a: str
    outcome_1_5R_stop_b: str
    outcome_2R_stop_b: str
    outcome_measured_move: str
    first_outcome: str
    first_outcome_time: datetime | None
    max_favorable_R_stop_a: float | None
    max_adverse_R_stop_a: float | None
    max_favorable_R_stop_b: float | None
    max_adverse_R_stop_b: float | None
    final_price_checked: float | None
    final_time_checked: datetime | None
    stop_a_result_1_5r: str = "UNRESOLVED"
    stop_a_result_2r: str = "UNRESOLVED"
    stop_b_result_1_5r: str = "UNRESOLVED"
    stop_b_result_2r: str = "UNRESOLVED"
    stop_a_terminal_time: str | None = None
    stop_b_terminal_time: str | None = None
    stop_a_1_5r_time: str | None = None
    stop_b_1_5r_time: str | None = None
    stop_a_bars_checked: int = 0
    stop_b_bars_checked: int = 0
    stop_a_last_checked: str | None = None
    stop_b_last_checked: str | None = None
    stop_a_data_status: str = "PENDING"
    stop_b_data_status: str = "PENDING"

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for timestamp_field in (
            "breakout_time",
            "first_outcome_time",
            "final_time_checked",
        ):
            value = row[timestamp_field]
            row[timestamp_field] = value.isoformat() if value is not None else None
        return row


FLAG_SETUP_OUTCOME_CSV_COLUMNS = [
    field.name for field in fields(FlagSetupOutcome)
]


class FlagSetupMonitor:
    """Monitor finalized stock watchlist tickers for Bull/Bear Flags only."""

    def __init__(
        self,
        scanner_config,
        logger: logging.Logger | None = None,
        detector: FlagSetupDetector | None = None,
    ) -> None:
        """Create a signal-only flag monitor with its own detector."""
        self.scanner_config = scanner_config
        self.logger = logger or logging.getLogger(__name__)
        self.detector = detector or FlagSetupDetector(scanner_config, self.logger)

    async def monitor_tickers(
        self,
        tickers: Iterable[str],
        data_manager: IBDataManager,
        *,
        scanner_directions: Mapping[str, str] | None = None,
        detection_time: datetime | None = None,
    ) -> dict[str, int]:
        """Evaluate finalized stock tickers and update flag CSV ledgers."""
        normalized_tickers = self._normalize_tickers(tickers)
        normalized_directions = {
            str(ticker).strip().upper(): str(direction).strip().upper()
            for ticker, direction in (scanner_directions or {}).items()
        }
        market_timezone = ZoneInfo(data_manager.scanner_config.market_timezone)
        resolved_detection_time = detection_time or datetime.now(market_timezone)
        if resolved_detection_time.tzinfo is None:
            resolved_detection_time = resolved_detection_time.replace(
                tzinfo=market_timezone
            )
        else:
            resolved_detection_time = resolved_detection_time.astimezone(
                market_timezone
            )

        print("Flag setup detection status: active; signals are logged only.")
        print("Flag paper trade planning status: not connected.")
        print("Flag order placement status: disabled.")
        print(f"Flag monitor ticker count: {len(normalized_tickers)}")

        signals: list[FlagSetupSignal] = []
        diagnostics: list[FlagSetupDiagnostic] = []
        bar_counts: dict[str, int] = {}
        session_bars_by_ticker: dict[str, pd.DataFrame] = {}

        for ticker in normalized_tickers:
            ticker_result = await self._evaluate_ticker(
                ticker,
                data_manager,
                resolved_detection_time,
                bias_direction=normalized_directions.get(ticker, "UNKNOWN"),
            )
            bar_counts[ticker] = ticker_result.session_bar_count
            session_bars_by_ticker[ticker] = ticker_result.session_bars
            signals.extend(ticker_result.signals)
            diagnostics.extend(ticker_result.diagnostics)

        output_dir = data_manager.scanner_config.output_dir
        signal_save_result = self._save_signals(
            signals=signals,
            detection_time=resolved_detection_time,
            output_dir=output_dir,
        )
        diagnostic_save_result = self._save_diagnostics(
            diagnostics=diagnostics,
            detection_time=resolved_detection_time,
            output_dir=output_dir,
        )
        outcome_save_result = self._update_outcomes(
            signal_daily_path=signal_save_result.daily_path,
            session_bars_by_ticker=session_bars_by_ticker,
            detection_time=resolved_detection_time,
            output_dir=output_dir,
        )

        self._print_signal_summary(signal_save_result, detected_count=len(signals))
        self._print_diagnostic_summary(diagnostic_save_result)
        self._print_outcome_summary(outcome_save_result)
        return bar_counts

    async def _evaluate_ticker(
        self,
        ticker: str,
        data_manager: IBDataManager,
        detection_time: datetime,
        *,
        bias_direction: str,
    ) -> FlagTickerMonitorResult:
        """Fetch bars, isolate completed RTH bars, and run flag detection."""
        print(
            f"Monitoring {ticker} for Bull Flag / Bear Flag setup "
            f"(scanner direction: {bias_direction})."
        )
        try:
            bars = await data_manager.get_stock_bars(
                ticker,
                use_rth=False,
                duration=data_manager.scanner_config.monitor_duration,
            )
        except Exception as exc:
            self.logger.warning(
                "Could not retrieve flag monitor bars for %s: %s", ticker, exc
            )
            print(f"{ticker}: could not retrieve recent 5-minute bars - {exc}")
            fallback_result = self.detector.detect(
                ticker,
                pd.DataFrame(),
                bias_direction=bias_direction,
                detection_time=detection_time,
            )
            return FlagTickerMonitorResult(
                total_bar_count=0,
                session_bar_count=0,
                session_bars=pd.DataFrame(),
                signals=[],
                diagnostics=list(fallback_result.diagnostics),
            )

        total_bar_count = 0 if bars.empty else len(bars)
        try:
            session_bars = data_manager.filter_completed_current_session_bars(
                bars,
                detection_time,
            )
        except Exception as exc:
            self.logger.warning("Could not filter flag bars for %s: %s", ticker, exc)
            print(f"{ticker}: flag setup-bar filtering failed - {exc}")
            fallback_result = self.detector.detect(
                ticker,
                pd.DataFrame(),
                bias_direction=bias_direction,
                detection_time=detection_time,
            )
            return FlagTickerMonitorResult(
                total_bar_count=total_bar_count,
                session_bar_count=0,
                session_bars=pd.DataFrame(),
                signals=[],
                diagnostics=list(fallback_result.diagnostics),
            )

        self._log_bar_debug(
            ticker=ticker,
            total_bar_count=total_bar_count,
            session_bars=session_bars,
        )

        try:
            result = self.detector.detect(
                ticker,
                session_bars,
                bias_direction=bias_direction,
                detection_time=detection_time,
            )
        except Exception as exc:
            self.logger.warning("Could not evaluate flag setup for %s: %s", ticker, exc)
            print(f"{ticker}: flag setup evaluation failed - {exc}")
            return FlagTickerMonitorResult(
                total_bar_count=total_bar_count,
                session_bar_count=len(session_bars),
                session_bars=session_bars,
                signals=[],
                diagnostics=[],
            )

        if result.signals:
            print(f"{ticker}: detected {len(result.signals)} Bull/Bear Flag signal(s).")
        else:
            print(f"{ticker}: no Bull/Bear Flag setup detected.")

        return FlagTickerMonitorResult(
            total_bar_count=total_bar_count,
            session_bar_count=len(session_bars),
            session_bars=session_bars,
            signals=list(result.signals),
            diagnostics=list(result.diagnostics),
        )

    def _save_signals(
        self,
        *,
        signals: list[FlagSetupSignal],
        detection_time: datetime,
        output_dir: Path,
    ) -> FlagSignalSaveResult:
        """Append new flag signals to today's daily signal ledger only."""
        output_dir = dated_output_dir(output_dir, detection_time)
        output_dir.mkdir(parents=True, exist_ok=True)
        daily_path = output_dir / (
            f"flag_setup_signals_{detection_time.strftime('%Y%m%d')}_all.csv"
        )

        daily_dataframe = self._read_signal_csv(daily_path)
        existing_ids = set(daily_dataframe["flag_setup_id"].dropna().astype(str))
        new_signals: list[FlagSetupSignal] = []
        seen_ids = set(existing_ids)
        for signal in signals:
            if signal.flag_setup_id in seen_ids:
                continue
            seen_ids.add(signal.flag_setup_id)
            new_signals.append(signal)

        new_dataframe = pd.DataFrame(
            [signal.as_dict() for signal in new_signals],
            columns=FLAG_SETUP_SIGNAL_CSV_COLUMNS,
        )
        daily_dataframe = pd.concat(
            (daily_dataframe, new_dataframe),
            ignore_index=True,
        )
        if daily_dataframe.empty:
            daily_dataframe = pd.DataFrame(columns=FLAG_SETUP_SIGNAL_CSV_COLUMNS)
        else:
            daily_dataframe = daily_dataframe.dropna(subset=["flag_setup_id"])
            daily_dataframe = daily_dataframe.drop_duplicates(
                subset=["flag_setup_id"],
                keep="first",
            ).reindex(columns=FLAG_SETUP_SIGNAL_CSV_COLUMNS)
        daily_dataframe.to_csv(daily_path, index=False)

        duplicate_count = len(signals) - len(new_signals)
        return FlagSignalSaveResult(
            daily_path=daily_path,
            new_signal_count=len(new_signals),
            duplicate_signal_count=duplicate_count,
            daily_signal_count=len(daily_dataframe),
        )

    def _save_diagnostics(
        self,
        *,
        diagnostics: list[FlagSetupDiagnostic],
        detection_time: datetime,
        output_dir: Path,
    ) -> FlagDiagnosticSaveResult:
        """Append only unseen flag diagnostic rows to today's ledger."""
        output_dir = dated_output_dir(output_dir, detection_time)
        output_dir.mkdir(parents=True, exist_ok=True)
        daily_path = output_dir / (
            f"flag_setup_diagnostics_{detection_time.strftime('%Y%m%d')}_all.csv"
        )
        run_dataframe = pd.DataFrame(
            [diagnostic.as_dict() for diagnostic in diagnostics],
            columns=FLAG_SETUP_DIAGNOSTIC_CSV_COLUMNS,
        )
        daily_dataframe = self._read_diagnostic_csv(daily_path)
        existing_ids = set(
            daily_dataframe["flag_diagnostic_id"].dropna().astype(str)
        )
        new_diagnostics: list[FlagSetupDiagnostic] = []
        seen_ids = set(existing_ids)
        for diagnostic in diagnostics:
            if diagnostic.flag_diagnostic_id in seen_ids:
                continue
            seen_ids.add(diagnostic.flag_diagnostic_id)
            new_diagnostics.append(diagnostic)

        new_dataframe = pd.DataFrame(
            [diagnostic.as_dict() for diagnostic in new_diagnostics],
            columns=FLAG_SETUP_DIAGNOSTIC_CSV_COLUMNS,
        )
        daily_dataframe = pd.concat(
            (daily_dataframe, new_dataframe),
            ignore_index=True,
        )
        if daily_dataframe.empty:
            daily_dataframe = pd.DataFrame(columns=FLAG_SETUP_DIAGNOSTIC_CSV_COLUMNS)
        else:
            daily_dataframe = daily_dataframe.dropna(subset=["flag_diagnostic_id"])
            daily_dataframe = daily_dataframe.drop_duplicates(
                subset=["flag_diagnostic_id"],
                keep="first",
            ).reindex(columns=FLAG_SETUP_DIAGNOSTIC_CSV_COLUMNS)
        daily_dataframe.to_csv(daily_path, index=False)

        duplicate_count = len(diagnostics) - len(new_diagnostics)
        return FlagDiagnosticSaveResult(
            daily_path=daily_path,
            generated_count=len(run_dataframe),
            new_unique_count=len(new_diagnostics),
            duplicate_count=duplicate_count,
            daily_diagnostic_count=len(daily_dataframe),
        )

    def unresolved_outcome_tickers(self, output_dir: Path, now: datetime) -> list[str]:
        folder = dated_output_dir(output_dir, now, create=False)
        signals = self._read_signal_csv(folder / f"flag_setup_signals_{now:%Y%m%d}_all.csv")
        outcomes = self._read_outcome_csv(folder / f"flag_setup_outcomes_{now:%Y%m%d}_all.csv")
        by_id = {str(row["flag_setup_id"]): row for row in outcomes.to_dict("records")}
        return self._normalize_tickers(
            row["symbol"] for row in signals.to_dict("records")
            if self._needs_outcome_bars(by_id.get(str(row["flag_setup_id"]), {}))
        )

    @staticmethod
    def _needs_outcome_bars(row: Mapping) -> bool:
        terminal = {"STOP_HIT", "TARGET_HIT", "AMBIGUOUS"}
        return any(row.get(f"stop_{model}_result_2r") not in terminal
                   and row.get(f"stop_{model}_data_status") not in {
                       "SESSION_ENDED_UNRESOLVED", "DATA_UNAVAILABLE",
                   } for model in ("a", "b"))

    def update_existing_outcomes(
        self, output_dir: Path, now: datetime, bars: Mapping[str, pd.DataFrame],
    ) -> FlagOutcomeSaveResult:
        folder = dated_output_dir(output_dir, now, create=False)
        return self._update_outcomes(
            signal_daily_path=folder / f"flag_setup_signals_{now:%Y%m%d}_all.csv",
            session_bars_by_ticker=bars, detection_time=now, output_dir=output_dir,
        )

    def _update_outcomes(
        self,
        *,
        signal_daily_path: Path,
        session_bars_by_ticker: Mapping[str, pd.DataFrame],
        detection_time: datetime,
        output_dir: Path,
    ) -> FlagOutcomeSaveResult:
        """Update the daily evaluation-only outcome ledger for flag setups."""
        output_dir = dated_output_dir(output_dir, detection_time)
        output_dir.mkdir(parents=True, exist_ok=True)
        daily_path = output_dir / (
            f"flag_setup_outcomes_{detection_time.strftime('%Y%m%d')}_all.csv"
        )
        signal_dataframe = self._read_signal_csv(signal_daily_path)
        outcome_dataframe = self._read_outcome_csv(daily_path)

        rows_by_id: dict[str, dict] = {
            str(row.flag_setup_id): row.to_dict()
            for _, row in outcome_dataframe.iterrows()
            if str(row.get("flag_setup_id", "")).strip()
        }

        outcomes_checked = 0
        new_created = 0
        unresolved_updated = 0
        session_end = datetime.combine(
            detection_time.date(), time.fromisoformat(STOCK_OUTCOME_TRACKING_END_TIME),
            tzinfo=detection_time.tzinfo,
        )
        delay = DELAYED_DATA_MINUTES if USE_DELAYED_DATA_TEST_MODE else 0
        finalizing = detection_time >= session_end + timedelta(minutes=delay)
        for _, signal_row in signal_dataframe.iterrows():
            signal_id = str(signal_row.get("flag_setup_id", "")).strip()
            symbol = str(signal_row.get("symbol", "")).strip().upper()
            if not signal_id or not symbol:
                continue
            existing_row = rows_by_id.get(signal_id, {})
            if existing_row and not self._needs_outcome_bars(existing_row):
                continue
            session_bars = session_bars_by_ticker.get(symbol)
            if session_bars is None or session_bars.empty:
                if not finalizing:
                    continue
                session_bars = pd.DataFrame({"date": pd.DatetimeIndex([], tz=detection_time.tzinfo)})

            evaluated_outcome = self._evaluate_signal_outcome(
                signal_row,
                session_bars,
            )
            outcomes_checked += 1
            new_row = evaluated_outcome.as_dict()
            for model in ("a", "b"):
                prefix = f"stop_{model}_"
                if existing_row.get(prefix + "result_2r") in {"STOP_HIT", "TARGET_HIT", "AMBIGUOUS"}:
                    new_row.update({key: val for key, val in existing_row.items()
                                    if key.startswith(prefix) or key in {
                                        f"max_favorable_R_stop_{model}", f"max_adverse_R_stop_{model}",
                                    }})
                elif finalizing and new_row[prefix + "result_2r"] == "UNRESOLVED":
                    last = new_row[prefix + "last_checked"]
                    bar_minutes = self.scanner_config.setup_bar_duration_minutes
                    has_close = bool(last and pd.Timestamp(last) + pd.Timedelta(minutes=bar_minutes) >= session_end)
                    new_row[prefix + "data_status"] = (
                        "SESSION_ENDED_UNRESOLVED" if has_close else "DATA_UNAVAILABLE"
                    )
            old_time = pd.to_datetime(existing_row.get("final_time_checked"), errors="coerce", utc=True)
            new_time = pd.to_datetime(new_row.get("final_time_checked"), errors="coerce", utc=True)
            if pd.notna(old_time) and (pd.isna(new_time) or new_time < old_time):
                new_row = {**existing_row, **{
                    key: value for key, value in new_row.items() if key.endswith("_data_status")
                }} if finalizing else existing_row
            rows_by_id[signal_id] = new_row
            new_created += not bool(existing_row)
            unresolved_updated += bool(existing_row)

        final_dataframe = pd.DataFrame(
            rows_by_id.values(),
            columns=FLAG_SETUP_OUTCOME_CSV_COLUMNS,
        )
        if final_dataframe.empty:
            final_dataframe = pd.DataFrame(columns=FLAG_SETUP_OUTCOME_CSV_COLUMNS)
        else:
            final_dataframe = final_dataframe.dropna(subset=["flag_setup_id"])
            final_dataframe = final_dataframe.drop_duplicates(
                subset=["flag_setup_id"],
                keep="last",
            ).reindex(columns=FLAG_SETUP_OUTCOME_CSV_COLUMNS)
        final_dataframe.to_csv(daily_path, index=False)

        counts = self._count_outcomes(final_dataframe)
        return FlagOutcomeSaveResult(
            daily_path=daily_path,
            outcomes_checked=outcomes_checked,
            new_outcomes_created=new_created,
            unresolved_outcomes_updated=unresolved_updated,
            target_hit_count=counts["target_hit"],
            stop_hit_count=counts["stop_hit"],
            measured_move_hit_count=counts["measured_move_hit"],
            unresolved_count=counts["unresolved"],
            daily_outcome_count=len(final_dataframe),
        )

    def _evaluate_signal_outcome(
        self,
        signal_row: pd.Series,
        session_bars: pd.DataFrame,
    ) -> FlagSetupOutcome:
        """Evaluate future RTH bars after the flag breakout timestamp."""
        direction = str(signal_row["direction"]).strip().upper()
        breakout_time = pd.Timestamp(signal_row["breakout_time"])
        if breakout_time.tzinfo is None:
            breakout_time = breakout_time.tz_localize(session_bars["date"].dt.tz)
        entry_price = float(signal_row["entry_price"])
        stop_a = float(signal_row["stop_a"])
        stop_b = float(signal_row["stop_b"])

        future_bars = session_bars[session_bars["date"] > breakout_time].copy()
        future_bars = future_bars.sort_values("date").reset_index(drop=True)

        level_status = {
            "outcome_stop_a": "NOT_HIT",
            "outcome_stop_b": "NOT_HIT",
            "outcome_1_5R_stop_a": "NOT_HIT",
            "outcome_2R_stop_a": "NOT_HIT",
            "outcome_1_5R_stop_b": "NOT_HIT",
            "outcome_2R_stop_b": "NOT_HIT",
            "outcome_measured_move": "NOT_HIT",
        }
        first_outcome = "UNRESOLVED"
        first_outcome_time = None
        final_price_checked = None
        final_time_checked = None

        for _, bar in future_bars.iterrows():
            bar_time = pd.Timestamp(bar["date"]).to_pydatetime()
            bar_high = float(bar["high"])
            bar_low = float(bar["low"])
            bar_close = float(bar["close"])
            final_price_checked = bar_close
            final_time_checked = bar_time
            hits_this_bar: list[str] = []

            if direction == "LONG":
                checks = (
                    ("outcome_stop_a", "STOP_A_HIT", bar_low <= stop_a),
                    ("outcome_stop_b", "STOP_B_HIT", bar_low <= stop_b),
                    (
                        "outcome_1_5R_stop_a",
                        "TARGET_1_5R_STOP_A_HIT",
                        bar_high >= float(signal_row["target_1_5R_stop_a"]),
                    ),
                    (
                        "outcome_2R_stop_a",
                        "TARGET_2R_STOP_A_HIT",
                        bar_high >= float(signal_row["target_2R_stop_a"]),
                    ),
                    (
                        "outcome_1_5R_stop_b",
                        "TARGET_1_5R_STOP_B_HIT",
                        bar_high >= float(signal_row["target_1_5R_stop_b"]),
                    ),
                    (
                        "outcome_2R_stop_b",
                        "TARGET_2R_STOP_B_HIT",
                        bar_high >= float(signal_row["target_2R_stop_b"]),
                    ),
                    (
                        "outcome_measured_move",
                        "MEASURED_MOVE_HIT",
                        bar_high >= float(signal_row["measured_move_target"]),
                    ),
                )
            else:
                checks = (
                    ("outcome_stop_a", "STOP_A_HIT", bar_high >= stop_a),
                    ("outcome_stop_b", "STOP_B_HIT", bar_high >= stop_b),
                    (
                        "outcome_1_5R_stop_a",
                        "TARGET_1_5R_STOP_A_HIT",
                        bar_low <= float(signal_row["target_1_5R_stop_a"]),
                    ),
                    (
                        "outcome_2R_stop_a",
                        "TARGET_2R_STOP_A_HIT",
                        bar_low <= float(signal_row["target_2R_stop_a"]),
                    ),
                    (
                        "outcome_1_5R_stop_b",
                        "TARGET_1_5R_STOP_B_HIT",
                        bar_low <= float(signal_row["target_1_5R_stop_b"]),
                    ),
                    (
                        "outcome_2R_stop_b",
                        "TARGET_2R_STOP_B_HIT",
                        bar_low <= float(signal_row["target_2R_stop_b"]),
                    ),
                    (
                        "outcome_measured_move",
                        "MEASURED_MOVE_HIT",
                        bar_low <= float(signal_row["measured_move_target"]),
                    ),
                )

            for column, outcome_name, did_hit in checks:
                if did_hit and level_status[column] == "NOT_HIT":
                    level_status[column] = "HIT"
                    hits_this_bar.append(outcome_name)

            if first_outcome == "UNRESOLVED" and hits_this_bar:
                first_outcome = (
                    "AMBIGUOUS: " + ", ".join(hits_this_bar)
                    if len(hits_this_bar) > 1
                    else hits_this_bar[0]
                )
                first_outcome_time = bar_time

        independent = {}
        for model, stop in (("a", stop_a), ("b", stop_b)):
            independent.update(self._evaluate_stop_model(future_bars, signal_row, model, stop))
        return FlagSetupOutcome(
            flag_setup_id=str(signal_row["flag_setup_id"]),
            date=str(signal_row["date"]),
            symbol=str(signal_row["symbol"]),
            direction=direction,
            strategy_name=STRATEGY_NAME,
            setup_type=str(signal_row["setup_type"]),
            breakout_time=pd.Timestamp(signal_row["breakout_time"]).to_pydatetime(),
            entry_price=self._round(entry_price),
            stop_a=self._round(stop_a),
            stop_b=self._round(stop_b),
            target_1_5R_stop_a=self._round(signal_row["target_1_5R_stop_a"]),
            target_2R_stop_a=self._round(signal_row["target_2R_stop_a"]),
            target_1_5R_stop_b=self._round(signal_row["target_1_5R_stop_b"]),
            target_2R_stop_b=self._round(signal_row["target_2R_stop_b"]),
            measured_move_target=self._round(signal_row["measured_move_target"]),
            outcome_stop_a=level_status["outcome_stop_a"],
            outcome_stop_b=level_status["outcome_stop_b"],
            outcome_1_5R_stop_a=level_status["outcome_1_5R_stop_a"],
            outcome_2R_stop_a=level_status["outcome_2R_stop_a"],
            outcome_1_5R_stop_b=level_status["outcome_1_5R_stop_b"],
            outcome_2R_stop_b=level_status["outcome_2R_stop_b"],
            outcome_measured_move=level_status["outcome_measured_move"],
            first_outcome=first_outcome,
            first_outcome_time=first_outcome_time,
            final_price_checked=self._round_optional(final_price_checked),
            final_time_checked=final_time_checked,
            **independent,
        )

    def _evaluate_stop_model(self, bars: pd.DataFrame, signal: pd.Series, model: str, stop: float) -> dict:
        """Keep the two existing target probes independent of the other stop."""
        entry = float(signal["entry_price"])
        long = str(signal["direction"]).upper() == "LONG"
        targets = [float(signal[f"target_{level}R_stop_{model}"]) for level in ("1_5", "2")]
        results = ["UNRESOLVED", "UNRESOLVED"]
        times = [None, None]
        favorable = adverse = entry
        count = 0
        last = None
        for bar in bars.itertuples(index=False):
            count += 1
            last = pd.Timestamp(bar.date).isoformat()
            favorable = max(favorable, bar.high) if long else min(favorable, bar.low)
            adverse = min(adverse, bar.low) if long else max(adverse, bar.high)
            stopped = bar.low <= stop if long else bar.high >= stop
            for index, target in enumerate(targets):
                if results[index] != "UNRESOLVED":
                    continue
                hit = bar.high >= target if long else bar.low <= target
                if hit or stopped:
                    results[index] = "AMBIGUOUS" if hit and stopped else "TARGET_HIT" if hit else "STOP_HIT"
                    times[index] = last
            if all(value != "UNRESOLVED" for value in results):
                break
        direction = "LONG" if long else "SHORT"
        risk = abs(entry - stop)
        return {
            f"stop_{model}_result_1_5r": results[0], f"stop_{model}_result_2r": results[1],
            f"stop_{model}_terminal_time": times[1], f"stop_{model}_1_5r_time": times[0],
            f"stop_{model}_bars_checked": count, f"stop_{model}_last_checked": last,
            f"stop_{model}_data_status": "OBSERVED" if count else "PENDING",
            f"max_favorable_R_stop_{model}": self._calculate_favorable_r(direction, entry, favorable, risk) if count else None,
            f"max_adverse_R_stop_{model}": self._calculate_adverse_r(direction, entry, adverse, risk) if count else None,
        }

    @staticmethod
    def _calculate_favorable_r(
        direction: str,
        entry_price: float,
        favorable_price: float,
        risk: float,
    ) -> float | None:
        """Convert the best post-breakout price into favorable R."""
        if risk <= 0:
            return None
        if direction == "LONG":
            return round((favorable_price - entry_price) / risk, 6)
        return round((entry_price - favorable_price) / risk, 6)

    @staticmethod
    def _calculate_adverse_r(
        direction: str,
        entry_price: float,
        adverse_price: float,
        risk: float,
    ) -> float | None:
        """Convert the worst post-breakout price into adverse R."""
        if risk <= 0:
            return None
        if direction == "LONG":
            return round((adverse_price - entry_price) / risk, 6)
        return round((entry_price - adverse_price) / risk, 6)

    @staticmethod
    def _count_outcomes(dataframe: pd.DataFrame) -> dict[str, int]:
        """Count final outcome categories from the daily outcome dataframe."""
        if dataframe.empty:
            return {
                "target_hit": 0,
                "stop_hit": 0,
                "measured_move_hit": 0,
                "unresolved": 0,
            }
        first_outcomes = dataframe["first_outcome"].fillna("").astype(str)
        return {
            "target_hit": int(first_outcomes.str.contains("TARGET").sum()),
            "stop_hit": int(first_outcomes.str.contains("STOP").sum()),
            "measured_move_hit": int(first_outcomes.str.contains("MEASURED").sum()),
            "unresolved": int((first_outcomes == "UNRESOLVED").sum()),
        }

    @staticmethod
    def _read_signal_csv(csv_path: Path) -> pd.DataFrame:
        """Load a flag signal CSV or return an empty stable dataframe."""
        if not csv_path.exists():
            return pd.DataFrame(columns=FLAG_SETUP_SIGNAL_CSV_COLUMNS)
        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=FLAG_SETUP_SIGNAL_CSV_COLUMNS)
        except Exception as exc:
            raise RuntimeError(f"Could not read flag signal CSV {csv_path}: {exc}") from exc

        if "flag_setup_id" not in dataframe.columns:
            raise ValueError(
                "Existing flag signal CSV has no flag_setup_id and cannot be "
                f"used for duplicate detection: {csv_path}"
            )
        return dataframe.reindex(columns=FLAG_SETUP_SIGNAL_CSV_COLUMNS)

    @staticmethod
    def _read_diagnostic_csv(csv_path: Path) -> pd.DataFrame:
        """Load a flag diagnostic CSV or return an empty stable dataframe."""
        if not csv_path.exists():
            return pd.DataFrame(columns=FLAG_SETUP_DIAGNOSTIC_CSV_COLUMNS)
        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=FLAG_SETUP_DIAGNOSTIC_CSV_COLUMNS)
        except Exception as exc:
            raise RuntimeError(
                f"Could not read flag diagnostic CSV {csv_path}: {exc}"
            ) from exc

        if "flag_diagnostic_id" not in dataframe.columns:
            raise ValueError(
                "Existing flag diagnostic CSV has no flag_diagnostic_id and "
                f"cannot be used for duplicate detection: {csv_path}"
            )
        return dataframe.reindex(columns=FLAG_SETUP_DIAGNOSTIC_CSV_COLUMNS)

    @staticmethod
    def _read_outcome_csv(csv_path: Path) -> pd.DataFrame:
        """Load a flag outcome CSV or return an empty stable dataframe."""
        if not csv_path.exists():
            return pd.DataFrame(columns=FLAG_SETUP_OUTCOME_CSV_COLUMNS)
        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=FLAG_SETUP_OUTCOME_CSV_COLUMNS)
        except Exception as exc:
            raise RuntimeError(f"Could not read flag outcome CSV {csv_path}: {exc}") from exc

        if "flag_setup_id" not in dataframe.columns:
            raise ValueError(
                "Existing flag outcome CSV has no flag_setup_id and cannot be "
                f"updated safely: {csv_path}"
            )
        return dataframe.reindex(columns=FLAG_SETUP_OUTCOME_CSV_COLUMNS)

    def _log_bar_debug(
        self,
        *,
        ticker: str,
        total_bar_count: int,
        session_bars: pd.DataFrame,
    ) -> None:
        """Print timestamps used by the flag detector for IBKR debugging."""
        session_bar_count = len(session_bars)
        timestamps = (
            []
            if session_bars.empty
            else [self._format_timestamp(value) for value in session_bars["date"]]
        )
        first_timestamp = timestamps[0] if timestamps else "N/A"
        last_timestamp = timestamps[-1] if timestamps else "N/A"
        last_five = ", ".join(timestamps[-5:]) if timestamps else "N/A"
        messages = (
            f"{ticker} flag debug - total bars retrieved: {total_bar_count}",
            (
                f"{ticker} flag debug - completed current-session RTH bars: "
                f"{session_bar_count}"
            ),
            f"{ticker} flag debug - first current-session bar: {first_timestamp}",
            f"{ticker} flag debug - last current-session bar: {last_timestamp}",
            f"{ticker} flag debug - last 5 current-session bars: {last_five}",
        )
        for message in messages:
            self.logger.info(message)
            print(message)

    @staticmethod
    def _print_signal_summary(
        save_result: FlagSignalSaveResult,
        *,
        detected_count: int,
    ) -> None:
        """Print required flag signal summary for the monitor run."""
        print(f"Flag setup signals detected this run: {detected_count}")
        print(f"New unique flag setup signals saved: {save_result.new_signal_count}")
        print(
            "Duplicate flag setup signals skipped: "
            f"{save_result.duplicate_signal_count}"
        )
        print(f"Daily unique flag setup signals: {save_result.daily_signal_count}")
        print(f"Daily flag setup signals CSV saved: {save_result.daily_path.name}")
        print(f"Daily flag setup signals CSV path: {save_result.daily_path}")

    @staticmethod
    def _print_diagnostic_summary(save_result: FlagDiagnosticSaveResult) -> None:
        """Print duplicate-aware flag diagnostic counts."""
        print(f"Flag diagnostics generated this run: {save_result.generated_count}")
        print(f"New unique flag diagnostics saved: {save_result.new_unique_count}")
        print(f"Duplicate flag diagnostics skipped: {save_result.duplicate_count}")
        print(
            "Total daily unique flag diagnostics: "
            f"{save_result.daily_diagnostic_count}"
        )
        print(
            f"Daily flag setup diagnostics CSV saved: "
            f"{save_result.daily_path.name}"
        )
        print(f"Daily flag setup diagnostics CSV path: {save_result.daily_path}")

    @staticmethod
    def _print_outcome_summary(save_result: FlagOutcomeSaveResult) -> None:
        """Print outcome tracking counts for the flag monitor run."""
        print(f"Flag outcomes checked: {save_result.outcomes_checked}")
        print(f"New flag outcomes created: {save_result.new_outcomes_created}")
        print(
            "Unresolved flag outcomes updated: "
            f"{save_result.unresolved_outcomes_updated}"
        )
        print(f"Flag TARGET outcomes: {save_result.target_hit_count}")
        print(f"Flag STOP outcomes: {save_result.stop_hit_count}")
        print(f"Flag measured-move outcomes: {save_result.measured_move_hit_count}")
        print(f"Flag UNRESOLVED outcomes: {save_result.unresolved_count}")
        print(f"Daily flag setup outcomes: {save_result.daily_outcome_count}")
        print(f"Daily flag setup outcomes CSV saved: {save_result.daily_path.name}")
        print(f"Daily flag setup outcomes CSV path: {save_result.daily_path}")

    @staticmethod
    def _format_timestamp(value: object) -> str:
        """Format one already-normalized Eastern timestamp for debug output."""
        return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S %Z")

    @staticmethod
    def _normalize_tickers(tickers: Iterable[str]) -> list[str]:
        """Return unique uppercase symbols for a clean monitoring list."""
        normalized: list[str] = []
        for ticker in tickers:
            symbol = str(ticker).strip().upper()
            if symbol:
                normalized.append(symbol)
        return list(dict.fromkeys(normalized))

    @staticmethod
    def _round(value: object) -> float:
        """Round numeric values for CSV readability."""
        return round(float(value), 6)

    @staticmethod
    def _round_optional(value: object) -> float | None:
        """Round optional numeric values while preserving blanks."""
        if value is None or pd.isna(value):
            return None
        return round(float(value), 6)
