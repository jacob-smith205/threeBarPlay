"""Coordinate RTH data retrieval, setup detection, and signal CSV logging.

The scheduler supplies symbols from the finalized premarket watchlist. This
module fetches their five-minute bars and delegates all pattern decisions to
``SetupDetector``. It contains no order or execution logic.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from config import dated_output_dir
from data_manager import IBDataManager
from setup_detector import (
    SETUP_DIAGNOSTIC_CSV_COLUMNS,
    SETUP_SIGNAL_CSV_COLUMNS,
    SetupDiagnostic,
    SetupDetector,
    SetupSignal,
)
from paper_trade_planner import PaperTradePlanSaveResult, PaperTradePlanner
from setup_outcome_tracker import OutcomeSaveResult, SetupOutcomeTracker


@dataclass(frozen=True, slots=True)
class SignalSaveResult:
    """Path and counts produced by one duplicate-aware signal save."""

    daily_path: Path
    new_signal_count: int
    duplicate_signal_count: int
    daily_signal_count: int


@dataclass(frozen=True, slots=True)
class DiagnosticSaveResult:
    """Path and counts produced by one setup-diagnostic save."""

    daily_path: Path
    generated_count: int
    new_unique_count: int
    duplicate_count: int
    daily_diagnostic_count: int


@dataclass(frozen=True, slots=True)
class TickerMonitorResult:
    """Bars, signals, and diagnostics produced while checking one ticker."""

    bar_count: int
    signals: list[SetupSignal]
    diagnostics: list[SetupDiagnostic]
    session_bars: pd.DataFrame


class SetupMonitor:
    """Monitor finalized watchlist tickers and persist detected setups."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        detector: SetupDetector | None = None,
        outcome_tracker: SetupOutcomeTracker | None = None,
        paper_trade_planner: PaperTradePlanner | None = None,
    ) -> None:
        """Create a coordinator with an independently testable detector."""
        self.logger = logger or logging.getLogger(__name__)
        self.detector = detector or SetupDetector(logger=self.logger)
        self.outcome_tracker = outcome_tracker or SetupOutcomeTracker(self.logger)
        self.paper_trade_planner = paper_trade_planner
        self._outcome_tracking_announced_dates: set[str] = set()

    async def monitor_tickers(
        self,
        tickers: Iterable[str],
        data_manager: IBDataManager,
        *,
        scanner_directions: Mapping[str, str] | None = None,
    ) -> dict[str, int]:
        """Detect setups for the finalized watchlist and save one signal CSV.

        The returned mapping is useful for logging and tests: each ticker maps
        to the number of current-session RTH bars available for evaluation.
        """
        normalized_tickers = self._normalize_tickers(tickers)
        bar_counts: dict[str, int] = {}
        session_bars_by_ticker: dict[str, pd.DataFrame] = {}
        signals: list[SetupSignal] = []
        diagnostics: list[SetupDiagnostic] = []
        normalized_directions = {
            str(ticker).strip().upper(): str(direction).strip().upper()
            for ticker, direction in (scanner_directions or {}).items()
        }
        market_timezone = ZoneInfo(data_manager.scanner_config.market_timezone)
        detection_time = datetime.now(market_timezone)

        print("Setup detection status: active; signals are logged only.")
        print("Order placement status: disabled.")
        for ticker in normalized_tickers:
            ticker_result = await self._evaluate_ticker(
                ticker,
                data_manager,
                detection_time,
                scanner_direction=normalized_directions.get(ticker, "UNKNOWN"),
            )
            bar_counts[ticker] = ticker_result.bar_count
            session_bars_by_ticker[ticker] = ticker_result.session_bars
            signals.extend(ticker_result.signals)
            diagnostics.extend(ticker_result.diagnostics)

        save_result = self._save_signals(
            signals=signals,
            detection_time=detection_time,
            output_dir=data_manager.scanner_config.output_dir,
        )
        outcome_save_result = self._update_signal_outcomes(
            signal_daily_path=save_result.daily_path,
            session_bars_by_ticker=session_bars_by_ticker,
            detection_time=detection_time,
            output_dir=data_manager.scanner_config.output_dir,
        )
        # Refresh outcomes before planning so the same-symbol guard can tell
        # whether an earlier paper position closed before a later setup fired.
        paper_trade_plan_result = await self._create_paper_trade_plans(
            signals=signals,
            data_manager=data_manager,
            detection_time=detection_time,
            output_dir=data_manager.scanner_config.output_dir,
        )
        diagnostic_save_result = self._save_diagnostics(
            diagnostics=diagnostics,
            detection_time=detection_time,
            output_dir=data_manager.scanner_config.output_dir,
        )
        print(f"Valid setup signals detected: {len(signals)}")
        print(f"New unique setup signals saved: {save_result.new_signal_count}")
        print(f"Duplicate setup signals skipped: {save_result.duplicate_signal_count}")
        print(f"Daily unique setup signals: {save_result.daily_signal_count}")
        print(f"Daily setup signals CSV saved: {save_result.daily_path.name}")
        print(f"Daily setup signals CSV path: {save_result.daily_path}")
        self._print_paper_trade_plan_summary(paper_trade_plan_result)
        self._print_outcome_summary(outcome_save_result)
        print(
            "Diagnostics generated this run: "
            f"{diagnostic_save_result.generated_count}"
        )
        print(
            "New unique diagnostics saved: "
            f"{diagnostic_save_result.new_unique_count}"
        )
        print(
            "Duplicate diagnostics skipped: "
            f"{diagnostic_save_result.duplicate_count}"
        )
        print(
            "Total daily unique diagnostics: "
            f"{diagnostic_save_result.daily_diagnostic_count}"
        )
        print(
            f"Daily setup diagnostics CSV saved: "
            f"{diagnostic_save_result.daily_path.name}"
        )
        print(
            f"Daily setup diagnostics CSV path: "
            f"{diagnostic_save_result.daily_path}"
        )

        return bar_counts

    def unresolved_outcome_tickers(
        self,
        output_dir: Path,
        detection_time: datetime,
    ) -> tuple[list[str], Path]:
        """Load symbols for existing nonterminal signals without running detection."""
        daily_dir = dated_output_dir(output_dir, detection_time)
        date_text = detection_time.strftime("%Y%m%d")
        signal_path = daily_dir / f"setup_signals_{date_text}_all.csv"
        outcome_path = daily_dir / f"setup_outcomes_{date_text}_all.csv"
        tickers = self.outcome_tracker.unresolved_signal_tickers(
            signal_daily_path=signal_path,
            outcome_daily_path=outcome_path,
        )
        return tickers, signal_path

    async def monitor_existing_outcomes(
        self,
        tickers: Iterable[str],
        data_manager: IBDataManager,
        *,
        detection_time: datetime | None = None,
        session_bars: dict[str, pd.DataFrame] | None = None,
    ) -> OutcomeSaveResult:
        """Refresh only existing signal outcomes; never invoke setup discovery."""
        market_timezone = ZoneInfo(data_manager.scanner_config.market_timezone)
        observed_at = detection_time or datetime.now(market_timezone)
        if observed_at.tzinfo is None:
            observed_at = observed_at.replace(tzinfo=market_timezone)
        normalized_tickers = self._normalize_tickers(tickers)
        date_text = observed_at.strftime("%Y%m%d")
        daily_dir = dated_output_dir(
            data_manager.scanner_config.output_dir,
            observed_at,
        )
        signal_path = daily_dir / f"setup_signals_{date_text}_all.csv"
        session_bars_by_ticker = session_bars if session_bars is not None else {}

        if date_text not in self._outcome_tracking_announced_dates:
            self._outcome_tracking_announced_dates.add(date_text)
            self.logger.info(
                "NEW SIGNAL DISCOVERY CLOSED: OUTCOME TRACKING CONTINUES for %s.",
                ", ".join(normalized_tickers) or "no unresolved symbols",
            )

        for ticker in normalized_tickers:
            if ticker not in session_bars_by_ticker:
                session_bars_by_ticker[ticker] = await self.fetch_outcome_bars(ticker, data_manager, observed_at)

        result = self._update_signal_outcomes(
            signal_daily_path=signal_path,
            session_bars_by_ticker=session_bars_by_ticker,
            detection_time=observed_at,
            output_dir=data_manager.scanner_config.output_dir,
        )
        if result.resolved_signal_ids:
            self.logger.info(
                "SETUP OUTCOME RESOLVED: %s",
                ", ".join(result.resolved_signal_ids),
            )
        return result

    async def fetch_outcome_bars(self, ticker, data_manager, observed_at) -> pd.DataFrame:
        """Get completed session bars for either existing setup ledger."""
        try:
            bars = await data_manager.get_stock_bars(
                ticker, use_rth=False, duration=data_manager.scanner_config.monitor_duration,
            )
            return data_manager.filter_completed_current_session_bars(bars, observed_at)
        except Exception as exc:
            self.logger.warning("Could not refresh outcome bars for %s: %s", ticker, exc)
            return pd.DataFrame()

    async def monitor_ticker(self, ticker: str, data_manager: IBDataManager) -> int:
        """Evaluate one ticker and return its current-session RTH bar count."""
        market_timezone = ZoneInfo(data_manager.scanner_config.market_timezone)
        result = await self._evaluate_ticker(
            ticker,
            data_manager,
            datetime.now(market_timezone),
            scanner_direction="UNKNOWN",
        )
        return result.bar_count

    async def _evaluate_ticker(
        self,
        ticker: str,
        data_manager: IBDataManager,
        detection_time: datetime,
        *,
        scanner_direction: str,
    ) -> TickerMonitorResult:
        """Fetch broad recent bars, isolate completed RTH bars, and evaluate."""
        print(
            f"Monitoring {ticker} for 3-Bar / 4-Bar Play setup "
            f"(scanner direction: {scanner_direction})."
        )
        try:
            bars = await data_manager.get_stock_bars(
                ticker,
                # An extended-hours request has proved more reliable for
                # retrieving all of today's opening bars from IBKR. Premarket
                # bars are removed below before pattern detection.
                use_rth=False,
                duration=data_manager.scanner_config.monitor_duration,
            )
        except Exception as exc:
            self.logger.warning("Could not retrieve monitor bars for %s: %s", ticker, exc)
            print(f"{ticker}: could not retrieve recent 5-minute bars - {exc}")
            fallback_result = self.detector.detect(
                ticker,
                pd.DataFrame(),
                detection_time,
                scanner_direction=scanner_direction,
            )
            return TickerMonitorResult(
                bar_count=0,
                signals=[],
                diagnostics=list(fallback_result.diagnostics),
                session_bars=pd.DataFrame(),
            )

        retrieved_bar_count = 0 if bars.empty else len(bars)
        try:
            session_bars = data_manager.filter_completed_current_session_bars(
                bars,
                detection_time,
            )
        except Exception as exc:
            self.logger.warning("Could not filter setup bars for %s: %s", ticker, exc)
            print(f"{ticker}: setup-bar filtering failed - {exc}")
            fallback_result = self.detector.detect(
                ticker,
                pd.DataFrame(),
                detection_time,
                scanner_direction=scanner_direction,
            )
            return TickerMonitorResult(
                bar_count=0,
                signals=[],
                diagnostics=list(fallback_result.diagnostics),
                session_bars=pd.DataFrame(),
            )

        self._log_bar_debug(
            ticker=ticker,
            total_bar_count=retrieved_bar_count,
            session_bars=session_bars,
        )

        try:
            result = self.detector.detect(
                ticker,
                bars,
                detection_time,
                session_bars=session_bars,
                scanner_direction=scanner_direction,
            )
        except Exception as exc:
            self.logger.warning("Could not evaluate setup for %s: %s", ticker, exc)
            print(f"{ticker}: setup evaluation failed - {exc}")
            return TickerMonitorResult(
                bar_count=len(session_bars),
                signals=[],
                diagnostics=[],
                session_bars=session_bars,
            )

        for diagnostic in result.diagnostics:
            self.logger.info(
                "Setup diagnostic %s %s %s: %s%s",
                diagnostic.ticker,
                diagnostic.setup_type_checked,
                diagnostic.result,
                diagnostic.rejection_reason or "setup detected",
                (
                    f" (candidate={diagnostic.candidate_direction}, "
                    f"scanner={diagnostic.scanner_direction})"
                ),
            )

        if result.skip_reason:
            self.logger.info("%s: %s", ticker, result.skip_reason)
            print(f"{ticker}: {result.skip_reason}")

        if result.session_bar_count < self.detector.config.min_four_bar_bars:
            message = (
                f"{ticker}: Not enough completed current-session bars "
                "to evaluate 4-Bar setup."
            )
            self.logger.info(message)
            print(message)

        if result.skip_reason:
            return TickerMonitorResult(
                bar_count=result.session_bar_count,
                signals=[],
                diagnostics=list(result.diagnostics),
                session_bars=session_bars,
            )

        for signal in result.signals:
            print(
                f"Detected {signal.setup_type} {signal.direction} setup for {ticker}: "
                f"entry={signal.entry_trigger:.2f}, stop={signal.stop_price:.2f}, "
                f"target={signal.target_price:.2f}"
            )

        if not result.signals:
            rejection_reasons = sorted(
                {
                    diagnostic.rejection_reason
                    for diagnostic in result.diagnostics
                    if diagnostic.rejection_reason
                }
            )
            reason_text = " | ".join(rejection_reasons) or "no qualifying setup window"
            print(
                f"{ticker}: no 3-Bar / 4-Bar Play setup detected. "
                f"Reasons: {reason_text}"
            )

        return TickerMonitorResult(
            bar_count=result.session_bar_count,
            signals=list(result.signals),
            diagnostics=list(result.diagnostics),
            session_bars=session_bars,
        )

    def _log_bar_debug(
        self,
        *,
        ticker: str,
        total_bar_count: int,
        session_bars: pd.DataFrame,
    ) -> None:
        """Print and log the timestamps used to diagnose IBKR bar delivery."""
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
            f"{ticker} bar debug - total bars retrieved: {total_bar_count}",
            (
                f"{ticker} bar debug - completed current-session RTH bars: "
                f"{session_bar_count}"
            ),
            f"{ticker} bar debug - first bar timestamp: {first_timestamp}",
            f"{ticker} bar debug - last bar timestamp: {last_timestamp}",
            f"{ticker} bar debug - last 5 bar timestamps: {last_five}",
        )
        for message in messages:
            self.logger.info(message)
            print(message)

    @staticmethod
    def _format_timestamp(value: object) -> str:
        """Format one already-normalized Eastern timestamp for debug output."""
        return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S %Z")

    def _save_signals(
        self,
        *,
        signals: list[SetupSignal],
        detection_time: datetime,
        output_dir: Path,
    ) -> SignalSaveResult:
        """Save only signals not already present in today's aggregate CSV."""
        output_dir = dated_output_dir(output_dir, detection_time)
        output_dir.mkdir(parents=True, exist_ok=True)
        daily_path = output_dir / (
            f"setup_signals_{detection_time.strftime('%Y%m%d')}_all.csv"
        )

        daily_dataframe = self._read_signal_csv(daily_path)
        existing_signal_ids = set(
            daily_dataframe["signal_id"].dropna().astype(str)
        )

        new_signals: list[SetupSignal] = []
        seen_signal_ids = set(existing_signal_ids)
        for signal in signals:
            if signal.signal_id in seen_signal_ids:
                continue
            seen_signal_ids.add(signal.signal_id)
            new_signals.append(signal)

        new_dataframe = pd.DataFrame(
            [signal.as_dict() for signal in new_signals],
            columns=SETUP_SIGNAL_CSV_COLUMNS,
        )

        daily_dataframe = self._combine_unique_signal_rows(
            daily_dataframe,
            new_dataframe,
        )
        daily_dataframe.to_csv(daily_path, index=False)

        duplicate_count = len(signals) - len(new_signals)
        self.logger.info(
            "Saved %s new setup signals to daily file %s; skipped %s duplicates.",
            len(new_signals),
            daily_path,
            duplicate_count,
        )
        self.logger.info(
            "Daily setup signal file contains %s unique rows: %s",
            len(daily_dataframe),
            daily_path,
        )
        return SignalSaveResult(
            daily_path=daily_path,
            new_signal_count=len(new_signals),
            duplicate_signal_count=duplicate_count,
            daily_signal_count=len(daily_dataframe),
        )

    def _save_diagnostics(
        self,
        *,
        diagnostics: list[SetupDiagnostic],
        detection_time: datetime,
        output_dir: Path,
    ) -> DiagnosticSaveResult:
        """Append only unseen diagnostic IDs to today's daily file."""
        output_dir = dated_output_dir(output_dir, detection_time)
        output_dir.mkdir(parents=True, exist_ok=True)
        daily_path = output_dir / (
            f"setup_diagnostics_{detection_time.strftime('%Y%m%d')}_all.csv"
        )
        run_dataframe = pd.DataFrame(
            [diagnostic.as_dict() for diagnostic in diagnostics],
            columns=SETUP_DIAGNOSTIC_CSV_COLUMNS,
        )

        daily_dataframe = self._read_diagnostic_csv(daily_path)
        existing_ids = set(
            daily_dataframe["diagnostic_id"].dropna().astype(str)
        )
        new_diagnostics: list[SetupDiagnostic] = []
        seen_ids = set(existing_ids)
        for diagnostic in diagnostics:
            if diagnostic.diagnostic_id in seen_ids:
                continue
            seen_ids.add(diagnostic.diagnostic_id)
            new_diagnostics.append(diagnostic)

        new_dataframe = pd.DataFrame(
            [diagnostic.as_dict() for diagnostic in new_diagnostics],
            columns=SETUP_DIAGNOSTIC_CSV_COLUMNS,
        )
        daily_dataframe = pd.concat(
            (daily_dataframe, new_dataframe),
            ignore_index=True,
        ).reindex(columns=SETUP_DIAGNOSTIC_CSV_COLUMNS)
        daily_dataframe = daily_dataframe.drop_duplicates(
            subset=["diagnostic_id"],
            keep="first",
        )
        daily_dataframe.to_csv(daily_path, index=False)

        duplicate_count = len(diagnostics) - len(new_diagnostics)
        self.logger.info(
            "Generated %s setup diagnostics; saved %s new daily rows and "
            "skipped %s duplicates. Daily file now has %s rows: %s",
            len(run_dataframe),
            len(new_diagnostics),
            duplicate_count,
            len(daily_dataframe),
            daily_path,
        )
        return DiagnosticSaveResult(
            daily_path=daily_path,
            generated_count=len(run_dataframe),
            new_unique_count=len(new_diagnostics),
            duplicate_count=duplicate_count,
            daily_diagnostic_count=len(daily_dataframe),
        )

    def _update_signal_outcomes(
        self,
        *,
        signal_daily_path: Path,
        session_bars_by_ticker: Mapping[str, pd.DataFrame],
        detection_time: datetime,
        output_dir: Path,
    ) -> OutcomeSaveResult:
        """Update the evaluation-only outcome ledger for detected signals."""
        return self.outcome_tracker.update_daily_outcomes(
            signal_daily_path=signal_daily_path,
            session_bars_by_ticker=session_bars_by_ticker,
            detection_time=detection_time,
            output_dir=output_dir,
        )

    async def _create_paper_trade_plans(
        self,
        *,
        signals: list[SetupSignal],
        data_manager: IBDataManager,
        detection_time: datetime,
        output_dir: Path,
    ) -> PaperTradePlanSaveResult:
        """Create evaluation-only paper trade plans after signal persistence."""
        planner = self.paper_trade_planner or PaperTradePlanner(
            data_manager.scanner_config,
            self.logger,
        )
        return await planner.create_and_save_trade_plans(
            signals=signals,
            data_manager=data_manager,
            detection_time=detection_time,
            output_dir=output_dir,
        )

    @staticmethod
    def _print_paper_trade_plan_summary(
        save_result: PaperTradePlanSaveResult,
    ) -> None:
        """Print the required per-run paper planning summary."""
        print(f"Paper trade planning enabled: {save_result.planning_enabled}")
        print(
            "Paper order placement enabled: "
            f"{save_result.paper_order_placement_enabled}"
        )
        print(f"Paper trade plans created: {save_result.plans_created_count}")
        print(
            "Duplicate paper trade plans skipped: "
            f"{save_result.duplicate_plan_count}"
        )
        print(f"Rejected paper trade plans: {save_result.rejected_plan_count}")
        print(
            "Trade plans capped by max share size: "
            f"{save_result.capped_plan_count}"
        )
        if save_result.account_size is not None:
            print(f"Account size used: {save_result.account_size}")
            print(f"Account size source: {save_result.account_size_source}")
        print(f"Daily paper trade plans: {save_result.daily_plan_count}")
        print(f"Paper trade plans CSV saved: {save_result.daily_path.name}")
        print(f"Paper trade plans CSV path: {save_result.daily_path}")

    @staticmethod
    def _print_outcome_summary(save_result: OutcomeSaveResult) -> None:
        """Print the required per-run paper outcome tracking summary."""
        print(f"Outcomes checked: {save_result.outcomes_checked}")
        print(f"New outcomes created: {save_result.new_outcomes_created}")
        print(
            "Unresolved outcomes updated: "
            f"{save_result.unresolved_outcomes_updated}"
        )
        print(f"TARGET_HIT outcomes: {save_result.target_hit_count}")
        print(f"STOP_HIT outcomes: {save_result.stop_hit_count}")
        print(f"AMBIGUOUS outcomes: {save_result.ambiguous_count}")
        print(f"UNRESOLVED outcomes: {save_result.unresolved_count}")
        print(f"Daily setup outcomes CSV saved: {save_result.daily_path.name}")
        print(f"Daily setup outcomes CSV path: {save_result.daily_path}")

    def _read_signal_csv(self, csv_path: Path) -> pd.DataFrame:
        """Load an existing signal CSV with stable columns and error handling."""
        if not csv_path.exists():
            return pd.DataFrame(columns=SETUP_SIGNAL_CSV_COLUMNS)

        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=SETUP_SIGNAL_CSV_COLUMNS)
        except Exception as exc:
            raise RuntimeError(
                f"Could not read existing signal CSV {csv_path}: {exc}"
            ) from exc

        if "signal_id" not in dataframe.columns:
            raise ValueError(
                "Existing signal CSV has no signal_id and cannot be used for "
                f"duplicate detection: {csv_path}"
            )
        return dataframe.reindex(columns=SETUP_SIGNAL_CSV_COLUMNS)

    @staticmethod
    def _read_diagnostic_csv(csv_path: Path) -> pd.DataFrame:
        """Load an existing daily diagnostic file with stable columns."""
        if not csv_path.exists():
            return pd.DataFrame(columns=SETUP_DIAGNOSTIC_CSV_COLUMNS)
        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=SETUP_DIAGNOSTIC_CSV_COLUMNS)
        except Exception as exc:
            raise RuntimeError(
                f"Could not read existing diagnostic CSV {csv_path}: {exc}"
            ) from exc

        if "diagnostic_id" not in dataframe.columns:
            required_columns = {
                "ticker",
                "setup_type_checked",
                "candidate_direction",
                "bar1_timestamp",
                "bar2_timestamp",
                "bar3_timestamp",
                "bar4_timestamp",
                "rejection_reason",
            }
            if not required_columns.issubset(dataframe.columns):
                raise ValueError(
                    "Existing diagnostic CSV cannot be migrated because required "
                    f"columns are missing: {csv_path}"
                )
            dataframe["diagnostic_id"] = dataframe.apply(
                lambda row: SetupDetector.build_diagnostic_id(
                    ticker=str(row["ticker"]),
                    setup_type_checked=str(row["setup_type_checked"]),
                    candidate_direction=str(row["candidate_direction"]),
                    bar1_timestamp=row["bar1_timestamp"],
                    bar2_timestamp=row["bar2_timestamp"],
                    bar3_timestamp=row["bar3_timestamp"],
                    bar4_timestamp=row["bar4_timestamp"],
                    rejection_reason=(
                        ""
                        if pd.isna(row["rejection_reason"])
                        else str(row["rejection_reason"])
                    ),
                ),
                axis=1,
            )
        return dataframe.reindex(columns=SETUP_DIAGNOSTIC_CSV_COLUMNS)

    @staticmethod
    def _combine_unique_signal_rows(
        existing: pd.DataFrame,
        new_rows: pd.DataFrame,
    ) -> pd.DataFrame:
        """Append rows and retain the first occurrence of each signal ID."""
        combined = pd.concat((existing, new_rows), ignore_index=True)
        if combined.empty:
            return pd.DataFrame(columns=SETUP_SIGNAL_CSV_COLUMNS)
        combined = combined.dropna(subset=["signal_id"])
        combined = combined.drop_duplicates(subset=["signal_id"], keep="first")
        return combined.reindex(columns=SETUP_SIGNAL_CSV_COLUMNS)

    @staticmethod
    def _normalize_tickers(tickers: Iterable[str]) -> list[str]:
        """Return unique uppercase symbols for a clean monitoring list."""
        normalized: list[str] = []
        for ticker in tickers:
            symbol = str(ticker).strip().upper()
            if symbol:
                normalized.append(symbol)
        return list(dict.fromkeys(normalized))
