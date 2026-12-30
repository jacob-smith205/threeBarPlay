"""Signal-only futures setup monitoring and daily CSV logging.

This module is intentionally separate from the stock scanner and stock setup
monitor. It qualifies configured futures contracts, fetches five-minute bars,
analyzes intraday momentum, reuses the strict 3-Bar / 4-Bar setup detector, and
logs futures-specific signals, diagnostics, and outcomes. It does not create
futures trade plans and does not place futures orders.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig, dated_output_dir
from data_manager import IBDataManager
from futures_contract_manager import (
    FuturesContractManager,
    QualifiedFuturesContract,
)
from futures_momentum import (
    FUTURES_MOMENTUM_CSV_COLUMNS,
    FuturesMomentumAnalyzer,
    FuturesMomentumResult,
)
from setup_detector import SetupDetector, SetupDiagnostic, SetupSignal


FINAL_OUTCOMES = {"TARGET_HIT", "STOP_HIT", "AMBIGUOUS"}


@dataclass(frozen=True, slots=True)
class FuturesSetupSignal:
    """One futures setup signal row for the daily CSV ledger."""

    futures_signal_id: str
    date: str
    timestamp: datetime
    symbol: str
    contract_local_symbol: str
    contract_month: str
    momentum_direction: str
    setup_direction: str
    setup_type: str
    bar1_timestamp: datetime
    bar2_timestamp: datetime | None
    bar3_timestamp: datetime | None
    bar4_timestamp: datetime | None
    entry_trigger: float
    stop_price: float
    target_price: float
    risk_points: float
    target_points: float
    target_r_multiple: float
    point_value: float
    risk_dollars_per_contract: float
    detection_time: datetime
    status: str

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for timestamp_field in (
            "timestamp",
            "bar1_timestamp",
            "bar2_timestamp",
            "bar3_timestamp",
            "bar4_timestamp",
            "detection_time",
        ):
            value = row[timestamp_field]
            row[timestamp_field] = value.isoformat() if value is not None else None
        return row


FUTURES_SETUP_SIGNAL_CSV_COLUMNS = [
    field.name for field in fields(FuturesSetupSignal)
]


@dataclass(frozen=True, slots=True)
class FuturesSetupDiagnostic:
    """One futures setup diagnostic row for the daily CSV ledger."""

    futures_diagnostic_id: str
    date: str
    timestamp: datetime
    symbol: str
    contract_local_symbol: str
    momentum_direction: str
    setup_type_checked: str
    candidate_direction: str
    bar1_timestamp: datetime | None
    bar2_timestamp: datetime | None
    bar3_timestamp: datetime | None
    bar4_timestamp: datetime | None
    result: str
    rejection_reason: str
    bar1_body_percent: float | None
    bar1_close_location: float | None
    bar1_volume: float | None
    recent_avg_volume: float | None
    bar2_retrace_percent: float | None
    entry_trigger: float | None
    stop_price: float | None
    risk_points: float | None
    created_at: datetime

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for timestamp_field in (
            "timestamp",
            "bar1_timestamp",
            "bar2_timestamp",
            "bar3_timestamp",
            "bar4_timestamp",
            "created_at",
        ):
            value = row[timestamp_field]
            row[timestamp_field] = value.isoformat() if value is not None else None
        return row


FUTURES_SETUP_DIAGNOSTIC_CSV_COLUMNS = [
    field.name for field in fields(FuturesSetupDiagnostic)
]


@dataclass(frozen=True, slots=True)
class FuturesSetupOutcome:
    """One futures signal outcome row for the daily CSV ledger."""

    futures_signal_id: str
    date: str
    symbol: str
    direction: str
    setup_type: str
    entry_trigger: float
    stop_price: float
    target_price: float
    risk_points: float
    point_value: float
    risk_dollars_per_contract: float
    trigger_timestamp: datetime
    detection_time: datetime
    outcome: str
    outcome_timestamp: datetime | None
    max_favorable_price: float | None
    max_adverse_price: float | None
    max_favorable_R: float | None
    max_adverse_R: float | None
    final_price_checked: float | None
    final_timestamp_checked: datetime | None
    bars_checked_after_trigger: int
    notes: str

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for timestamp_field in (
            "trigger_timestamp",
            "detection_time",
            "outcome_timestamp",
            "final_timestamp_checked",
        ):
            value = row[timestamp_field]
            row[timestamp_field] = value.isoformat() if value is not None else None
        return row


FUTURES_SETUP_OUTCOME_CSV_COLUMNS = [
    field.name for field in fields(FuturesSetupOutcome)
]


@dataclass(frozen=True, slots=True)
class FuturesSaveResult:
    """Counts produced by one futures monitor CSV save group."""

    momentum_saved: int
    momentum_duplicates: int
    signals_saved: int
    signal_duplicates: int
    diagnostics_generated: int
    diagnostics_saved: int
    diagnostic_duplicates: int
    daily_unique_diagnostics: int
    outcomes_checked: int
    outcomes_updated: int
    outcomes_daily_count: int


class FuturesSetupMonitor:
    """Monitor configured futures symbols for signal-only 3-Bar / 4-Bar setups."""

    def __init__(
        self,
        scanner_config: ScannerConfig,
        logger: logging.Logger | None = None,
        contract_manager: FuturesContractManager | None = None,
        momentum_analyzer: FuturesMomentumAnalyzer | None = None,
        detector: SetupDetector | None = None,
    ) -> None:
        """Create helper components while keeping futures execution disabled."""
        self.config = scanner_config
        self.logger = logger or logging.getLogger(__name__)
        self.contract_manager = contract_manager or FuturesContractManager(
            scanner_config,
            self.logger,
        )
        self.momentum_analyzer = momentum_analyzer or FuturesMomentumAnalyzer(
            scanner_config
        )
        self.detector = detector or SetupDetector(logger=self.logger)

    async def monitor(
        self,
        data_manager: IBDataManager,
        *,
        detection_time: datetime | None = None,
    ) -> FuturesSaveResult:
        """Run one futures monitor pass and update daily CSV ledgers."""
        market_zone = ZoneInfo(data_manager.scanner_config.market_timezone)
        if detection_time is None:
            now = datetime.now(market_zone)
        else:
            timestamp = pd.Timestamp(detection_time)
            if timestamp.tzinfo is None:
                now = timestamp.tz_localize(market_zone).to_pydatetime()
            else:
                now = timestamp.tz_convert(market_zone).to_pydatetime()
        symbols = self._configured_symbols()
        print("FUTURES MONITOR RUN")
        print(f"Timestamp: {now.strftime('%Y-%m-%d %I:%M:%S %p %Z')}")
        print(f"Symbols monitored: {', '.join(symbols) if symbols else 'None'}")
        print("Futures order placement enabled: False")
        print("Futures paper trading enabled: False")
        print(
            "Futures momentum direction is a setup filter only; "
            "signals require a strict 3-Bar / 4-Bar Play pattern."
        )

        if not self.config.enable_futures_monitoring:
            print("Futures monitoring disabled.")
            empty_result = FuturesSaveResult(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            self._print_summary(
                result=empty_result,
                contracts_qualified=[],
                symbols_skipped=symbols,
                momentum_rows=[],
            )
            return empty_result

        momentum_rows: list[FuturesMomentumResult] = []
        signal_rows: list[FuturesSetupSignal] = []
        diagnostic_rows: list[FuturesSetupDiagnostic] = []
        qualified_symbols: list[str] = []
        skipped_symbols: list[str] = []
        session_bars_by_symbol: dict[str, pd.DataFrame] = {}

        for symbol in symbols:
            qualified_contract = await self.contract_manager.qualify(
                symbol,
                data_manager,
                as_of=now,
            )
            if qualified_contract is None:
                skipped_symbols.append(symbol)
                continue

            qualified_symbols.append(symbol)
            bars = await self._fetch_futures_bars(data_manager, qualified_contract)
            session_bars = data_manager.filter_completed_futures_morning_bars(
                bars,
                now,
            )
            session_bars_by_symbol[symbol] = session_bars
            self._log_bar_debug(
                symbol=symbol,
                total_bar_count=0 if bars.empty else len(bars),
                session_bars=session_bars,
            )

            momentum = self.momentum_analyzer.analyze(
                session_bars,
                symbol=symbol,
                contract_local_symbol=qualified_contract.contract_local_symbol,
                contract_month=qualified_contract.contract_month,
                created_at=now,
            )
            momentum_rows.append(momentum)

            if len(session_bars) < self.detector.config.min_three_bar_bars:
                detection_result = self.detector.detect(
                    symbol,
                    bars,
                    now,
                    session_bars=session_bars,
                    scanner_direction=momentum.momentum_direction,
                )
                diagnostic_rows.extend(
                    self._convert_diagnostics(
                        diagnostics=detection_result.diagnostics,
                        momentum=momentum,
                        created_at=now,
                    )
                )
                print(f"{symbol}: NOT_ENOUGH_DATA for futures setup detection.")
                continue

            if momentum.momentum_direction == "NEUTRAL":
                diagnostic_rows.extend(
                    self._neutral_momentum_diagnostics(
                        momentum=momentum,
                        created_at=now,
                    )
                )
                continue

            detection_result = self.detector.detect(
                symbol,
                bars,
                now,
                session_bars=session_bars,
                scanner_direction=momentum.momentum_direction,
            )
            diagnostics_by_signal_key = self._detected_diagnostics_by_signal_key(
                detection_result.diagnostics
            )
            diagnostic_rows.extend(
                self._convert_diagnostics(
                    diagnostics=detection_result.diagnostics,
                    momentum=momentum,
                    created_at=now,
                )
            )
            detector_signal_count = 0
            for signal in detection_result.signals:
                converted_signal = self._convert_detector_signal_if_confirmed(
                    signal=signal,
                    diagnostics_by_signal_key=diagnostics_by_signal_key,
                    momentum=momentum,
                    created_at=now,
                )
                if converted_signal is None:
                    continue
                detector_signal_count += 1
                signal_rows.append(converted_signal)

            if detector_signal_count == 0:
                print(
                    f"{symbol}: momentum {momentum.momentum_direction}; no valid "
                    "3-Bar / 4-Bar Play setup detected."
                )

        save_result = self._save_all(
            momentum_rows=momentum_rows,
            signal_rows=signal_rows,
            diagnostic_rows=diagnostic_rows,
            session_bars_by_symbol=session_bars_by_symbol,
            detection_time=now,
            output_dir=data_manager.scanner_config.output_dir,
        )
        self._print_summary(
            result=save_result,
            contracts_qualified=qualified_symbols,
            symbols_skipped=skipped_symbols,
            momentum_rows=momentum_rows,
        )
        return save_result

    async def _fetch_futures_bars(
        self,
        data_manager: IBDataManager,
        qualified_contract: QualifiedFuturesContract,
    ) -> pd.DataFrame:
        """Fetch enough futures bars to include the current morning window."""
        try:
            return await data_manager.get_contract_bars(
                qualified_contract.contract,
                duration=self.config.futures_monitor_duration,
                bar_size=self.config.futures_monitor_bar_size,
                use_rth=False,
            )
        except Exception as exc:
            self.logger.warning(
                "Could not retrieve futures bars for %s: %s",
                qualified_contract.symbol,
                exc,
            )
            print(
                f"{qualified_contract.symbol}: could not retrieve futures bars - {exc}"
            )
            return pd.DataFrame()

    def _convert_signal(
        self,
        *,
        signal: SetupSignal,
        diagnostic: SetupDiagnostic | None,
        momentum: FuturesMomentumResult,
        created_at: datetime,
    ) -> FuturesSetupSignal:
        """Convert a detector signal into the futures signal CSV schema."""
        entry_trigger = float(signal.entry_trigger)
        stop_price = float(signal.stop_price)
        risk_points = self._risk_points(signal.direction, entry_trigger, stop_price)
        target_points = risk_points * float(self.config.target_r_multiple)
        target_price = (
            entry_trigger + target_points
            if signal.direction == "LONG"
            else entry_trigger - target_points
        )
        point_value = float(
            self.config.futures_point_values.get(momentum.symbol, 0.0)
        )
        futures_signal_id = self._build_futures_signal_id(
            date_text=momentum.date,
            symbol=momentum.symbol,
            setup_type=signal.setup_type,
            setup_direction=signal.direction,
            bar1_timestamp=signal.bar1_timestamp,
            trigger_timestamp=signal.trigger_timestamp,
        )
        return FuturesSetupSignal(
            futures_signal_id=futures_signal_id,
            date=momentum.date,
            timestamp=created_at,
            symbol=momentum.symbol,
            contract_local_symbol=momentum.contract_local_symbol,
            contract_month=momentum.contract_month,
            momentum_direction=momentum.momentum_direction,
            setup_direction=signal.direction,
            setup_type=signal.setup_type,
            bar1_timestamp=signal.bar1_timestamp,
            bar2_timestamp=diagnostic.bar2_timestamp if diagnostic else None,
            bar3_timestamp=diagnostic.bar3_timestamp if diagnostic else None,
            bar4_timestamp=diagnostic.bar4_timestamp if diagnostic else None,
            entry_trigger=self._round(entry_trigger),
            stop_price=self._round(stop_price),
            target_price=self._round(target_price),
            risk_points=self._round(risk_points),
            target_points=self._round(target_points),
            target_r_multiple=self._round(float(self.config.target_r_multiple)),
            point_value=self._round(point_value),
            risk_dollars_per_contract=self._round(risk_points * point_value),
            detection_time=signal.detection_time,
            status=signal.status,
        )

    def _convert_detector_signal_if_confirmed(
        self,
        *,
        signal: SetupSignal,
        diagnostics_by_signal_key: dict[tuple[str, str, str], SetupDiagnostic],
        momentum: FuturesMomentumResult,
        created_at: datetime,
    ) -> FuturesSetupSignal | None:
        """Convert only detector-confirmed futures setup signals.

        Momentum direction only decides whether the detector may look for LONG
        or SHORT candidates. A futures signal is written only when the strict
        setup detector produced a matching DETECTED diagnostic for that
        3-Bar / 4-Bar window.
        """
        if signal.direction != momentum.momentum_direction:
            self.logger.info(
                "Skipping futures signal for %s: setup direction %s did not "
                "match momentum direction %s.",
                momentum.symbol,
                signal.direction,
                momentum.momentum_direction,
            )
            return None

        matching_diagnostic = diagnostics_by_signal_key.get(
            self._signal_match_key(signal)
        )
        if matching_diagnostic is None or matching_diagnostic.result != "DETECTED":
            self.logger.info(
                "Skipping futures signal for %s: no matching strict setup "
                "diagnostic was DETECTED.",
                momentum.symbol,
            )
            return None

        return self._convert_signal(
            signal=signal,
            diagnostic=matching_diagnostic,
            momentum=momentum,
            created_at=created_at,
        )

    def _convert_diagnostics(
        self,
        *,
        diagnostics: tuple[SetupDiagnostic, ...],
        momentum: FuturesMomentumResult,
        created_at: datetime,
    ) -> list[FuturesSetupDiagnostic]:
        """Convert detector diagnostics into the futures diagnostic CSV schema."""
        rows: list[FuturesSetupDiagnostic] = []
        for diagnostic in diagnostics:
            risk_points = diagnostic.risk_per_share
            futures_diagnostic_id = self._build_futures_diagnostic_id(
                date_text=momentum.date,
                symbol=momentum.symbol,
                setup_type_checked=diagnostic.setup_type_checked,
                candidate_direction=diagnostic.candidate_direction,
                bar1_timestamp=diagnostic.bar1_timestamp,
                bar2_timestamp=diagnostic.bar2_timestamp,
                bar3_timestamp=diagnostic.bar3_timestamp,
                bar4_timestamp=diagnostic.bar4_timestamp,
                rejection_reason=diagnostic.rejection_reason,
            )
            rows.append(
                FuturesSetupDiagnostic(
                    futures_diagnostic_id=futures_diagnostic_id,
                    date=momentum.date,
                    timestamp=created_at,
                    symbol=momentum.symbol,
                    contract_local_symbol=momentum.contract_local_symbol,
                    momentum_direction=momentum.momentum_direction,
                    setup_type_checked=diagnostic.setup_type_checked,
                    candidate_direction=diagnostic.candidate_direction,
                    bar1_timestamp=diagnostic.bar1_timestamp,
                    bar2_timestamp=diagnostic.bar2_timestamp,
                    bar3_timestamp=diagnostic.bar3_timestamp,
                    bar4_timestamp=diagnostic.bar4_timestamp,
                    result=diagnostic.result,
                    rejection_reason=diagnostic.rejection_reason,
                    bar1_body_percent=self._round_optional(
                        diagnostic.bar1_body_percent
                    ),
                    bar1_close_location=self._round_optional(
                        diagnostic.bar1_close_location
                    ),
                    bar1_volume=self._round_optional(diagnostic.bar1_volume),
                    recent_avg_volume=self._round_optional(
                        diagnostic.recent_avg_volume
                    ),
                    bar2_retrace_percent=self._round_optional(
                        diagnostic.bar2_retrace_percent
                    ),
                    entry_trigger=self._round_optional(diagnostic.entry_trigger),
                    stop_price=self._round_optional(diagnostic.stop_price),
                    risk_points=self._round_optional(risk_points),
                    created_at=created_at,
                )
            )
        return rows

    def _neutral_momentum_diagnostics(
        self,
        *,
        momentum: FuturesMomentumResult,
        created_at: datetime,
    ) -> list[FuturesSetupDiagnostic]:
        """Create diagnostics explaining why setup detection was skipped."""
        rows: list[FuturesSetupDiagnostic] = []
        for setup_type in ("3_BAR", "4_BAR"):
            rejection_reason = "neutral momentum"
            diagnostic_id = self._build_futures_diagnostic_id(
                date_text=momentum.date,
                symbol=momentum.symbol,
                setup_type_checked=setup_type,
                candidate_direction="NEUTRAL",
                bar1_timestamp=None,
                bar2_timestamp=None,
                bar3_timestamp=None,
                bar4_timestamp=None,
                rejection_reason=rejection_reason,
            )
            rows.append(
                FuturesSetupDiagnostic(
                    futures_diagnostic_id=diagnostic_id,
                    date=momentum.date,
                    timestamp=created_at,
                    symbol=momentum.symbol,
                    contract_local_symbol=momentum.contract_local_symbol,
                    momentum_direction="NEUTRAL",
                    setup_type_checked=setup_type,
                    candidate_direction="NEUTRAL",
                    bar1_timestamp=None,
                    bar2_timestamp=None,
                    bar3_timestamp=None,
                    bar4_timestamp=None,
                    result="REJECTED",
                    rejection_reason=rejection_reason,
                    bar1_body_percent=None,
                    bar1_close_location=None,
                    bar1_volume=None,
                    recent_avg_volume=None,
                    bar2_retrace_percent=None,
                    entry_trigger=None,
                    stop_price=None,
                    risk_points=None,
                    created_at=created_at,
                )
            )
        return rows

    def _save_all(
        self,
        *,
        momentum_rows: list[FuturesMomentumResult],
        signal_rows: list[FuturesSetupSignal],
        diagnostic_rows: list[FuturesSetupDiagnostic],
        session_bars_by_symbol: dict[str, pd.DataFrame],
        detection_time: datetime,
        output_dir: Path,
    ) -> FuturesSaveResult:
        """Save daily futures momentum, setup, diagnostic, and outcome ledgers."""
        output_dir = dated_output_dir(output_dir, detection_time)
        output_dir.mkdir(parents=True, exist_ok=True)
        date_text = detection_time.strftime("%Y%m%d")
        momentum_path = output_dir / f"futures_momentum_{date_text}_all.csv"
        signal_path = output_dir / f"futures_setup_signals_{date_text}_all.csv"
        diagnostic_path = output_dir / (
            f"futures_setup_diagnostics_{date_text}_all.csv"
        )
        outcome_path = output_dir / f"futures_setup_outcomes_{date_text}_all.csv"

        momentum_saved, momentum_duplicates = self._append_unique_rows(
            csv_path=momentum_path,
            rows=[row.as_dict() for row in momentum_rows],
            columns=FUTURES_MOMENTUM_CSV_COLUMNS,
            id_column="momentum_id",
        )
        signals_saved, signal_duplicates = self._append_unique_rows(
            csv_path=signal_path,
            rows=[row.as_dict() for row in signal_rows],
            columns=FUTURES_SETUP_SIGNAL_CSV_COLUMNS,
            id_column="futures_signal_id",
        )
        diagnostics_saved, diagnostic_duplicates = self._append_unique_rows(
            csv_path=diagnostic_path,
            rows=[row.as_dict() for row in diagnostic_rows],
            columns=FUTURES_SETUP_DIAGNOSTIC_CSV_COLUMNS,
            id_column="futures_diagnostic_id",
        )
        diagnostic_daily = self._read_csv(
            diagnostic_path,
            FUTURES_SETUP_DIAGNOSTIC_CSV_COLUMNS,
        )
        outcomes_checked, outcomes_updated, outcome_daily_count = (
            self._update_outcomes(
                signal_path=signal_path,
                outcome_path=outcome_path,
                session_bars_by_symbol=session_bars_by_symbol,
                detection_time=detection_time,
            )
        )

        return FuturesSaveResult(
            momentum_saved=momentum_saved,
            momentum_duplicates=momentum_duplicates,
            signals_saved=signals_saved,
            signal_duplicates=signal_duplicates,
            diagnostics_generated=len(diagnostic_rows),
            diagnostics_saved=diagnostics_saved,
            diagnostic_duplicates=diagnostic_duplicates,
            daily_unique_diagnostics=len(diagnostic_daily),
            outcomes_checked=outcomes_checked,
            outcomes_updated=outcomes_updated,
            outcomes_daily_count=outcome_daily_count,
        )

    def _update_outcomes(
        self,
        *,
        signal_path: Path,
        outcome_path: Path,
        session_bars_by_symbol: dict[str, pd.DataFrame],
        detection_time: datetime,
    ) -> tuple[int, int, int]:
        """Create or update one futures outcome row per futures signal ID."""
        signal_dataframe = self._read_csv(
            signal_path,
            FUTURES_SETUP_SIGNAL_CSV_COLUMNS,
        )
        outcome_dataframe = self._read_csv(
            outcome_path,
            FUTURES_SETUP_OUTCOME_CSV_COLUMNS,
        )
        existing_by_id = {
            str(row.futures_signal_id): row._asdict()
            for row in outcome_dataframe.itertuples(index=False)
            if pd.notna(row.futures_signal_id)
        }
        updated_by_id = dict(existing_by_id)
        checked_count = 0
        updated_count = 0

        for signal_row in signal_dataframe.itertuples(index=False):
            signal_dict = signal_row._asdict()
            signal_id = str(signal_dict["futures_signal_id"])
            existing_row = existing_by_id.get(signal_id)
            existing_outcome = str(
                (existing_row or {}).get("outcome", "")
            ).strip().upper()
            if existing_outcome in FINAL_OUTCOMES:
                continue

            symbol = str(signal_dict["symbol"]).strip().upper()
            outcome = self._evaluate_outcome(
                signal_dict,
                session_bars_by_symbol.get(symbol, pd.DataFrame()),
                detection_time,
            )
            outcome_row = outcome.as_dict()
            checked_count += 1
            if existing_row is None or self._rows_differ(existing_row, outcome_row):
                updated_count += 1
            updated_by_id[signal_id] = outcome_row

        updated_dataframe = pd.DataFrame(
            updated_by_id.values(),
            columns=FUTURES_SETUP_OUTCOME_CSV_COLUMNS,
        )
        if not updated_dataframe.empty:
            updated_dataframe = updated_dataframe.drop_duplicates(
                subset=["futures_signal_id"],
                keep="last",
            )
        updated_dataframe = updated_dataframe.reindex(
            columns=FUTURES_SETUP_OUTCOME_CSV_COLUMNS
        )
        updated_dataframe.to_csv(outcome_path, index=False)
        return checked_count, updated_count, len(updated_dataframe)

    def _evaluate_outcome(
        self,
        signal_row: dict[str, Any],
        session_bars: pd.DataFrame,
        detection_time: datetime,
    ) -> FuturesSetupOutcome:
        """Evaluate one futures signal against future completed bars."""
        signal_id = str(signal_row["futures_signal_id"])
        direction = str(signal_row["setup_direction"]).strip().upper()
        trigger_timestamp = self._trigger_timestamp_from_signal_row(signal_row)
        entry_trigger = float(signal_row["entry_trigger"])
        stop_price = float(signal_row["stop_price"])
        target_price = float(signal_row["target_price"])
        risk_points = float(signal_row["risk_points"])
        point_value = float(signal_row["point_value"])
        risk_dollars = float(signal_row["risk_dollars_per_contract"])
        detection_timestamp = self._as_datetime(signal_row["detection_time"])
        bars_after_trigger = self._bars_after_trigger(
            session_bars,
            trigger_timestamp,
            detection_time,
        )

        if bars_after_trigger.empty or risk_points <= 0:
            return FuturesSetupOutcome(
                futures_signal_id=signal_id,
                date=str(signal_row["date"]),
                symbol=str(signal_row["symbol"]),
                direction=direction,
                setup_type=str(signal_row["setup_type"]),
                entry_trigger=entry_trigger,
                stop_price=stop_price,
                target_price=target_price,
                risk_points=risk_points,
                point_value=point_value,
                risk_dollars_per_contract=risk_dollars,
                trigger_timestamp=trigger_timestamp,
                detection_time=detection_timestamp,
                outcome="UNRESOLVED",
                outcome_timestamp=None,
                max_favorable_price=None,
                max_adverse_price=None,
                max_favorable_R=None,
                max_adverse_R=None,
                final_price_checked=None,
                final_timestamp_checked=None,
                bars_checked_after_trigger=0,
                notes="No completed futures bars after trigger timestamp yet.",
            )

        outcome = "UNRESOLVED"
        outcome_bar: pd.Series | None = None
        outcome_bar_index: int | None = None
        notes = "Target and stop not touched during checked futures bars."
        for bar_index, (_, bar) in enumerate(bars_after_trigger.iterrows()):
            target_hit, stop_hit = self._bar_touches_outcome(
                direction=direction,
                bar=bar,
                target_price=target_price,
                stop_price=stop_price,
            )
            if target_hit and stop_hit:
                outcome = "AMBIGUOUS"
                outcome_bar = bar
                outcome_bar_index = bar_index
                notes = "Target and stop touched in the same 5-minute futures bar."
                break
            if target_hit:
                outcome = "TARGET_HIT"
                outcome_bar = bar
                outcome_bar_index = bar_index
                notes = "Target touched before stop in checked futures bars."
                break
            if stop_hit:
                outcome = "STOP_HIT"
                outcome_bar = bar
                outcome_bar_index = bar_index
                notes = "Stop touched before target in checked futures bars."
                break

        evaluated_bars = (
            bars_after_trigger
            if outcome_bar_index is None
            else bars_after_trigger.iloc[: outcome_bar_index + 1]
        )
        metrics = self._favorable_adverse_metrics(
            direction=direction,
            entry_trigger=entry_trigger,
            risk_points=risk_points,
            bars=evaluated_bars,
        )
        final_bar = evaluated_bars.iloc[-1]
        return FuturesSetupOutcome(
            futures_signal_id=signal_id,
            date=str(signal_row["date"]),
            symbol=str(signal_row["symbol"]),
            direction=direction,
            setup_type=str(signal_row["setup_type"]),
            entry_trigger=entry_trigger,
            stop_price=stop_price,
            target_price=target_price,
            risk_points=risk_points,
            point_value=point_value,
            risk_dollars_per_contract=risk_dollars,
            trigger_timestamp=trigger_timestamp,
            detection_time=detection_timestamp,
            outcome=outcome,
            outcome_timestamp=(
                self._as_datetime(outcome_bar["date"]) if outcome_bar is not None else None
            ),
            max_favorable_price=metrics["max_favorable_price"],
            max_adverse_price=metrics["max_adverse_price"],
            max_favorable_R=metrics["max_favorable_R"],
            max_adverse_R=metrics["max_adverse_R"],
            final_price_checked=float(final_bar["close"]),
            final_timestamp_checked=self._as_datetime(final_bar["date"]),
            bars_checked_after_trigger=len(evaluated_bars),
            notes=notes,
        )

    def _print_summary(
        self,
        *,
        result: FuturesSaveResult,
        contracts_qualified: list[str],
        symbols_skipped: list[str],
        momentum_rows: list[FuturesMomentumResult],
    ) -> None:
        """Print the required futures monitor run summary."""
        long_count = sum(row.momentum_direction == "LONG" for row in momentum_rows)
        short_count = sum(row.momentum_direction == "SHORT" for row in momentum_rows)
        neutral_count = sum(
            row.momentum_direction == "NEUTRAL" for row in momentum_rows
        )
        print(
            "Contracts qualified: "
            f"{', '.join(contracts_qualified) if contracts_qualified else 'None'}"
        )
        print(
            "Symbols skipped: "
            f"{', '.join(symbols_skipped) if symbols_skipped else 'None'}"
        )
        print(f"Momentum LONG: {long_count}")
        print(f"Momentum SHORT: {short_count}")
        print(f"Momentum NEUTRAL: {neutral_count}")
        print(f"Futures setup signals detected: {result.signals_saved + result.signal_duplicates}")
        print(f"Futures signals saved: {result.signals_saved}")
        print(f"Futures duplicate signals skipped: {result.signal_duplicates}")
        print(f"Futures diagnostics saved: {result.diagnostics_saved}")
        print(f"Futures duplicate diagnostics skipped: {result.diagnostic_duplicates}")
        print(f"Futures outcomes checked: {result.outcomes_checked}")
        print(f"Futures outcomes updated: {result.outcomes_updated}")

    def _log_bar_debug(
        self,
        *,
        symbol: str,
        total_bar_count: int,
        session_bars: pd.DataFrame,
    ) -> None:
        """Print and log timestamp diagnostics for futures bar retrieval."""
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
            f"{symbol} futures bar debug - total bars retrieved: {total_bar_count}",
            (
                f"{symbol} futures bar debug - current-session bars after "
                f"filtering: {session_bar_count}"
            ),
            f"{symbol} futures bar debug - first bar timestamp: {first_timestamp}",
            f"{symbol} futures bar debug - last bar timestamp: {last_timestamp}",
            f"{symbol} futures bar debug - last 5 timestamps: {last_five}",
        )
        for message in messages:
            self.logger.info(message)
            print(message)

    @staticmethod
    def _append_unique_rows(
        *,
        csv_path: Path,
        rows: list[dict],
        columns: list[str],
        id_column: str,
    ) -> tuple[int, int]:
        """Append rows by ID while keeping one daily row per unique setup."""
        existing = FuturesSetupMonitor._read_csv(csv_path, columns)
        existing_ids = set(existing[id_column].dropna().astype(str))
        new_rows = []
        seen_ids = set(existing_ids)
        for row in rows:
            row_id = str(row.get(id_column, ""))
            if row_id in seen_ids:
                continue
            seen_ids.add(row_id)
            new_rows.append(row)

        combined = pd.concat(
            (
                existing,
                pd.DataFrame(new_rows, columns=columns),
            ),
            ignore_index=True,
        ).reindex(columns=columns)
        if not combined.empty:
            combined = combined.drop_duplicates(subset=[id_column], keep="first")
        combined.to_csv(csv_path, index=False)
        return len(new_rows), len(rows) - len(new_rows)

    @staticmethod
    def _read_csv(csv_path: Path, columns: list[str]) -> pd.DataFrame:
        """Read a daily futures CSV with stable columns."""
        if not csv_path.exists():
            return pd.DataFrame(columns=columns)
        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=columns)
        return dataframe.reindex(columns=columns)

    @staticmethod
    def _detected_diagnostics_by_signal_key(
        diagnostics: tuple[SetupDiagnostic, ...],
    ) -> dict[tuple[str, str, str], SetupDiagnostic]:
        """Index DETECTED diagnostics so signal rows can include bar2/bar3/bar4."""
        indexed: dict[tuple[str, str, str], SetupDiagnostic] = {}
        for diagnostic in diagnostics:
            if diagnostic.result != "DETECTED" or diagnostic.bar1_timestamp is None:
                continue
            key = (
                diagnostic.setup_type_checked,
                diagnostic.candidate_direction,
                diagnostic.bar1_timestamp.isoformat(),
            )
            indexed[key] = diagnostic
        return indexed

    @staticmethod
    def _signal_match_key(signal: SetupSignal) -> tuple[str, str, str]:
        """Return the diagnostic lookup key for one detector signal."""
        return (
            signal.setup_type,
            signal.direction,
            signal.bar1_timestamp.isoformat(),
        )

    @staticmethod
    def _build_futures_signal_id(
        *,
        date_text: str,
        symbol: str,
        setup_type: str,
        setup_direction: str,
        bar1_timestamp: datetime,
        trigger_timestamp: datetime,
    ) -> str:
        """Build the futures signal ID used for duplicate prevention."""
        return "|".join(
            (
                date_text,
                symbol,
                setup_type,
                setup_direction,
                bar1_timestamp.isoformat(),
                trigger_timestamp.isoformat(),
            )
        )

    @classmethod
    def _build_futures_diagnostic_id(
        cls,
        *,
        date_text: str,
        symbol: str,
        setup_type_checked: str,
        candidate_direction: str,
        bar1_timestamp: object,
        bar2_timestamp: object,
        bar3_timestamp: object,
        bar4_timestamp: object,
        rejection_reason: str,
    ) -> str:
        """Build the futures diagnostic ID used for duplicate prevention."""
        return "|".join(
            (
                date_text,
                symbol,
                setup_type_checked,
                candidate_direction,
                cls._timestamp_id_value(bar1_timestamp),
                cls._timestamp_id_value(bar2_timestamp),
                cls._timestamp_id_value(bar3_timestamp),
                cls._timestamp_id_value(bar4_timestamp),
                str(rejection_reason or ""),
            )
        )

    @staticmethod
    def _trigger_timestamp_from_signal_row(signal_row: dict[str, Any]) -> datetime:
        """Use Bar 3 for 3-Bar and Bar 4 for 4-Bar outcome tracking."""
        if str(signal_row.get("setup_type", "")).upper() == "4_BAR":
            value = signal_row.get("bar4_timestamp") or signal_row.get("bar3_timestamp")
        else:
            value = signal_row.get("bar3_timestamp")
        return FuturesSetupMonitor._as_datetime(value)

    @staticmethod
    def _bars_after_trigger(
        session_bars: pd.DataFrame,
        trigger_timestamp: datetime,
        detection_time: datetime,
    ) -> pd.DataFrame:
        """Keep current-day futures bars strictly after the trigger candle."""
        columns = ["date", "open", "high", "low", "close", "volume"]
        if session_bars is None or session_bars.empty:
            return pd.DataFrame(columns=columns)
        if not set(columns).issubset(session_bars.columns):
            return pd.DataFrame(columns=columns)

        bars = session_bars.copy()
        bars["date"] = pd.to_datetime(bars["date"], errors="coerce")
        for column in ("open", "high", "low", "close", "volume"):
            bars[column] = pd.to_numeric(bars[column], errors="coerce")
        bars = bars.dropna(subset=columns).sort_values("date").reset_index(drop=True)
        if bars.empty:
            return bars

        trigger = pd.Timestamp(trigger_timestamp)
        if trigger.tzinfo is None and bars["date"].dt.tz is not None:
            trigger = trigger.tz_localize(bars["date"].dt.tz)
        elif trigger.tzinfo is not None and bars["date"].dt.tz is not None:
            trigger = trigger.tz_convert(bars["date"].dt.tz)
        elif trigger.tzinfo is not None and bars["date"].dt.tz is None:
            trigger = trigger.tz_localize(None)

        return bars[
            (bars["date"].dt.date == pd.Timestamp(detection_time).date())
            & (bars["date"] > trigger)
        ].copy().reset_index(drop=True)

    @staticmethod
    def _bar_touches_outcome(
        *,
        direction: str,
        bar: pd.Series,
        target_price: float,
        stop_price: float,
    ) -> tuple[bool, bool]:
        """Return target/stop touches for one completed futures candle."""
        if direction == "LONG":
            return float(bar["high"]) >= target_price, float(bar["low"]) <= stop_price
        if direction == "SHORT":
            return float(bar["low"]) <= target_price, float(bar["high"]) >= stop_price
        return False, False

    @staticmethod
    def _favorable_adverse_metrics(
        *,
        direction: str,
        entry_trigger: float,
        risk_points: float,
        bars: pd.DataFrame,
    ) -> dict[str, float | None]:
        """Calculate futures MFE/MAE in price and R multiples."""
        if bars.empty or risk_points <= 0:
            return {
                "max_favorable_price": None,
                "max_adverse_price": None,
                "max_favorable_R": None,
                "max_adverse_R": None,
            }
        if direction == "LONG":
            max_favorable_price = float(bars["high"].max())
            max_adverse_price = float(bars["low"].min())
            max_favorable_r = max(
                0.0,
                (max_favorable_price - entry_trigger) / risk_points,
            )
            max_adverse_r = max(
                0.0,
                (entry_trigger - max_adverse_price) / risk_points,
            )
        else:
            max_favorable_price = float(bars["low"].min())
            max_adverse_price = float(bars["high"].max())
            max_favorable_r = max(
                0.0,
                (entry_trigger - max_favorable_price) / risk_points,
            )
            max_adverse_r = max(
                0.0,
                (max_adverse_price - entry_trigger) / risk_points,
            )
        return {
            "max_favorable_price": FuturesSetupMonitor._round(max_favorable_price),
            "max_adverse_price": FuturesSetupMonitor._round(max_adverse_price),
            "max_favorable_R": FuturesSetupMonitor._round(max_favorable_r),
            "max_adverse_R": FuturesSetupMonitor._round(max_adverse_r),
        }

    @staticmethod
    def _risk_points(direction: str, entry_trigger: float, stop_price: float) -> float:
        """Calculate futures points at risk from entry to stop."""
        if direction == "LONG":
            return entry_trigger - stop_price
        if direction == "SHORT":
            return stop_price - entry_trigger
        return 0.0

    @staticmethod
    def _rows_differ(existing_row: dict[str, Any], new_row: dict[str, Any]) -> bool:
        """Return True when an unresolved outcome row changed."""
        for column in FUTURES_SETUP_OUTCOME_CSV_COLUMNS:
            existing_value = existing_row.get(column)
            new_value = new_row.get(column)
            if pd.isna(existing_value) and pd.isna(new_value):
                continue
            if str(existing_value) != str(new_value):
                return True
        return False

    @staticmethod
    def _configured_symbols_from_config(config: ScannerConfig) -> list[str]:
        """Normalize configured futures symbols."""
        normalized: list[str] = []
        for symbol in config.futures_symbols:
            value = str(symbol).strip().upper()
            if value:
                normalized.append(value)
        return list(dict.fromkeys(normalized))

    def _configured_symbols(self) -> list[str]:
        """Return unique configured futures symbols."""
        return self._configured_symbols_from_config(self.config)

    @staticmethod
    def _timestamp_id_value(value: object) -> str:
        """Return a stable timestamp ID component."""
        if value is None or pd.isna(value):
            return ""
        if str(value).strip() == "":
            return ""
        return pd.Timestamp(value).isoformat()

    @staticmethod
    def _as_datetime(value: object) -> datetime:
        """Convert a CSV/pandas timestamp into a Python datetime."""
        return pd.Timestamp(value).to_pydatetime()

    @staticmethod
    def _format_timestamp(value: object) -> str:
        """Format one already-normalized Eastern timestamp for debug output."""
        return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S %Z")

    @staticmethod
    def _round(value: float) -> float:
        """Round futures point/price values for CSV readability."""
        return round(float(value), 6)

    @staticmethod
    def _round_optional(value: float | None) -> float | None:
        """Round optional diagnostic values while preserving blanks."""
        if value is None or pd.isna(value):
            return None
        return round(float(value), 6)
