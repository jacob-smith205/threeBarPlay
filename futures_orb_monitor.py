"""Monitor Futures ORB signals, research, and controlled PAPER execution.

Signal generation remains separate from the fail-closed MES/M2K broker PAPER
service. Futures setup, stock setup, and Bull/Bear Flag modules remain
research-only and keep their existing output files.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig, dated_output_dir
from data_manager import IBDataManager, IBKRAccountSnapshot
from futures_contract_manager import (
    FuturesContractManager,
    QualifiedFuturesContract,
)
from futures_momentum import FuturesMomentumAnalyzer
from futures_orb_detector import (
    FUTURES_ORB_DIAGNOSTIC_CSV_COLUMNS,
    FUTURES_ORB_SIGNAL_CSV_COLUMNS,
    STRATEGY_NAME,
    FuturesORBDetector,
    FuturesORBDiagnostic,
    FuturesORBSignal,
)
from futures_orb_paper_planner import FuturesORBPaperTradePlanner
from futures_orb_research import FuturesORBResearchReporter
from futures_orb_execution import FuturesORBExecutionService
from futures_orb_shadow import FuturesORBShadowPlanner
from etf_orb_research import ETFORBResearchMonitor


STOP_MODELS = (
    ("midpoint", "Midpoint"),
    ("opposite", "Opposite-side"),
    ("1_5_atr", "1.5 ATR"),
    ("2_0_atr", "2.0 ATR"),
)

STOP_MODEL_FIELDS = {
    "midpoint": {
        "risk_points": "risk_midpoint_points",
        "target_1R": "target_1R_midpoint",
        "target_1_5R": "target_1_5R_midpoint",
        "target_2R": "target_2R_midpoint",
        "outcome_1R": "outcome_1R_midpoint",
        "outcome_1_5R": "outcome_1_5R_midpoint",
        "outcome_2R": "outcome_2R_midpoint",
        "outcome_stop": "outcome_stop_midpoint",
        "first_outcome": "first_outcome_midpoint",
        "first_outcome_time": "first_outcome_time_midpoint",
        "breakeven_result": "breakeven_after_1R_result_midpoint",
        "max_favorable_R": "max_favorable_R_midpoint",
        "max_adverse_R": "max_adverse_R_midpoint",
    },
    "opposite": {
        "risk_points": "risk_opposite_points",
        "target_1R": "target_1R_opposite",
        "target_1_5R": "target_1_5R_opposite",
        "target_2R": "target_2R_opposite",
        "outcome_1R": "outcome_1R_opposite",
        "outcome_1_5R": "outcome_1_5R_opposite",
        "outcome_2R": "outcome_2R_opposite",
        "outcome_stop": "outcome_stop_opposite_side",
        "first_outcome": "first_outcome_opposite",
        "first_outcome_time": "first_outcome_time_opposite",
        "breakeven_result": "breakeven_after_1R_result_opposite",
        "max_favorable_R": "max_favorable_R_opposite",
        "max_adverse_R": "max_adverse_R_opposite",
    },
    "1_5_atr": {
        "risk_points": "risk_1_5_atr_points",
        "target_1R": "target_1R_1_5_atr",
        "target_1_5R": "target_1_5R_1_5_atr",
        "target_2R": "target_2R_1_5_atr",
        "outcome_1R": "outcome_1R_1_5_atr",
        "outcome_1_5R": "outcome_1_5R_1_5_atr",
        "outcome_2R": "outcome_2R_1_5_atr",
        "outcome_stop": "outcome_stop_1_5_atr",
        "first_outcome": "first_outcome_1_5_atr",
        "first_outcome_time": "first_outcome_time_1_5_atr",
        "breakeven_result": "breakeven_after_1R_result_1_5_atr",
        "max_favorable_R": "max_favorable_R_1_5_atr",
        "max_adverse_R": "max_adverse_R_1_5_atr",
    },
    "2_0_atr": {
        "risk_points": "risk_2_0_atr_points",
        "target_1R": "target_1R_2_0_atr",
        "target_1_5R": "target_1_5R_2_0_atr",
        "target_2R": "target_2R_2_0_atr",
        "outcome_1R": "outcome_1R_2_0_atr",
        "outcome_1_5R": "outcome_1_5R_2_0_atr",
        "outcome_2R": "outcome_2R_2_0_atr",
        "outcome_stop": "outcome_stop_2_0_atr",
        "first_outcome": "first_outcome_2_0_atr",
        "first_outcome_time": "first_outcome_time_2_0_atr",
        "breakeven_result": "breakeven_after_1R_result_2_0_atr",
        "max_favorable_R": "max_favorable_R_2_0_atr",
        "max_adverse_R": "max_adverse_R_2_0_atr",
    },
}

FUTURES_ORB_COMPARISON_REVIEW_COLUMNS = [
    "date",
    "symbol",
    "local_symbol",
    "contract_month",
    "strategy_name",
    "orb_window_minutes",
    "direction",
    "signal_detected",
    "signal_id",
    "entry_time",
    "entry_price",
    "opening_range_size",
    "opening_range_size_atr_multiple",
    "point_value",
    "risk_cap_dollars",
]
for _model, _label in STOP_MODELS:
    FUTURES_ORB_COMPARISON_REVIEW_COLUMNS.extend(
        [
            f"risk_{_model}_points",
            f"risk_{_model}_dollars_per_contract",
            f"contracts_{_model}_at_risk_cap",
            f"actual_risk_{_model}_dollars",
            f"trade_allowed_{_model}_at_risk_cap",
            f"pnl_if_exit_1R_{_model}",
            f"pnl_if_exit_1_5R_{_model}",
            f"pnl_if_exit_2R_{_model}",
            f"pnl_if_stop_hit_{_model}",
            f"pnl_full_exit_1R_{_model}",
            f"pnl_full_exit_1_5R_{_model}",
            f"pnl_full_exit_2R_{_model}",
            f"pnl_breakeven_after_1R_{_model}",
            f"pnl_partial_1R_runner_1_5R_{_model}",
            f"pnl_partial_1R_runner_2R_{_model}",
            f"pnl_partial_1R_runner_measured_move_{_model}",
            f"first_outcome_{_model}",
            f"first_outcome_time_{_model}",
        ]
    )
FUTURES_ORB_COMPARISON_REVIEW_COLUMNS.extend(
    [
        "hit_1R_any_model",
        "hit_1_5R_any_model",
        "hit_2R_any_model",
        "hit_measured_move",
        "best_stop_model_by_realized_pnl",
        "best_management_model_by_realized_pnl",
        "best_realized_pnl",
        "worst_realized_pnl",
        "max_favorable_points",
        "max_adverse_points",
        "max_favorable_dollars_per_contract",
        "max_adverse_dollars_per_contract",
        "plain_english_result",
        "notes",
    ]
)

FUTURES_ORB_DAILY_SUMMARY_COLUMNS = [
    "date",
    "symbol",
    "local_symbol",
    "orb_window_minutes",
    "direction",
    "signal_detected",
    "entry_time",
    "entry_price",
    "best_trade_allowed_under_risk_cap",
    "best_stop_model_by_realized_pnl",
    "best_management_model_by_realized_pnl",
    "best_realized_pnl",
    "hit_1R_any_model",
    "hit_1_5R_any_model",
    "hit_2R_any_model",
    "hit_measured_move",
    "max_favorable_points",
    "max_adverse_points",
    "plain_english_result",
]


@dataclass(frozen=True, slots=True)
class FuturesORBOutcome:
    """One outcome row comparing all ORB stop and management models."""

    date: str
    symbol: str
    local_symbol: str
    contract_month: str
    strategy_name: str
    orb_window_minutes: int
    direction: str
    signal_id: str
    breakout_candle_time: datetime
    entry_price: float
    stop_midpoint: float
    stop_opposite_side: float
    stop_1_5_atr: float
    stop_2_0_atr: float
    target_1R_midpoint: float
    target_1_5R_midpoint: float
    target_2R_midpoint: float
    target_1R_opposite: float
    target_1_5R_opposite: float
    target_2R_opposite: float
    target_1R_1_5_atr: float
    target_1_5R_1_5_atr: float
    target_2R_1_5_atr: float
    target_1R_2_0_atr: float
    target_1_5R_2_0_atr: float
    target_2R_2_0_atr: float
    measured_move_target: float
    outcome_1R_midpoint: str
    outcome_1_5R_midpoint: str
    outcome_2R_midpoint: str
    outcome_1R_opposite: str
    outcome_1_5R_opposite: str
    outcome_2R_opposite: str
    outcome_1R_1_5_atr: str
    outcome_1_5R_1_5_atr: str
    outcome_2R_1_5_atr: str
    outcome_1R_2_0_atr: str
    outcome_1_5R_2_0_atr: str
    outcome_2R_2_0_atr: str
    outcome_measured_move: str
    outcome_stop_midpoint: str
    outcome_stop_opposite_side: str
    outcome_stop_1_5_atr: str
    outcome_stop_2_0_atr: str
    first_outcome_midpoint: str
    first_outcome_opposite: str
    first_outcome_1_5_atr: str
    first_outcome_2_0_atr: str
    first_outcome_time_midpoint: datetime | None
    first_outcome_time_opposite: datetime | None
    first_outcome_time_1_5_atr: datetime | None
    first_outcome_time_2_0_atr: datetime | None
    max_favorable_points: float | None
    max_adverse_points: float | None
    max_favorable_R_midpoint: float | None
    max_adverse_R_midpoint: float | None
    max_favorable_R_opposite: float | None
    max_adverse_R_opposite: float | None
    max_favorable_R_1_5_atr: float | None
    max_adverse_R_1_5_atr: float | None
    max_favorable_R_2_0_atr: float | None
    max_adverse_R_2_0_atr: float | None
    breakeven_after_1R_result_midpoint: str
    breakeven_after_1R_result_opposite: str
    breakeven_after_1R_result_1_5_atr: str
    breakeven_after_1R_result_2_0_atr: str
    partial_1R_runner_to_1_5R_result: str
    partial_1R_runner_to_2R_result: str
    partial_1R_runner_to_measured_move_result: str
    final_price_checked: float | None
    final_time_checked: datetime | None
    notes: str

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for field_name in (
            "breakout_candle_time",
            "first_outcome_time_midpoint",
            "first_outcome_time_opposite",
            "first_outcome_time_1_5_atr",
            "first_outcome_time_2_0_atr",
            "final_time_checked",
        ):
            value = row[field_name]
            row[field_name] = value.isoformat() if value is not None else None
        return row


FUTURES_ORB_OUTCOME_CSV_COLUMNS = [
    field.name for field in fields(FuturesORBOutcome)
]


@dataclass(frozen=True, slots=True)
class FuturesORBSaveResult:
    """Counts produced by one ORB monitor run."""

    signals_generated: int
    signals_saved: int
    signal_duplicates: int
    diagnostics_generated: int
    diagnostics_saved: int
    diagnostic_duplicates: int
    outcomes_checked: int
    outcomes_updated: int
    outcomes_daily_count: int
    comparison_rows_saved: int
    daily_summary_rows_saved: int
    paper_plan_rows_saved: int
    paper_management_rows_saved: int


class FuturesORBMonitor:
    """Run futures ORB detection, outcome tracking, and CSV persistence."""

    def __init__(
        self,
        scanner_config: ScannerConfig,
        logger: logging.Logger | None = None,
        contract_manager: FuturesContractManager | None = None,
        momentum_analyzer: FuturesMomentumAnalyzer | None = None,
        detector: FuturesORBDetector | None = None,
    ) -> None:
        """Create independent signal, research, shadow, and execution helpers."""
        self.config = scanner_config
        self.logger = logger or logging.getLogger(__name__)
        self.contract_manager = contract_manager or FuturesContractManager(
            scanner_config,
            self.logger,
        )
        self.momentum_analyzer = momentum_analyzer or FuturesMomentumAnalyzer(
            scanner_config
        )
        self.detector = detector or FuturesORBDetector(scanner_config, self.logger)
        self.research_reporter = FuturesORBResearchReporter(
            scanner_config,
            self.logger,
        )
        self.execution_service = FuturesORBExecutionService(
            scanner_config,
            self.logger,
        )
        self.shadow_planner = FuturesORBShadowPlanner(
            scanner_config,
            self.logger,
        )
        self.etf_research_monitor = ETFORBResearchMonitor(
            scanner_config,
            self.logger,
        )

    async def monitor(
        self,
        data_manager: IBDataManager,
        *,
        detection_time: datetime | None = None,
    ) -> FuturesORBSaveResult:
        """Run one ORB monitor pass for all configured futures symbols."""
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
        print("FUTURES ORB MONITOR RUN")
        print(f"Timestamp: {now.strftime('%Y-%m-%d %I:%M:%S %p %Z')}")
        print(f"ORB symbols monitored: {', '.join(symbols) if symbols else 'None'}")
        print("Futures ORB simulation: all configured research symbols.")
        print("Official IBKR PAPER execution symbols: MES, M2K only.")
        print("Futures shadow-only symbols: MNQ, MYM.")
        print("ETF ORB research-only symbols: SPY, QQQ.")
        print(
            "IBKR PAPER order placement configured: "
            f"{self.config.enable_ibkr_paper_order_placement}; "
            "live order placement: False"
        )

        if not self.config.enable_futures_orb_monitoring:
            print("Futures ORB monitoring disabled.")
            return FuturesORBSaveResult(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

        all_signals: list[FuturesORBSignal] = []
        seen_signal_windows: set[tuple[str, str, str, str, int]] = set()
        all_diagnostics: list[FuturesORBDiagnostic] = []
        bars_2min_by_signal_id: dict[str, pd.DataFrame] = {}
        management_bars_2min_by_signal_id: dict[str, pd.DataFrame] = {}
        momentum_direction_by_symbol: dict[str, str] = {}
        momentum_bars_by_symbol: dict[str, pd.DataFrame] = {}
        detection_inputs_by_symbol: dict[
            str,
            tuple[Any, pd.DataFrame, pd.DataFrame, pd.DataFrame],
        ] = {}
        qualified_symbols: list[str] = []
        qualified_contracts_by_symbol: dict[str, Any] = {}
        skipped_symbols: list[str] = []

        for symbol in symbols:
            try:
                qualified_contract = await self.contract_manager.qualify(
                    symbol,
                    data_manager,
                    as_of=now,
                )
                if qualified_contract is None:
                    skipped_symbols.append(symbol)
                    continue

                qualified_symbols.append(symbol)
                qualified_contracts_by_symbol[symbol] = qualified_contract
                bars_2min = await self._fetch_bars(
                    data_manager,
                    qualified_contract,
                    bar_size=self.config.futures_orb_entry_timeframe,
                )
                if (
                    self.config.futures_orb_runner_management_bar_size
                    == self.config.futures_orb_entry_timeframe
                ):
                    management_bars = bars_2min
                else:
                    management_bars = await self._fetch_bars(
                        data_manager,
                        qualified_contract,
                        bar_size=self.config.futures_orb_runner_management_bar_size,
                    )
                bars_5min = await self._fetch_bars(
                    data_manager,
                    qualified_contract,
                    bar_size=self.config.futures_monitor_bar_size,
                )
                health = getattr(data_manager, "futures_contract_health", None)
                if health is not None and not health.permits_bars(qualified_contract.contract):
                    qualified_contracts_by_symbol.pop(symbol, None)
                    skipped_symbols.append(symbol)
                    continue
                session_2min = self._filter_completed_orb_bars(
                    bars_2min,
                    now,
                    timeframe_minutes=self._timeframe_minutes(
                        self.config.futures_orb_entry_timeframe
                    ),
                )
                session_5min = self._filter_completed_orb_bars(
                    bars_5min,
                    now,
                    timeframe_minutes=5,
                )
                full_day_management_2min = self._filter_completed_management_bars(
                    management_bars,
                    now,
                    timeframe_minutes=self._timeframe_minutes(
                        self.config.futures_orb_runner_management_bar_size
                    ),
                )
                self._log_bar_debug(
                    symbol=symbol,
                    total_2min_count=0 if bars_2min.empty else len(bars_2min),
                    session_2min=session_2min,
                    total_5min_count=0 if bars_5min.empty else len(bars_5min),
                    session_5min=session_5min,
                )

                momentum = self.momentum_analyzer.analyze(
                    session_5min,
                    symbol=symbol,
                    contract_local_symbol=qualified_contract.contract_local_symbol,
                    contract_month=qualified_contract.contract_month,
                    created_at=now,
                )
                momentum_direction_by_symbol[symbol] = momentum.momentum_direction
                momentum_bars_by_symbol[symbol] = session_5min
                detection_inputs_by_symbol[symbol] = (
                    qualified_contract,
                    session_2min,
                    session_5min,
                    full_day_management_2min,
                )
            except Exception as exc:
                skipped_symbols.append(symbol)
                self.logger.warning(
                    "Futures ORB data preparation failed for %s: %s", symbol, exc
                )
                print(f"{symbol}: futures ORB data preparation failed - {exc}")

        # Detect only after all peer-market bars are available. The detector
        # reconstructs each symbol's momentum and cross-market state at the
        # historical candidate's own confirmation timestamp.
        for symbol, detection_inputs in detection_inputs_by_symbol.items():
            (
                qualified_contract,
                session_2min,
                session_5min,
                full_day_management_2min,
            ) = detection_inputs
            try:
                result = self.detector.detect(
                    symbol=symbol,
                    local_symbol=qualified_contract.contract_local_symbol,
                    contract_month=qualified_contract.contract_month,
                    bars_2min=session_2min,
                    bars_5min=session_5min,
                    futures_momentum_direction=momentum_direction_by_symbol.get(
                        symbol, "NEUTRAL"
                    ),
                    detection_time=now,
                    momentum_bars_by_symbol=momentum_bars_by_symbol,
                )
                accepted_signals: list[FuturesORBSignal] = []
                for signal in result.signals:
                    signal = replace(signal, contract_con_id=qualified_contract.con_id)
                    window_key = self._signal_window_key(signal.as_dict())
                    if window_key in seen_signal_windows:
                        self.logger.warning(
                            "DUPLICATE_SIGNAL_IGNORED: %s %s-minute ORB %s",
                            signal.symbol,
                            signal.orb_window_minutes,
                            window_key,
                        )
                        continue
                    seen_signal_windows.add(window_key)
                    accepted_signals.append(signal)
                all_signals.extend(accepted_signals)
                all_diagnostics.extend(result.diagnostics)
                for signal in accepted_signals:
                    bars_2min_by_signal_id[signal.signal_id] = session_2min
                    management_bars_2min_by_signal_id[signal.signal_id] = (
                        full_day_management_2min
                    )
                print(
                    f"{symbol}: ORB signals={len(accepted_signals)}, "
                    f"diagnostics={len(result.diagnostics)}, "
                    f"2-min bars={result.two_minute_bar_count}, "
                    f"5-min bars={result.five_minute_bar_count}."
                )
                if not accepted_signals and not session_2min.empty and not session_5min.empty:
                    self.logger.debug("FUTURES SESSION HEALTH: root_symbol=%s status=HEALTHY_NO_SIGNAL", symbol)
            except Exception as exc:
                if symbol not in skipped_symbols:
                    skipped_symbols.append(symbol)
                self.logger.warning("Futures ORB failed for %s: %s", symbol, exc)
                print(f"{symbol}: futures ORB failed - {exc}")

        official_account_snapshot = await self._official_simulation_account_snapshot(
            data_manager,
            all_signals,
        )
        save_result = self._save_all(
            signals=all_signals,
            diagnostics=all_diagnostics,
            bars_2min_by_signal_id=bars_2min_by_signal_id,
            management_bars_2min_by_signal_id=management_bars_2min_by_signal_id,
            momentum_direction_by_symbol=momentum_direction_by_symbol,
            detection_time=now,
            output_dir=data_manager.scanner_config.output_dir,
            official_net_liquidation=(
                official_account_snapshot.net_liquidation
                if official_account_snapshot is not None
                else None
            ),
            official_account_value_timestamp=(
                official_account_snapshot.timestamp
                if official_account_snapshot is not None
                else None
            ),
        )
        await self._run_execution_and_research(
            data_manager=data_manager,
            detection_time=now,
            qualified_contracts=qualified_contracts_by_symbol,
            bars_by_signal_id=management_bars_2min_by_signal_id,
            allow_new_entries=save_result.paper_plan_rows_saved > 0,
        )
        self._print_summary(
            save_result,
            qualified_symbols=qualified_symbols,
            skipped_symbols=skipped_symbols,
        )
        return save_result

    async def finalize_paper_management(
        self,
        data_manager: IBDataManager,
        *,
        detection_time: datetime | None = None,
    ) -> FuturesORBSaveResult:
        """Refresh existing ORB management without running new ORB detection."""
        market_zone = ZoneInfo(data_manager.scanner_config.market_timezone)
        if detection_time is None:
            now = datetime.now(market_zone)
        else:
            timestamp = pd.Timestamp(detection_time)
            if timestamp.tzinfo is None:
                now = timestamp.tz_localize(market_zone).to_pydatetime()
            else:
                now = timestamp.tz_convert(market_zone).to_pydatetime()

        output_dir = dated_output_dir(data_manager.scanner_config.output_dir, now)
        output_dir.mkdir(parents=True, exist_ok=True)
        date_text = now.strftime("%Y%m%d")
        signal_path = output_dir / f"futures_orb_signals_{date_text}_all.csv"
        outcome_path = output_dir / f"futures_orb_outcomes_{date_text}_all.csv"
        signals = self._read_csv(signal_path, FUTURES_ORB_SIGNAL_CSV_COLUMNS)
        management_bars_by_signal_id: dict[str, pd.DataFrame] = {}
        qualified_contracts_by_symbol: dict[str, Any] = {}
        qualified_symbols: list[str] = []
        skipped_symbols: list[str] = []

        print("FUTURES ORB PAPER MANAGEMENT REFRESH")
        print(f"Timestamp: {now.strftime('%Y-%m-%d %I:%M:%S %p %Z')}")
        print("Mode: manage existing ORB trades only; no new ORB entries.")
        print("Broker PAPER management may modify/exit recognized MES/M2K positions.")
        print(f"Signal ledger: {signal_path}")

        if signals.empty:
            print("No Futures ORB signals found for this date; nothing to finalize.")
        else:
            symbols = sorted(
                {
                    str(symbol).strip().upper()
                    for symbol in signals["symbol"].dropna().tolist()
                    if str(symbol).strip()
                }
            )
            print(
                "Futures ORB symbols with existing signals: "
                f"{', '.join(symbols) if symbols else 'None'}"
            )
            for symbol in symbols:
                try:
                    qualified_contract = await self.contract_manager.qualify(
                        symbol,
                        data_manager,
                        as_of=now,
                    )
                    if qualified_contract is None:
                        skipped_symbols.append(symbol)
                        continue

                    qualified_symbols.append(symbol)
                    qualified_contracts_by_symbol[symbol] = qualified_contract
                    management_bars = await self._fetch_bars(
                        data_manager,
                        qualified_contract,
                        bar_size=self.config.futures_orb_runner_management_bar_size,
                    )
                    full_day_management_bars = self._filter_completed_management_bars(
                        management_bars,
                        now,
                        timeframe_minutes=self._timeframe_minutes(
                            self.config.futures_orb_runner_management_bar_size
                        ),
                    )
                    signal_ids = signals.loc[
                        (signals["symbol"].astype(str).str.upper() == symbol)
                        & (signals["local_symbol"].astype(str)
                           == qualified_contract.contract_local_symbol)
                        & (signals["contract_month"].astype(str)
                           == qualified_contract.contract_month),
                        "signal_id",
                    ]
                    for signal_id in signal_ids.dropna().astype(str):
                        management_bars_by_signal_id[signal_id] = (
                            full_day_management_bars
                        )
                    print(
                        f"{symbol}: existing ORB signals={len(signal_ids)}, "
                        f"management bars={len(full_day_management_bars)}."
                    )
                except Exception as exc:
                    skipped_symbols.append(symbol)
                    self.logger.warning(
                        "Futures ORB EOD finalization failed for %s: %s",
                        symbol,
                        exc,
                    )
                    print(f"{symbol}: futures ORB EOD finalization failed - {exc}")

        paper_plan_rows_saved = 0
        paper_management_rows_saved = 0
        try:
            paper_plan_result = FuturesORBPaperTradePlanner(
                self.config,
                self.logger,
            ).create_daily_plan_files(
                signal_path=signal_path,
                outcome_path=outcome_path,
                output_dir=output_dir,
                detection_time=now,
                bars_2min_by_signal_id=management_bars_by_signal_id,
            )
            paper_plan_rows_saved = (
                paper_plan_result.plan_count + paper_plan_result.skipped_count
            )
            paper_management_rows_saved = paper_plan_result.management_row_count
        except Exception as exc:
            self.logger.exception("Futures ORB EOD paper planner failed.")
            print(f"Futures ORB EOD paper planner failed: {exc}")
            print("No orders were placed.")

        await self._run_execution_and_research(
            data_manager=data_manager,
            detection_time=now,
            qualified_contracts=qualified_contracts_by_symbol,
            bars_by_signal_id=management_bars_by_signal_id,
            allow_new_entries=False,
        )

        result = FuturesORBSaveResult(
            signals_generated=0,
            signals_saved=0,
            signal_duplicates=0,
            diagnostics_generated=0,
            diagnostics_saved=0,
            diagnostic_duplicates=0,
            outcomes_checked=0,
            outcomes_updated=0,
            outcomes_daily_count=0,
            comparison_rows_saved=0,
            daily_summary_rows_saved=0,
            paper_plan_rows_saved=paper_plan_rows_saved,
            paper_management_rows_saved=paper_management_rows_saved,
        )
        self._print_summary(
            result,
            qualified_symbols=qualified_symbols,
            skipped_symbols=skipped_symbols,
        )
        return result

    async def _official_simulation_account_snapshot(
        self,
        data_manager: IBDataManager,
        signals: list[FuturesORBSignal],
    ) -> IBKRAccountSnapshot | None:
        """Give the official simulator the same current account basis as execution."""
        active_symbols = {
            symbol.upper() for symbol in self.config.futures_orb_paper_active_symbols
        }
        if not any(signal.symbol.upper() in active_symbols for signal in signals):
            return None
        try:
            snapshot = await data_manager.get_account_snapshot(
                self.config.expected_ibkr_paper_account
            )
        except Exception as exc:
            self.logger.warning(
                "Current NetLiquidation unavailable for ORB simulation sizing: %s",
                exc,
            )
            return None
        return snapshot

    async def _run_execution_and_research(
        self,
        *,
        data_manager: IBDataManager,
        detection_time: datetime,
        qualified_contracts: dict[str, Any],
        bars_by_signal_id: dict[str, pd.DataFrame],
        allow_new_entries: bool,
    ) -> None:
        """Run isolated shadow, broker-paper, and ETF research pipelines."""
        output_dir = dated_output_dir(data_manager.scanner_config.output_dir, detection_time)
        output_dir.mkdir(parents=True, exist_ok=True)
        date_text = detection_time.strftime("%Y%m%d")
        signal_path = output_dir / f"futures_orb_signals_{date_text}_all.csv"
        outcome_path = output_dir / f"futures_orb_outcomes_{date_text}_all.csv"
        plan_path = output_dir / f"futures_orb_paper_trade_plans_{date_text}_all.csv"

        if self.config.enable_futures_orb_shadow_research:
            try:
                self.shadow_planner.create_daily_files(
                    signal_path=signal_path,
                    outcome_path=outcome_path,
                    output_dir=output_dir,
                    detection_time=detection_time,
                    bars_by_signal_id=bars_by_signal_id,
                )
            except Exception as exc:
                self.logger.exception("Futures ORB shadow planning failed.")
                print(f"Futures ORB shadow planning failed safely: {exc}")

        if self.config.enable_futures_orb_fast_execution_polling:
            print(
                "Official MES/M2K broker execution: dedicated 30-second poller; "
                "this heavy research cycle does not submit broker orders."
            )
            try:
                self.execution_service.refresh_official_simulation_outputs(
                    output_dir,
                    detection_time,
                )
            except Exception as exc:
                self.logger.warning(
                    "Official execution/simulation reconciliation failed: %s",
                    exc,
                )
        else:
            try:
                await self.execution_service.process_cycle(
                    data_manager,
                    plan_path=plan_path,
                    qualified_contracts=qualified_contracts,
                    bars_by_signal_id=bars_by_signal_id,
                    as_of=detection_time,
                    allow_new_entries=allow_new_entries,
                )
            except Exception as exc:
                self.logger.exception("Official Futures ORB PAPER execution cycle failed closed.")
                print(f"Official Futures ORB PAPER execution failed closed: {exc}")

        try:
            await self.etf_research_monitor.monitor(
                data_manager,
                detection_time=detection_time,
                output_dir=output_dir,
            )
        except Exception as exc:
            self.logger.exception("ETF ORB research cycle failed.")
            print(f"ETF ORB research failed safely: {exc}")

    async def _fetch_bars(
        self,
        data_manager: IBDataManager,
        qualified_contract: QualifiedFuturesContract,
        *,
        bar_size: str,
    ) -> pd.DataFrame:
        """Fetch historical futures bars for ORB analysis."""
        try:
            return await data_manager.get_contract_bars(
                qualified_contract.contract,
                duration=self.config.futures_monitor_duration,
                bar_size=bar_size,
                use_rth=False,
            )
        except Exception as exc:
            self.logger.warning(
                "Could not retrieve %s ORB bars for %s: %s",
                bar_size,
                qualified_contract.symbol,
                exc,
            )
            print(
                f"{qualified_contract.symbol}: could not retrieve {bar_size} "
                f"ORB bars - {exc}"
            )
            return pd.DataFrame()

    def _filter_completed_orb_bars(
        self,
        bars: pd.DataFrame,
        as_of: datetime,
        *,
        timeframe_minutes: int,
    ) -> pd.DataFrame:
        """Keep today's completed bars inside the ORB morning window."""
        if bars is None or bars.empty:
            return pd.DataFrame()
        required = {"date", "open", "high", "low", "close", "volume"}
        if not required.issubset(bars.columns):
            return pd.DataFrame()

        market_zone = ZoneInfo(self.config.market_timezone)
        reference = pd.Timestamp(as_of)
        if reference.tzinfo is None:
            reference = reference.tz_localize(market_zone)
        else:
            reference = reference.tz_convert(market_zone)

        normalized = bars.copy()
        normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")
        if normalized["date"].dt.tz is None:
            normalized["date"] = normalized["date"].dt.tz_localize(
                market_zone,
                ambiguous="NaT",
                nonexistent="shift_forward",
            )
        else:
            normalized["date"] = normalized["date"].dt.tz_convert(market_zone)
        for column in ("open", "high", "low", "close", "volume"):
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
        normalized = normalized.dropna(subset=list(required))
        normalized = normalized.sort_values("date").reset_index(drop=True)
        if normalized.empty:
            return normalized

        session_start = time.fromisoformat(self.config.futures_orb_session_start)
        session_end = time.fromisoformat(self.config.futures_orb_outcome_end_time)
        bar_duration = pd.Timedelta(minutes=timeframe_minutes)
        timestamps = normalized["date"]
        session_mask = (
            (timestamps.dt.date == reference.date())
            & timestamps.dt.time.map(lambda value: session_start <= value <= session_end)
            & ((timestamps + bar_duration) <= reference)
        )
        return normalized[session_mask].copy().reset_index(drop=True)

    def _filter_completed_management_bars(
        self,
        bars: pd.DataFrame,
        as_of: datetime,
        *,
        timeframe_minutes: int,
    ) -> pd.DataFrame:
        """Keep today's completed management bars through the EOD cutoff."""
        if bars is None or bars.empty:
            return pd.DataFrame()
        required = {"date", "open", "high", "low", "close", "volume"}
        if not required.issubset(bars.columns):
            return pd.DataFrame()

        market_zone = ZoneInfo(self.config.market_timezone)
        reference = pd.Timestamp(as_of)
        if reference.tzinfo is None:
            reference = reference.tz_localize(market_zone)
        else:
            reference = reference.tz_convert(market_zone)

        normalized = bars.copy()
        normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")
        if normalized["date"].dt.tz is None:
            normalized["date"] = normalized["date"].dt.tz_localize(
                market_zone,
                ambiguous="NaT",
                nonexistent="shift_forward",
            )
        else:
            normalized["date"] = normalized["date"].dt.tz_convert(market_zone)
        for column in ("open", "high", "low", "close", "volume"):
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
        normalized = normalized.dropna(subset=list(required))
        normalized = normalized.sort_values("date").reset_index(drop=True)
        if normalized.empty:
            return normalized

        session_start = time.fromisoformat(self.config.futures_orb_session_start)
        force_close_time = time.fromisoformat(
            self.config.futures_orb_force_close_time_et
        )
        bar_duration = pd.Timedelta(minutes=timeframe_minutes)
        timestamps = normalized["date"]
        session_mask = (
            (timestamps.dt.date == reference.date())
            & timestamps.dt.time.map(
                lambda value: session_start <= value <= force_close_time
            )
            & ((timestamps + bar_duration) <= reference)
        )
        return normalized[session_mask].copy().reset_index(drop=True)

    def _save_all(
        self,
        *,
        signals: list[FuturesORBSignal],
        diagnostics: list[FuturesORBDiagnostic],
        bars_2min_by_signal_id: dict[str, pd.DataFrame],
        management_bars_2min_by_signal_id: dict[str, pd.DataFrame],
        momentum_direction_by_symbol: dict[str, str] | None = None,
        detection_time: datetime,
        output_dir: Path,
        official_net_liquidation: float | None = None,
        official_account_value_timestamp: Any = None,
    ) -> FuturesORBSaveResult:
        """Save all ORB daily ledgers and update outcomes/comparison rows."""
        output_dir = dated_output_dir(output_dir, detection_time)
        output_dir.mkdir(parents=True, exist_ok=True)
        date_text = detection_time.strftime("%Y%m%d")
        signal_path = output_dir / f"futures_orb_signals_{date_text}_all.csv"
        diagnostic_path = output_dir / f"futures_orb_diagnostics_{date_text}_all.csv"
        outcome_path = output_dir / f"futures_orb_outcomes_{date_text}_all.csv"
        comparison_path = output_dir / f"futures_orb_comparison_{date_text}_all.csv"
        daily_summary_path = output_dir / f"futures_orb_daily_summary_{date_text}.csv"
        signal_rows = self.research_reporter.enrich_signal_rows(
            [signal.as_dict() for signal in signals],
            # Each signal carries a frozen cross-market snapshot from its own
            # confirmation time. The latest monitor-time map is intentionally
            # not used for historical quality scoring.
            None,
        )

        signals_saved, signal_duplicates = self._append_unique_signal_rows(
            csv_path=signal_path,
            rows=signal_rows,
            columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS,
            diagnostic_path=diagnostic_path,
        )
        diagnostics_saved, diagnostic_duplicates = self._append_diagnostics(
            csv_path=diagnostic_path,
            diagnostics=diagnostics,
        )
        outcomes_checked, outcomes_updated, outcome_daily_count = (
            self._update_outcomes(
                signal_path=signal_path,
                outcome_path=outcome_path,
                bars_2min_by_signal_id=bars_2min_by_signal_id,
                detection_time=detection_time,
            )
        )
        comparison_dataframe = self._build_comparison_dataframe(
            signal_path=signal_path,
            outcome_path=outcome_path,
            diagnostic_path=diagnostic_path,
        )
        comparison_saved = self._write_dataframe(
            csv_path=comparison_path,
            dataframe=comparison_dataframe,
            columns=FUTURES_ORB_COMPARISON_REVIEW_COLUMNS,
        )
        daily_summary_dataframe = self._build_daily_summary_dataframe(
            comparison_dataframe
        )
        daily_summary_saved = self._write_dataframe(
            csv_path=daily_summary_path,
            dataframe=daily_summary_dataframe,
            columns=FUTURES_ORB_DAILY_SUMMARY_COLUMNS,
        )
        paper_plan_rows_saved = 0
        paper_management_rows_saved = 0
        try:
            paper_plan_result = FuturesORBPaperTradePlanner(
                self.config,
                self.logger,
            ).create_daily_plan_files(
                signal_path=signal_path,
                outcome_path=outcome_path,
                output_dir=output_dir,
                detection_time=detection_time,
                bars_2min_by_signal_id=management_bars_2min_by_signal_id,
                official_net_liquidation=official_net_liquidation,
                official_account_value_timestamp=official_account_value_timestamp,
            )
            paper_plan_rows_saved = (
                paper_plan_result.plan_count + paper_plan_result.skipped_count
            )
            paper_management_rows_saved = paper_plan_result.management_row_count
        except Exception as exc:
            self.logger.exception("Futures ORB paper planner failed.")
            print(f"Futures ORB paper planner failed: {exc}")
            print("The bot will continue without placing any orders.")
        return FuturesORBSaveResult(
            signals_generated=len(signals),
            signals_saved=signals_saved,
            signal_duplicates=signal_duplicates,
            diagnostics_generated=len(diagnostics),
            diagnostics_saved=diagnostics_saved,
            diagnostic_duplicates=diagnostic_duplicates,
            outcomes_checked=outcomes_checked,
            outcomes_updated=outcomes_updated,
            outcomes_daily_count=outcome_daily_count,
            comparison_rows_saved=comparison_saved,
            daily_summary_rows_saved=daily_summary_saved,
            paper_plan_rows_saved=paper_plan_rows_saved,
            paper_management_rows_saved=paper_management_rows_saved,
        )

    def _update_outcomes(
        self,
        *,
        signal_path: Path,
        outcome_path: Path,
        bars_2min_by_signal_id: dict[str, pd.DataFrame],
        detection_time: datetime,
    ) -> tuple[int, int, int]:
        """Create or refresh one outcome row per ORB signal ID."""
        signals = self._read_csv(signal_path, FUTURES_ORB_SIGNAL_CSV_COLUMNS)
        outcomes = self._read_csv(outcome_path, FUTURES_ORB_OUTCOME_CSV_COLUMNS)
        rows_by_id: dict[str, dict] = {
            str(row.signal_id): row._asdict()
            for row in outcomes.itertuples(index=False)
            if pd.notna(row.signal_id)
        }
        checked = 0
        updated = 0
        for signal_row in signals.itertuples(index=False):
            signal = signal_row._asdict()
            signal_id = str(signal["signal_id"])
            session_bars = bars_2min_by_signal_id.get(signal_id, pd.DataFrame())
            if session_bars.empty:
                continue
            outcome = self._evaluate_outcome(signal, session_bars, detection_time)
            outcome_row = outcome.as_dict()
            checked += 1
            if rows_by_id.get(signal_id) != outcome_row:
                updated += 1
            rows_by_id[signal_id] = outcome_row

        dataframe = pd.DataFrame(
            rows_by_id.values(),
            columns=FUTURES_ORB_OUTCOME_CSV_COLUMNS,
        )
        if not dataframe.empty:
            dataframe = dataframe.drop_duplicates(subset=["signal_id"], keep="last")
        dataframe = dataframe.reindex(columns=FUTURES_ORB_OUTCOME_CSV_COLUMNS)
        dataframe.to_csv(outcome_path, index=False)
        return checked, updated, len(dataframe)

    def _evaluate_outcome(
        self,
        signal: dict[str, Any],
        bars_2min: pd.DataFrame,
        detection_time: datetime,
    ) -> FuturesORBOutcome:
        """Evaluate a signal against future two-minute candles."""
        direction = str(signal["direction"]).strip().upper()
        entry = float(signal["entry_price"])
        breakout_time = self._as_datetime(signal["breakout_candle_time"])
        future_bars = bars_2min[bars_2min["date"] > pd.Timestamp(breakout_time)].copy()
        future_bars = future_bars.sort_values("date").reset_index(drop=True)
        risks = {
            "midpoint": float(signal["risk_midpoint_points"]),
            "opposite": float(signal["risk_opposite_points"]),
            "1_5_atr": float(signal["risk_1_5_atr_points"]),
            "2_0_atr": float(signal["risk_2_0_atr_points"]),
        }
        model_targets = {
            "midpoint": {
                "1R": float(signal["target_1R_midpoint"]),
                "1_5R": float(signal["target_1_5R_midpoint"]),
                "2R": float(signal["target_2R_midpoint"]),
            },
            "opposite": {
                "1R": float(signal["target_1R_opposite"]),
                "1_5R": float(signal["target_1_5R_opposite"]),
                "2R": float(signal["target_2R_opposite"]),
            },
            "1_5_atr": {
                "1R": float(signal["target_1R_1_5_atr"]),
                "1_5R": float(signal["target_1_5R_1_5_atr"]),
                "2R": float(signal["target_2R_1_5_atr"]),
            },
            "2_0_atr": {
                "1R": float(signal["target_1R_2_0_atr"]),
                "1_5R": float(signal["target_1_5R_2_0_atr"]),
                "2R": float(signal["target_2R_2_0_atr"]),
            },
        }
        stops = {
            "midpoint": float(signal["stop_midpoint"]),
            "opposite": float(signal["stop_opposite_side"]),
            "1_5_atr": float(signal["stop_1_5_atr"]),
            "2_0_atr": float(signal["stop_2_0_atr"]),
        }
        model_results = {
            model: self._evaluate_stop_model(
                direction=direction,
                entry_price=entry,
                stop_price=stops[model],
                targets=model_targets[model],
                bars=future_bars,
            )
            for model in stops
        }
        metrics = self._favorable_adverse_metrics(direction, entry, future_bars)
        measured_move_status = self._level_status(
            direction=direction,
            bars=future_bars,
            level=float(signal["measured_move_target"]),
            level_type="TARGET",
        )
        partial_1_5 = self._partial_runner_result(
            direction=direction,
            entry_price=entry,
            first_1r_time=model_results["midpoint"]["first_1R_time"],
            target=float(signal["target_1_5R_midpoint"]),
            bars=future_bars,
        )
        partial_2 = self._partial_runner_result(
            direction=direction,
            entry_price=entry,
            first_1r_time=model_results["midpoint"]["first_1R_time"],
            target=float(signal["target_2R_midpoint"]),
            bars=future_bars,
        )
        partial_measured = self._partial_runner_result(
            direction=direction,
            entry_price=entry,
            first_1r_time=model_results["midpoint"]["first_1R_time"],
            target=float(signal["measured_move_target"]),
            bars=future_bars,
        )
        final_bar = future_bars.iloc[-1] if not future_bars.empty else None
        return FuturesORBOutcome(
            date=str(signal["date"]),
            symbol=str(signal["symbol"]),
            local_symbol=str(signal["local_symbol"]),
            contract_month=str(signal["contract_month"]),
            strategy_name=STRATEGY_NAME,
            orb_window_minutes=int(signal["orb_window_minutes"]),
            direction=direction,
            signal_id=str(signal["signal_id"]),
            breakout_candle_time=breakout_time,
            entry_price=self._round(entry),
            stop_midpoint=self._round(stops["midpoint"]),
            stop_opposite_side=self._round(stops["opposite"]),
            stop_1_5_atr=self._round(stops["1_5_atr"]),
            stop_2_0_atr=self._round(stops["2_0_atr"]),
            target_1R_midpoint=self._round(model_targets["midpoint"]["1R"]),
            target_1_5R_midpoint=self._round(model_targets["midpoint"]["1_5R"]),
            target_2R_midpoint=self._round(model_targets["midpoint"]["2R"]),
            target_1R_opposite=self._round(model_targets["opposite"]["1R"]),
            target_1_5R_opposite=self._round(model_targets["opposite"]["1_5R"]),
            target_2R_opposite=self._round(model_targets["opposite"]["2R"]),
            target_1R_1_5_atr=self._round(model_targets["1_5_atr"]["1R"]),
            target_1_5R_1_5_atr=self._round(model_targets["1_5_atr"]["1_5R"]),
            target_2R_1_5_atr=self._round(model_targets["1_5_atr"]["2R"]),
            target_1R_2_0_atr=self._round(model_targets["2_0_atr"]["1R"]),
            target_1_5R_2_0_atr=self._round(model_targets["2_0_atr"]["1_5R"]),
            target_2R_2_0_atr=self._round(model_targets["2_0_atr"]["2R"]),
            measured_move_target=self._round(signal["measured_move_target"]),
            outcome_1R_midpoint=model_results["midpoint"]["target_status"]["1R"],
            outcome_1_5R_midpoint=model_results["midpoint"]["target_status"]["1_5R"],
            outcome_2R_midpoint=model_results["midpoint"]["target_status"]["2R"],
            outcome_1R_opposite=model_results["opposite"]["target_status"]["1R"],
            outcome_1_5R_opposite=model_results["opposite"]["target_status"]["1_5R"],
            outcome_2R_opposite=model_results["opposite"]["target_status"]["2R"],
            outcome_1R_1_5_atr=model_results["1_5_atr"]["target_status"]["1R"],
            outcome_1_5R_1_5_atr=model_results["1_5_atr"]["target_status"]["1_5R"],
            outcome_2R_1_5_atr=model_results["1_5_atr"]["target_status"]["2R"],
            outcome_1R_2_0_atr=model_results["2_0_atr"]["target_status"]["1R"],
            outcome_1_5R_2_0_atr=model_results["2_0_atr"]["target_status"]["1_5R"],
            outcome_2R_2_0_atr=model_results["2_0_atr"]["target_status"]["2R"],
            outcome_measured_move=measured_move_status,
            outcome_stop_midpoint=model_results["midpoint"]["stop_status"],
            outcome_stop_opposite_side=model_results["opposite"]["stop_status"],
            outcome_stop_1_5_atr=model_results["1_5_atr"]["stop_status"],
            outcome_stop_2_0_atr=model_results["2_0_atr"]["stop_status"],
            first_outcome_midpoint=model_results["midpoint"]["first_outcome"],
            first_outcome_opposite=model_results["opposite"]["first_outcome"],
            first_outcome_1_5_atr=model_results["1_5_atr"]["first_outcome"],
            first_outcome_2_0_atr=model_results["2_0_atr"]["first_outcome"],
            first_outcome_time_midpoint=model_results["midpoint"]["first_time"],
            first_outcome_time_opposite=model_results["opposite"]["first_time"],
            first_outcome_time_1_5_atr=model_results["1_5_atr"]["first_time"],
            first_outcome_time_2_0_atr=model_results["2_0_atr"]["first_time"],
            max_favorable_points=self._round_optional(metrics["max_favorable_points"]),
            max_adverse_points=self._round_optional(metrics["max_adverse_points"]),
            max_favorable_R_midpoint=self._r_metric(metrics["max_favorable_points"], risks["midpoint"]),
            max_adverse_R_midpoint=self._r_metric(metrics["max_adverse_points"], risks["midpoint"]),
            max_favorable_R_opposite=self._r_metric(metrics["max_favorable_points"], risks["opposite"]),
            max_adverse_R_opposite=self._r_metric(metrics["max_adverse_points"], risks["opposite"]),
            max_favorable_R_1_5_atr=self._r_metric(metrics["max_favorable_points"], risks["1_5_atr"]),
            max_adverse_R_1_5_atr=self._r_metric(metrics["max_adverse_points"], risks["1_5_atr"]),
            max_favorable_R_2_0_atr=self._r_metric(metrics["max_favorable_points"], risks["2_0_atr"]),
            max_adverse_R_2_0_atr=self._r_metric(metrics["max_adverse_points"], risks["2_0_atr"]),
            breakeven_after_1R_result_midpoint=self._breakeven_result(
                direction, entry, model_results["midpoint"], future_bars
            ),
            breakeven_after_1R_result_opposite=self._breakeven_result(
                direction, entry, model_results["opposite"], future_bars
            ),
            breakeven_after_1R_result_1_5_atr=self._breakeven_result(
                direction, entry, model_results["1_5_atr"], future_bars
            ),
            breakeven_after_1R_result_2_0_atr=self._breakeven_result(
                direction, entry, model_results["2_0_atr"], future_bars
            ),
            partial_1R_runner_to_1_5R_result=partial_1_5,
            partial_1R_runner_to_2R_result=partial_2,
            partial_1R_runner_to_measured_move_result=partial_measured,
            final_price_checked=(
                self._round_optional(final_bar["close"]) if final_bar is not None else None
            ),
            final_time_checked=(
                self._as_datetime(final_bar["date"]) if final_bar is not None else None
            ),
            notes=(
                "Outcome tracking is evaluation-only. Partial runner scenarios "
                "use the midpoint stop model as the common reference."
            ),
        )

    def _evaluate_stop_model(
        self,
        *,
        direction: str,
        entry_price: float,
        stop_price: float,
        targets: dict[str, float],
        bars: pd.DataFrame,
    ) -> dict[str, Any]:
        """Evaluate stop and target touches for one stop model."""
        target_status = {"1R": "NOT_HIT", "1_5R": "NOT_HIT", "2R": "NOT_HIT"}
        target_times = {"1R": None, "1_5R": None, "2R": None}
        stop_status = "NOT_HIT"
        stop_time = None
        first_outcome = "UNRESOLVED"
        first_time = None
        first_1r_time = None

        for _, bar in bars.iterrows():
            bar_time = self._as_datetime(bar["date"])
            stop_hit = self._touches_level(direction, bar, stop_price, "STOP")
            target_hits = {
                name: self._touches_level(direction, bar, target, "TARGET")
                for name, target in targets.items()
            }
            if stop_hit and stop_status == "NOT_HIT":
                stop_status = "HIT"
                stop_time = bar_time
            for name, did_hit in target_hits.items():
                if did_hit and target_status[name] == "NOT_HIT":
                    target_status[name] = "HIT"
                    target_times[name] = bar_time
                    if name == "1R" and first_1r_time is None:
                        first_1r_time = bar_time

            if first_outcome == "UNRESOLVED":
                hit_names = [name for name, did_hit in target_hits.items() if did_hit]
                if stop_hit and hit_names:
                    first_outcome = "AMBIGUOUS"
                    first_time = bar_time
                elif stop_hit:
                    first_outcome = "STOP_HIT"
                    first_time = bar_time
                elif hit_names:
                    first_outcome = f"TARGET_{hit_names[0]}_HIT"
                    first_time = bar_time

        return {
            "target_status": target_status,
            "target_times": target_times,
            "stop_status": stop_status,
            "stop_time": stop_time,
            "first_outcome": first_outcome,
            "first_time": first_time,
            "first_1R_time": first_1r_time,
        }

    def _breakeven_result(
        self,
        direction: str,
        entry_price: float,
        model_result: dict[str, Any],
        bars: pd.DataFrame,
    ) -> str:
        """Evaluate moving the stop to breakeven after +1R."""
        first_1r_time = model_result["first_1R_time"]
        if first_1r_time is None:
            return "NO_1R"
        if model_result["first_outcome"] == "STOP_HIT":
            return "STOP_BEFORE_1R"
        later_bars = bars[bars["date"] > pd.Timestamp(first_1r_time)]
        if self._any_level_touch(direction, later_bars, entry_price, "STOP"):
            return "BREAKEVEN_HIT_AFTER_1R"
        return "OPEN_AFTER_1R"

    def _partial_runner_result(
        self,
        *,
        direction: str,
        entry_price: float,
        first_1r_time: datetime | None,
        target: float,
        bars: pd.DataFrame,
    ) -> str:
        """Evaluate partial-at-1R with a breakeven runner stop."""
        if first_1r_time is None:
            return "NO_1R"
        later_bars = bars[bars["date"] > pd.Timestamp(first_1r_time)]
        for _, bar in later_bars.iterrows():
            target_hit = self._touches_level(direction, bar, target, "TARGET")
            breakeven_hit = self._touches_level(direction, bar, entry_price, "STOP")
            if target_hit and breakeven_hit:
                return "AMBIGUOUS"
            if target_hit:
                return "RUNNER_TARGET_HIT"
            if breakeven_hit:
                return "BREAKEVEN_HIT"
        return "UNRESOLVED_AFTER_1R"

    def _build_comparison_dataframe(
        self,
        *,
        signal_path: Path,
        outcome_path: Path,
        diagnostic_path: Path,
    ) -> pd.DataFrame:
        """Build a clean ORB comparison report from signal/outcome ledgers.

        Signals and outcomes are the source of truth. Diagnostics are used only
        to add one optional no-signal row for symbol/window combinations that
        did not produce a valid signal.
        """
        signal_dataframe = self._read_csv(signal_path, FUTURES_ORB_SIGNAL_CSV_COLUMNS)
        outcome_dataframe = self._read_csv(
            outcome_path,
            FUTURES_ORB_OUTCOME_CSV_COLUMNS,
        )
        diagnostic_dataframe = self._read_csv(
            diagnostic_path,
            FUTURES_ORB_DIAGNOSTIC_CSV_COLUMNS,
        )
        outcomes_by_signal_id = {
            str(row.signal_id): row._asdict()
            for row in outcome_dataframe.itertuples(index=False)
            if pd.notna(row.signal_id) and str(row.signal_id).strip()
        }

        rows: list[dict[str, Any]] = []
        signal_windows: set[tuple[str, str, str, str, int]] = set()
        signal_subset = [
            "date",
            "symbol",
            "local_symbol",
            "contract_month",
            "orb_window_minutes",
            "signal_id",
        ]
        if not signal_dataframe.empty:
            clean_signals = signal_dataframe.dropna(subset=["signal_id"]).copy()
            clean_signals["orb_window_minutes"] = pd.to_numeric(
                clean_signals["orb_window_minutes"],
                errors="coerce",
            )
            clean_signals = clean_signals.dropna(subset=["orb_window_minutes"])
            clean_signals["orb_window_minutes"] = clean_signals[
                "orb_window_minutes"
            ].astype(int)
            clean_signals = clean_signals.drop_duplicates(
                subset=signal_subset,
                keep="last",
            )
            for _, signal_row in clean_signals.iterrows():
                signal = signal_row.to_dict()
                signal_id = str(signal.get("signal_id", "")).strip()
                signal_windows.add(self._signal_window_key(signal))
                rows.append(
                    self._comparison_row_from_signal(
                        signal,
                        outcomes_by_signal_id.get(signal_id, {}),
                    )
                )

        rows.extend(
            self._no_signal_rows_from_diagnostics(
                diagnostic_dataframe,
                signal_windows,
            )
        )

        dataframe = pd.DataFrame(rows, columns=FUTURES_ORB_COMPARISON_REVIEW_COLUMNS)
        if not dataframe.empty:
            dataframe = dataframe.drop_duplicates(
                subset=[
                    "date",
                    "symbol",
                    "local_symbol",
                    "contract_month",
                    "orb_window_minutes",
                    "signal_id",
                ],
                keep="last",
            )
            dataframe = dataframe.sort_values(
                by=[
                    "date",
                    "symbol",
                    "orb_window_minutes",
                    "signal_detected",
                    "signal_id",
                ],
                ascending=[True, True, True, False, True],
            )
        return dataframe.reindex(columns=FUTURES_ORB_COMPARISON_REVIEW_COLUMNS)

    def _comparison_row_from_signal(
        self,
        signal: dict[str, Any],
        outcome: dict[str, Any],
    ) -> dict[str, Any]:
        """Create one rich comparison row for one actual ORB signal."""
        symbol = str(signal.get("symbol", "")).strip().upper()
        direction = str(signal.get("direction", "")).strip().upper()
        point_value = self._point_value_for_signal(signal)
        risk_cap = float(self.config.futures_orb_risk_dollars_per_trade)
        partial_percent = float(self.config.futures_orb_partial_profit_percent)
        partial_percent = min(max(partial_percent, 0.0), 1.0)

        row = self._blank_comparison_row()
        row.update(
            {
                "date": signal.get("date"),
                "symbol": symbol,
                "local_symbol": signal.get("local_symbol"),
                "contract_month": signal.get("contract_month"),
                "strategy_name": STRATEGY_NAME,
                "orb_window_minutes": self._as_int(signal.get("orb_window_minutes")),
                "direction": direction,
                "signal_detected": True,
                "signal_id": signal.get("signal_id"),
                "entry_time": signal.get("breakout_candle_time"),
                "entry_price": self._as_float(signal.get("entry_price")),
                "opening_range_size": self._as_float(signal.get("opening_range_size")),
                "opening_range_size_atr_multiple": self._as_float(
                    signal.get("opening_range_size_atr_multiple")
                ),
                "point_value": point_value,
                "risk_cap_dollars": risk_cap,
                "hit_1R_any_model": self._any_outcome_hit(outcome, "outcome_1R"),
                "hit_1_5R_any_model": self._any_outcome_hit(outcome, "outcome_1_5R"),
                "hit_2R_any_model": self._any_outcome_hit(outcome, "outcome_2R"),
                "hit_measured_move": self._text(
                    outcome.get("outcome_measured_move")
                )
                == "HIT",
                "max_favorable_points": self._as_float(
                    outcome.get("max_favorable_points")
                ),
                "max_adverse_points": self._as_float(
                    outcome.get("max_adverse_points")
                ),
            }
        )
        row["max_favorable_dollars_per_contract"] = self._points_to_dollars(
            row["max_favorable_points"],
            point_value,
        )
        row["max_adverse_dollars_per_contract"] = self._points_to_dollars(
            row["max_adverse_points"],
            point_value,
        )

        realized_candidates: list[tuple[str, str, float]] = []
        for model, _label in STOP_MODELS:
            model_fields = STOP_MODEL_FIELDS[model]
            sizing = self._contract_sizing(
                risk_points=self._as_float(signal.get(model_fields["risk_points"])),
                point_value=point_value,
                risk_cap=risk_cap,
            )
            actual_risk = sizing["actual_risk_dollars"]
            trade_allowed = bool(sizing["trade_allowed"])
            first_outcome = self._text(
                outcome.get(model_fields["first_outcome"]),
                default="PENDING",
            )
            outcome_1r = self._text(outcome.get(model_fields["outcome_1R"]))
            outcome_1_5r = self._text(outcome.get(model_fields["outcome_1_5R"]))
            outcome_2r = self._text(outcome.get(model_fields["outcome_2R"]))
            outcome_stop = self._text(outcome.get(model_fields["outcome_stop"]))
            breakeven_result = self._text(
                outcome.get(model_fields["breakeven_result"])
            )
            measured_move_r = self._measured_move_r(
                signal=signal,
                risk_points=sizing["risk_points"],
                direction=direction,
            )

            pnl_1r = self._full_exit_pnl(
                trade_allowed=trade_allowed,
                actual_risk_dollars=actual_risk,
                first_outcome=first_outcome,
                target_status=outcome_1r,
                stop_status=outcome_stop,
                r_multiple=1.0,
            )
            pnl_1_5r = self._full_exit_pnl(
                trade_allowed=trade_allowed,
                actual_risk_dollars=actual_risk,
                first_outcome=first_outcome,
                target_status=outcome_1_5r,
                stop_status=outcome_stop,
                r_multiple=1.5,
            )
            pnl_2r = self._full_exit_pnl(
                trade_allowed=trade_allowed,
                actual_risk_dollars=actual_risk,
                first_outcome=first_outcome,
                target_status=outcome_2r,
                stop_status=outcome_stop,
                r_multiple=2.0,
            )
            pnl_stop = self._stop_hit_pnl(
                trade_allowed=trade_allowed,
                actual_risk_dollars=actual_risk,
                stop_status=outcome_stop,
            )
            pnl_breakeven = self._breakeven_after_1r_pnl(
                trade_allowed=trade_allowed,
                actual_risk_dollars=actual_risk,
                first_outcome=first_outcome,
                one_r_status=outcome_1r,
                stop_status=outcome_stop,
                breakeven_result=breakeven_result,
            )
            pnl_partial_1_5r = self._partial_runner_pnl(
                trade_allowed=trade_allowed,
                actual_risk_dollars=actual_risk,
                partial_percent=partial_percent,
                first_outcome=first_outcome,
                one_r_status=outcome_1r,
                stop_status=outcome_stop,
                runner_target_status=outcome_1_5r,
                runner_r_multiple=1.5,
                breakeven_result=breakeven_result,
            )
            pnl_partial_2r = self._partial_runner_pnl(
                trade_allowed=trade_allowed,
                actual_risk_dollars=actual_risk,
                partial_percent=partial_percent,
                first_outcome=first_outcome,
                one_r_status=outcome_1r,
                stop_status=outcome_stop,
                runner_target_status=outcome_2r,
                runner_r_multiple=2.0,
                breakeven_result=breakeven_result,
            )
            pnl_partial_measured = self._partial_runner_pnl(
                trade_allowed=trade_allowed,
                actual_risk_dollars=actual_risk,
                partial_percent=partial_percent,
                first_outcome=first_outcome,
                one_r_status=outcome_1r,
                stop_status=outcome_stop,
                runner_target_status=self._text(outcome.get("outcome_measured_move")),
                runner_r_multiple=measured_move_r,
                breakeven_result=breakeven_result,
            )

            model_values = {
                f"risk_{model}_points": sizing["risk_points"],
                f"risk_{model}_dollars_per_contract": sizing[
                    "risk_dollars_per_contract"
                ],
                f"contracts_{model}_at_risk_cap": sizing["contracts"],
                f"actual_risk_{model}_dollars": actual_risk,
                f"trade_allowed_{model}_at_risk_cap": trade_allowed,
                f"pnl_if_exit_1R_{model}": pnl_1r,
                f"pnl_if_exit_1_5R_{model}": pnl_1_5r,
                f"pnl_if_exit_2R_{model}": pnl_2r,
                f"pnl_if_stop_hit_{model}": pnl_stop,
                f"pnl_full_exit_1R_{model}": pnl_1r,
                f"pnl_full_exit_1_5R_{model}": pnl_1_5r,
                f"pnl_full_exit_2R_{model}": pnl_2r,
                f"pnl_breakeven_after_1R_{model}": pnl_breakeven,
                f"pnl_partial_1R_runner_1_5R_{model}": pnl_partial_1_5r,
                f"pnl_partial_1R_runner_2R_{model}": pnl_partial_2r,
                f"pnl_partial_1R_runner_measured_move_{model}": (
                    pnl_partial_measured
                ),
                f"first_outcome_{model}": first_outcome,
                f"first_outcome_time_{model}": self._timestamp_text(
                    outcome.get(model_fields["first_outcome_time"])
                ),
            }
            row.update(model_values)
            if trade_allowed:
                for column_name, value in model_values.items():
                    if column_name.startswith("pnl_") and value is not None:
                        realized_candidates.append((model, column_name, float(value)))

        self._apply_best_worst_summary(row, realized_candidates)
        row["plain_english_result"] = self._plain_english_result(row)
        row["notes"] = (
            "Comparison row built from futures_orb_signals and "
            "futures_orb_outcomes source-of-truth files."
        )
        return row

    def _no_signal_rows_from_diagnostics(
        self,
        diagnostics: pd.DataFrame,
        signal_windows: set[tuple[str, str, str, str, int]],
    ) -> list[dict[str, Any]]:
        """Return one optional no-signal comparison row per unsignaled window."""
        if diagnostics.empty:
            return []
        dataframe = diagnostics.copy()
        dataframe["orb_window_minutes"] = pd.to_numeric(
            dataframe["orb_window_minutes"],
            errors="coerce",
        )
        dataframe = dataframe.dropna(subset=["orb_window_minutes"])
        dataframe["orb_window_minutes"] = dataframe["orb_window_minutes"].astype(int)
        dataframe = dataframe.sort_values("diagnostic_time").drop_duplicates(
            subset=[
                "date",
                "symbol",
                "local_symbol",
                "contract_month",
                "orb_window_minutes",
            ],
            keep="last",
        )
        rows: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str, str, int]] = set()
        for _, diagnostic_row in dataframe.iterrows():
            diagnostic = diagnostic_row.to_dict()
            key = self._diagnostic_window_key(diagnostic)
            if key in signal_windows or key in seen:
                continue
            seen.add(key)
            row = self._blank_comparison_row()
            row.update(
                {
                    "date": diagnostic.get("date"),
                    "symbol": str(diagnostic.get("symbol", "")).strip().upper(),
                    "local_symbol": diagnostic.get("local_symbol"),
                    "contract_month": diagnostic.get("contract_month"),
                    "strategy_name": STRATEGY_NAME,
                    "orb_window_minutes": self._as_int(
                        diagnostic.get("orb_window_minutes")
                    ),
                    "direction": diagnostic.get("direction_checked"),
                    "signal_detected": False,
                    "signal_id": "",
                    "entry_time": diagnostic.get("candidate_breakout_time"),
                    "entry_price": self._as_float(
                        diagnostic.get("candidate_breakout_close")
                    ),
                    "opening_range_size": self._as_float(
                        diagnostic.get("opening_range_size")
                    ),
                    "risk_cap_dollars": float(
                        self.config.futures_orb_risk_dollars_per_trade
                    ),
                    "plain_english_result": "No signal for this ORB window.",
                    "notes": diagnostic.get("rejection_reason") or diagnostic.get("status"),
                }
            )
            rows.append(row)
        return rows

    def _build_daily_summary_dataframe(
        self,
        comparison_dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """Create a compact daily ORB review from the full comparison report."""
        summary_rows: list[dict[str, Any]] = []
        for _, row in comparison_dataframe.iterrows():
            record = row.to_dict()
            trade_allowed_values = [
                bool(record.get(f"trade_allowed_{model}_at_risk_cap"))
                for model, _label in STOP_MODELS
            ]
            summary_rows.append(
                {
                    "date": record.get("date"),
                    "symbol": record.get("symbol"),
                    "local_symbol": record.get("local_symbol"),
                    "orb_window_minutes": record.get("orb_window_minutes"),
                    "direction": record.get("direction"),
                    "signal_detected": bool(record.get("signal_detected")),
                    "entry_time": record.get("entry_time"),
                    "entry_price": record.get("entry_price"),
                    "best_trade_allowed_under_risk_cap": any(trade_allowed_values),
                    "best_stop_model_by_realized_pnl": record.get(
                        "best_stop_model_by_realized_pnl"
                    ),
                    "best_management_model_by_realized_pnl": record.get(
                        "best_management_model_by_realized_pnl"
                    ),
                    "best_realized_pnl": record.get("best_realized_pnl"),
                    "hit_1R_any_model": bool(record.get("hit_1R_any_model")),
                    "hit_1_5R_any_model": bool(record.get("hit_1_5R_any_model")),
                    "hit_2R_any_model": bool(record.get("hit_2R_any_model")),
                    "hit_measured_move": bool(record.get("hit_measured_move")),
                    "max_favorable_points": record.get("max_favorable_points"),
                    "max_adverse_points": record.get("max_adverse_points"),
                    "plain_english_result": record.get("plain_english_result"),
                }
            )
        return pd.DataFrame(summary_rows, columns=FUTURES_ORB_DAILY_SUMMARY_COLUMNS)

    @staticmethod
    def _blank_comparison_row() -> dict[str, Any]:
        """Return a row with every comparison column initialized."""
        row = {column: None for column in FUTURES_ORB_COMPARISON_REVIEW_COLUMNS}
        for column in FUTURES_ORB_COMPARISON_REVIEW_COLUMNS:
            if column.startswith("trade_allowed_") or column in {
                "signal_detected",
                "hit_1R_any_model",
                "hit_1_5R_any_model",
                "hit_2R_any_model",
                "hit_measured_move",
            }:
                row[column] = False
            elif column.startswith("contracts_"):
                row[column] = 0
            elif column.startswith("actual_risk_") or column.startswith("pnl_"):
                row[column] = 0.0
        return row

    def _contract_sizing(
        self,
        *,
        risk_points: float | None,
        point_value: float | None,
        risk_cap: float,
    ) -> dict[str, Any]:
        """Calculate contract count and actual risk under the configured cap."""
        if not self.config.futures_orb_include_sizing_columns:
            return {
                "risk_points": risk_points,
                "risk_dollars_per_contract": None,
                "contracts": 0,
                "actual_risk_dollars": 0.0,
                "trade_allowed": False,
            }
        if (
            risk_points is None
            or point_value is None
            or risk_points <= 0
            or point_value <= 0
            or risk_cap <= 0
        ):
            return {
                "risk_points": risk_points,
                "risk_dollars_per_contract": None,
                "contracts": 0,
                "actual_risk_dollars": 0.0,
                "trade_allowed": False,
            }
        risk_dollars = risk_points * point_value
        if risk_dollars <= 0:
            contracts = 0
        else:
            contracts = math.floor(risk_cap / risk_dollars)
        trade_allowed = contracts >= 1
        actual_risk = contracts * risk_dollars if trade_allowed else 0.0
        return {
            "risk_points": self._round_optional(risk_points),
            "risk_dollars_per_contract": self._round_optional(risk_dollars),
            "contracts": contracts,
            "actual_risk_dollars": self._round(actual_risk),
            "trade_allowed": trade_allowed,
        }

    def _point_value_for_signal(self, signal: dict[str, Any]) -> float | None:
        """Resolve the futures point value from config or existing signal risk."""
        symbol = str(signal.get("symbol", "")).strip().upper()
        configured_value = self._as_float(self.config.futures_point_values.get(symbol))
        if configured_value is not None and configured_value > 0:
            return configured_value
        for model, _label in STOP_MODELS:
            fields_for_model = STOP_MODEL_FIELDS[model]
            risk_points = self._as_float(signal.get(fields_for_model["risk_points"]))
            risk_dollars = self._as_float(signal.get(f"risk_{model}_dollars"))
            if risk_points is not None and risk_points > 0 and risk_dollars:
                return self._round(risk_dollars / risk_points)
        return None

    @staticmethod
    def _full_exit_pnl(
        *,
        trade_allowed: bool,
        actual_risk_dollars: float,
        first_outcome: str,
        target_status: str,
        stop_status: str,
        r_multiple: float,
    ) -> float | None:
        """Calculate realized P/L for a full-position target or stop exit."""
        if not trade_allowed:
            return 0.0
        if first_outcome == "AMBIGUOUS":
            return None
        if first_outcome == "STOP_HIT":
            return -actual_risk_dollars
        if target_status == "HIT":
            return actual_risk_dollars * r_multiple
        if stop_status == "HIT":
            return -actual_risk_dollars
        return None

    @staticmethod
    def _stop_hit_pnl(
        *,
        trade_allowed: bool,
        actual_risk_dollars: float,
        stop_status: str,
    ) -> float | None:
        """Return the stop-loss P/L only when the stop was actually touched."""
        if not trade_allowed:
            return 0.0
        if stop_status == "HIT":
            return -actual_risk_dollars
        return None

    @staticmethod
    def _breakeven_after_1r_pnl(
        *,
        trade_allowed: bool,
        actual_risk_dollars: float,
        first_outcome: str,
        one_r_status: str,
        stop_status: str,
        breakeven_result: str,
    ) -> float | None:
        """Calculate P/L for moving the stop to breakeven after +1R."""
        if not trade_allowed:
            return 0.0
        if first_outcome == "AMBIGUOUS":
            return None
        if first_outcome == "STOP_HIT" or breakeven_result == "STOP_BEFORE_1R":
            return -actual_risk_dollars
        if one_r_status != "HIT":
            return -actual_risk_dollars if stop_status == "HIT" else None
        if breakeven_result == "BREAKEVEN_HIT_AFTER_1R":
            return 0.0
        return None

    @staticmethod
    def _partial_runner_pnl(
        *,
        trade_allowed: bool,
        actual_risk_dollars: float,
        partial_percent: float,
        first_outcome: str,
        one_r_status: str,
        stop_status: str,
        runner_target_status: str,
        runner_r_multiple: float | None,
        breakeven_result: str,
    ) -> float | None:
        """Calculate 50%-style partial at 1R plus breakeven runner P/L."""
        if not trade_allowed:
            return 0.0
        if first_outcome == "AMBIGUOUS":
            return None
        if first_outcome == "STOP_HIT" or breakeven_result == "STOP_BEFORE_1R":
            return -actual_risk_dollars
        if one_r_status != "HIT":
            return -actual_risk_dollars if stop_status == "HIT" else None

        booked_profit = actual_risk_dollars * partial_percent
        runner_percent = 1.0 - partial_percent
        if runner_target_status == "HIT" and runner_r_multiple is not None:
            return booked_profit + (
                actual_risk_dollars * runner_percent * runner_r_multiple
            )
        if breakeven_result == "BREAKEVEN_HIT_AFTER_1R":
            return booked_profit
        return None

    def _measured_move_r(
        self,
        *,
        signal: dict[str, Any],
        risk_points: float | None,
        direction: str,
    ) -> float | None:
        """Convert the measured-move target distance into R for one stop."""
        entry = self._as_float(signal.get("entry_price"))
        target = self._as_float(signal.get("measured_move_target"))
        if entry is None or target is None or risk_points is None or risk_points <= 0:
            return None
        target_points = target - entry if direction == "LONG" else entry - target
        if target_points <= 0:
            return None
        return target_points / risk_points

    def _apply_best_worst_summary(
        self,
        row: dict[str, Any],
        realized_candidates: list[tuple[str, str, float]],
    ) -> None:
        """Populate best/worst realized P/L summary fields."""
        if not realized_candidates:
            allowed = any(
                bool(row.get(f"trade_allowed_{model}_at_risk_cap"))
                for model, _label in STOP_MODELS
            )
            row["best_stop_model_by_realized_pnl"] = (
                "UNRESOLVED" if allowed else "NONE_ALLOWED"
            )
            row["best_management_model_by_realized_pnl"] = (
                "UNRESOLVED" if allowed else "NONE_ALLOWED"
            )
            row["best_realized_pnl"] = None
            row["worst_realized_pnl"] = None
            return

        best = max(realized_candidates, key=lambda item: item[2])
        worst = min(realized_candidates, key=lambda item: item[2])
        row["best_stop_model_by_realized_pnl"] = best[0]
        row["best_management_model_by_realized_pnl"] = best[1]
        row["best_realized_pnl"] = self._round(best[2])
        row["worst_realized_pnl"] = self._round(worst[2])

    def _plain_english_result(self, row: dict[str, Any]) -> str:
        """Generate a short human-readable result for the ORB review CSV."""
        if not bool(row.get("signal_detected")):
            return "No signal for this ORB window."

        risk_cap = float(row.get("risk_cap_dollars") or 0.0)
        allowed_models = [
            model
            for model, _label in STOP_MODELS
            if bool(row.get(f"trade_allowed_{model}_at_risk_cap"))
        ]
        if not allowed_models:
            return (
                "Signal detected but skipped under "
                f"${risk_cap:.0f} risk cap because 1 contract risk exceeded cap."
            )

        window = row.get("orb_window_minutes")
        direction = row.get("direction")
        best_model = row.get("best_stop_model_by_realized_pnl")
        best_label = self._stop_label(str(best_model))
        if bool(row.get("hit_2R_any_model")):
            outcome_text = f"hit 2R on {best_label} stop"
        elif bool(row.get("hit_1_5R_any_model")):
            outcome_text = f"hit 1.5R on {best_label} stop"
        elif bool(row.get("hit_1R_any_model")):
            outcome_text = f"hit 1R on {best_label} stop"
        elif row.get("best_realized_pnl") is None:
            outcome_text = "remained unresolved"
        else:
            outcome_text = "hit stop before target"
        return (
            f"{window}-min {direction} ORB {outcome_text}; "
            f"trade allowed under ${risk_cap:.0f} risk cap."
        )

    @staticmethod
    def _stop_label(model: str) -> str:
        """Return a readable stop-model label."""
        for model_key, label in STOP_MODELS:
            if model_key == model:
                return label
        return str(model or "allowed")

    @staticmethod
    def _signal_window_key(signal: dict[str, Any]) -> tuple[str, str, str, str, int]:
        """Return the symbol/window key used to suppress contradictory no-signal rows."""
        return (
            str(signal.get("date", "")).strip(),
            str(signal.get("symbol", "")).strip().upper(),
            str(signal.get("local_symbol", "")).strip(),
            str(signal.get("contract_month", "")).strip(),
            int(signal.get("orb_window_minutes", 0)),
        )

    @staticmethod
    def _diagnostic_window_key(
        diagnostic: dict[str, Any],
    ) -> tuple[str, str, str, str, int]:
        """Return the symbol/window key for one diagnostic row."""
        return (
            str(diagnostic.get("date", "")).strip(),
            str(diagnostic.get("symbol", "")).strip().upper(),
            str(diagnostic.get("local_symbol", "")).strip(),
            str(diagnostic.get("contract_month", "")).strip(),
            int(diagnostic.get("orb_window_minutes", 0)),
        )

    @staticmethod
    def _any_outcome_hit(outcome: dict[str, Any], prefix: str) -> bool:
        """Return whether any outcome field with the prefix equals HIT."""
        return any(
            str(value).strip().upper() == "HIT"
            for key, value in outcome.items()
            if str(key).startswith(prefix)
        )

    @staticmethod
    def _points_to_dollars(
        points: float | None,
        point_value: float | None,
    ) -> float | None:
        """Convert point movement to dollars per futures contract."""
        if points is None or point_value is None:
            return None
        return round(float(points) * float(point_value), 6)

    @staticmethod
    def _as_float(value: object) -> float | None:
        """Convert CSV/config values to float while preserving blanks."""
        if value is None:
            return None
        numeric = pd.to_numeric(value, errors="coerce")
        if pd.isna(numeric):
            return None
        return float(numeric)

    @staticmethod
    def _as_int(value: object) -> int | None:
        """Convert CSV/config values to int while preserving blanks."""
        numeric = pd.to_numeric(value, errors="coerce")
        if pd.isna(numeric):
            return None
        return int(numeric)

    @staticmethod
    def _text(value: object, default: str = "") -> str:
        """Normalize CSV status cells such as HIT, NOT_HIT, and blanks."""
        if value is None or pd.isna(value):
            return default
        text = str(value).strip()
        return text.upper() if text else default

    @staticmethod
    def _timestamp_text(value: object) -> str | None:
        """Return a stable timestamp string or blank for missing values."""
        if value is None or pd.isna(value):
            return None
        text = str(value).strip()
        return text or None

    @staticmethod
    def _append_unique_rows(
        *,
        csv_path: Path,
        rows: list[dict],
        columns: list[str],
        id_column: str,
    ) -> tuple[int, int]:
        """Append rows once by stable ID."""
        existing = FuturesORBMonitor._read_csv(csv_path, columns)
        existing_ids = set(existing[id_column].dropna().astype(str))
        new_rows: list[dict] = []
        seen_ids = set(existing_ids)
        for row in rows:
            row_id = str(row.get(id_column, ""))
            if row_id in seen_ids:
                continue
            seen_ids.add(row_id)
            new_rows.append(row)
        combined = pd.concat(
            (existing, pd.DataFrame(new_rows, columns=columns)),
            ignore_index=True,
        ).reindex(columns=columns)
        if not combined.empty:
            combined = combined.drop_duplicates(subset=[id_column], keep="first")
        combined.to_csv(csv_path, index=False)
        return len(new_rows), len(rows) - len(new_rows)

    def _append_unique_signal_rows(
        self,
        *,
        csv_path: Path,
        rows: list[dict],
        columns: list[str],
        diagnostic_path: Path | None = None,
    ) -> tuple[int, int]:
        """Append only the first signal for each daily contract/ORB window."""
        existing = self._read_csv(csv_path, columns)
        existing_diagnostics = self._read_csv(
            diagnostic_path,
            FUTURES_ORB_DIAGNOSTIC_CSV_COLUMNS,
        ) if diagnostic_path is not None else pd.DataFrame()
        final_rejected_ids = {
            str(row.get("candidate_id", "")).strip()
            for row in existing_diagnostics.to_dict("records")
            if str(row.get("validation_status", "")).strip().upper()
            == "STRATEGY_REJECTED"
            and str(row.get("candidate_id", "")).strip()
        }
        existing_ids = set(existing["signal_id"].dropna().astype(str))
        seen_window_keys = {
            self._signal_window_key(row)
            for row in existing.to_dict("records")
        }
        new_rows: list[dict] = []
        seen_ids = set(existing_ids)
        for row in rows:
            row_id = str(row.get("signal_id", "")).strip()
            window_key = self._signal_window_key(row)
            if row_id in final_rejected_ids:
                self.logger.debug(
                    "CANDIDATE_ALREADY_FINAL: %s remains STRATEGY_REJECTED.",
                    row_id,
                )
                continue
            if row_id in seen_ids or window_key in seen_window_keys:
                self.logger.warning(
                    "DUPLICATE_SIGNAL_IGNORED: %s %s-minute ORB %s",
                    row.get("symbol", ""),
                    row.get("orb_window_minutes", ""),
                    window_key,
                )
                continue
            seen_ids.add(row_id)
            seen_window_keys.add(window_key)
            new_rows.append(row)

        combined = pd.concat(
            (existing, pd.DataFrame(new_rows, columns=columns)),
            ignore_index=True,
        ).reindex(columns=columns)
        if not combined.empty:
            combined["_window_key"] = combined.apply(
                lambda row: self._signal_window_key(row.to_dict()),
                axis=1,
            )
            combined = combined.drop_duplicates(subset=["signal_id"], keep="first")
            combined = combined.drop_duplicates(subset=["_window_key"], keep="first")
            combined = combined.drop(columns=["_window_key"])
        combined.to_csv(csv_path, index=False)
        return len(new_rows), len(rows) - len(new_rows)

    def _append_diagnostics(
        self,
        *,
        csv_path: Path,
        diagnostics: list[FuturesORBDiagnostic],
    ) -> tuple[int, int]:
        """Append ORB diagnostics while suppressing repeated daily rows."""
        columns = FUTURES_ORB_DIAGNOSTIC_CSV_COLUMNS
        existing = self._read_csv(csv_path, columns)
        rows = [diagnostic.as_dict() for diagnostic in diagnostics]
        final_by_candidate = {
            str(row.get("candidate_id", "")).strip(): str(
                row.get("validation_status", "")
            ).strip().upper()
            for row in existing.to_dict("records")
            if str(row.get("candidate_id", "")).strip()
            and str(row.get("validation_status", "")).strip().upper()
            in {"VALID", "STRATEGY_REJECTED"}
        }
        filtered_rows: list[dict[str, Any]] = []
        for row in rows:
            candidate_id = str(row.get("candidate_id", "")).strip()
            validation_status = str(row.get("validation_status", "")).strip().upper()
            if candidate_id and candidate_id in final_by_candidate:
                self.logger.debug(
                    "CANDIDATE_ALREADY_FINAL: %s remains %s.",
                    candidate_id,
                    final_by_candidate[candidate_id],
                )
                continue
            filtered_rows.append(row)
            if candidate_id and validation_status in {"VALID", "STRATEGY_REJECTED"}:
                final_by_candidate[candidate_id] = validation_status

        new_dataframe = pd.DataFrame(filtered_rows, columns=columns)
        combined = pd.concat((existing, new_dataframe), ignore_index=True).reindex(
            columns=columns
        )
        subset = [
            "date",
            "symbol",
            "local_symbol",
            "contract_month",
            "strategy_name",
            "orb_window_minutes",
            "direction_checked",
            "opening_range_start",
            "opening_range_end",
            "candidate_breakout_time",
            "status",
            "rejection_reason",
        ]
        before = len(combined)
        if not combined.empty:
            combined = combined.drop_duplicates(subset=subset, keep="first")
        combined.to_csv(csv_path, index=False)
        saved = max(0, len(combined) - len(existing))
        duplicates = max(0, len(rows) - saved)
        return saved, duplicates

    @staticmethod
    def _write_dataframe(
        *,
        csv_path: Path,
        dataframe: pd.DataFrame,
        columns: list[str],
    ) -> int:
        """Rewrite a report CSV from the current source-of-truth dataframe."""
        clean_dataframe = dataframe.reindex(columns=columns)
        clean_dataframe.to_csv(csv_path, index=False)
        return len(clean_dataframe)

    @staticmethod
    def _read_csv(csv_path: Path, columns: list[str]) -> pd.DataFrame:
        """Read a CSV with stable columns, even when it does not exist yet."""
        if not csv_path.exists():
            return pd.DataFrame(columns=columns)
        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=columns)
        return dataframe.reindex(columns=columns)

    @staticmethod
    def _touches_level(
        direction: str,
        bar: pd.Series,
        level: float,
        level_type: str,
    ) -> bool:
        """Return whether a bar touched a target or stop level."""
        if direction == "LONG":
            return float(bar["high"]) >= level if level_type == "TARGET" else float(bar["low"]) <= level
        return float(bar["low"]) <= level if level_type == "TARGET" else float(bar["high"]) >= level

    def _any_level_touch(
        self,
        direction: str,
        bars: pd.DataFrame,
        level: float,
        level_type: str,
    ) -> bool:
        """Return whether any bar touched a level."""
        return any(
            self._touches_level(direction, bar, level, level_type)
            for _, bar in bars.iterrows()
        )

    def _level_status(
        self,
        *,
        direction: str,
        bars: pd.DataFrame,
        level: float,
        level_type: str,
    ) -> str:
        """Return HIT/NOT_HIT for a level across future bars."""
        return "HIT" if self._any_level_touch(direction, bars, level, level_type) else "NOT_HIT"

    @staticmethod
    def _favorable_adverse_metrics(
        direction: str,
        entry_price: float,
        bars: pd.DataFrame,
    ) -> dict[str, float | None]:
        """Calculate max favorable and adverse point movement."""
        if bars.empty:
            return {"max_favorable_points": None, "max_adverse_points": None}
        if direction == "LONG":
            favorable = float(bars["high"].max()) - entry_price
            adverse = entry_price - float(bars["low"].min())
        else:
            favorable = entry_price - float(bars["low"].min())
            adverse = float(bars["high"].max()) - entry_price
        return {
            "max_favorable_points": max(0.0, favorable),
            "max_adverse_points": max(0.0, adverse),
        }

    @staticmethod
    def _r_metric(points: float | None, risk: float) -> float | None:
        """Convert points into R for one stop model."""
        if points is None or risk <= 0:
            return None
        return round(float(points) / float(risk), 6)

    @staticmethod
    def _best_model(values: dict[str, Any], *, reverse: bool) -> str:
        """Return the model name with the best or worst favorable R value."""
        numeric = {
            key: float(value)
            for key, value in values.items()
            if value is not None and not pd.isna(value)
        }
        if not numeric:
            return "UNAVAILABLE"
        return sorted(numeric.items(), key=lambda item: item[1], reverse=reverse)[0][0]

    def _log_bar_debug(
        self,
        *,
        symbol: str,
        total_2min_count: int,
        session_2min: pd.DataFrame,
        total_5min_count: int,
        session_5min: pd.DataFrame,
    ) -> None:
        """Print timestamp diagnostics for ORB data retrieval."""
        messages = (
            f"{symbol} ORB debug - total 2-min bars retrieved: {total_2min_count}",
            f"{symbol} ORB debug - completed 2-min session bars: {len(session_2min)}",
            f"{symbol} ORB debug - last 5 2-min timestamps: {self._last_timestamps(session_2min)}",
            f"{symbol} ORB debug - total 5-min bars retrieved: {total_5min_count}",
            f"{symbol} ORB debug - completed 5-min session bars: {len(session_5min)}",
            f"{symbol} ORB debug - last 5 5-min timestamps: {self._last_timestamps(session_5min)}",
        )
        for message in messages:
            self.logger.info(message)
            print(message)

    @staticmethod
    def _last_timestamps(bars: pd.DataFrame) -> str:
        """Format the last five timestamps in a bar dataframe."""
        if bars.empty:
            return "N/A"
        return ", ".join(
            pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S %Z")
            for value in bars["date"].tail(5)
        )

    def _configured_symbols(self) -> list[str]:
        """Return unique configured ORB futures symbols."""
        symbols = (
            self.config.futures_orb_research_symbols
            or self.config.futures_orb_symbols
            or self.config.futures_symbols
        )
        normalized = [str(symbol).strip().upper() for symbol in symbols if str(symbol).strip()]
        return list(dict.fromkeys(normalized))

    @staticmethod
    def _timeframe_minutes(value: str) -> int:
        """Parse strings such as ``2 mins`` into integer minutes."""
        return int(str(value).strip().split()[0])

    @staticmethod
    def _as_datetime(value: object) -> datetime:
        """Convert a pandas timestamp-like value into a Python datetime."""
        return pd.Timestamp(value).to_pydatetime()

    @staticmethod
    def _round(value: object) -> float:
        """Round numeric output for CSV readability."""
        return round(float(value), 6)

    @staticmethod
    def _round_optional(value: object) -> float | None:
        """Round optional numeric output while preserving blanks."""
        if value is None or pd.isna(value):
            return None
        return round(float(value), 6)

    @staticmethod
    def _print_summary(
        result: FuturesORBSaveResult,
        *,
        qualified_symbols: list[str],
        skipped_symbols: list[str],
    ) -> None:
        """Print ORB run counts."""
        print(
            "ORB contracts qualified: "
            f"{', '.join(qualified_symbols) if qualified_symbols else 'None'}"
        )
        print(
            "ORB symbols skipped: "
            f"{', '.join(skipped_symbols) if skipped_symbols else 'None'}"
        )
        print(f"ORB signals generated: {result.signals_generated}")
        print(f"ORB signals saved: {result.signals_saved}")
        print(f"ORB duplicate signals skipped: {result.signal_duplicates}")
        print(f"ORB diagnostics generated: {result.diagnostics_generated}")
        print(f"ORB diagnostics saved: {result.diagnostics_saved}")
        print(f"ORB duplicate diagnostics skipped: {result.diagnostic_duplicates}")
        print(f"ORB outcomes checked: {result.outcomes_checked}")
        print(f"ORB outcomes updated: {result.outcomes_updated}")
        print(f"Daily ORB outcomes: {result.outcomes_daily_count}")
        print(f"ORB comparison rows saved this run: {result.comparison_rows_saved}")
        print(f"ORB daily summary rows saved: {result.daily_summary_rows_saved}")
        print(f"ORB paper plan rows saved: {result.paper_plan_rows_saved}")
        print(f"ORB paper management rows saved: {result.paper_management_rows_saved}")
