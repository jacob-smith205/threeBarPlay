"""Signal-only Futures Opening Range Breakout detection.

This detector is isolated from the existing futures momentum and 3-Bar /
4-Bar Play modules. It evaluates MES, MNQ, M2K, and MYM opening ranges, uses
two-minute candles for breakout triggers, and returns CSV-ready records only.
It does not place orders and does not create paper trade plans.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from datetime import date, datetime, time, timedelta
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig
from futures_indicators import add_average_true_range
from futures_momentum import FuturesMomentumAnalyzer, FuturesMomentumResult
from futures_orb_research import FuturesORBResearchReporter, ORB_QUALITY_COLUMNS


STRATEGY_NAME = "FUTURES_ORB"


@dataclass(frozen=True, slots=True)
class FuturesORBSignal:
    """One detected futures ORB signal for the daily signal CSV."""

    date: str
    symbol: str
    local_symbol: str
    contract_month: str
    strategy_name: str
    orb_window_minutes: int
    direction: str
    opening_range_start: datetime
    opening_range_end: datetime
    opening_range_high: float
    opening_range_low: float
    opening_range_midpoint: float
    opening_range_size: float
    opening_range_size_atr_multiple: float
    breakout_candle_time: datetime
    breakout_candle_open: float
    breakout_candle_high: float
    breakout_candle_low: float
    breakout_candle_close: float
    breakout_candle_volume: float
    breakout_close_location_percent: float
    entry_price: float
    atr_value: float
    stop_midpoint: float
    stop_opposite_side: float
    stop_1_5_atr: float
    stop_2_0_atr: float
    risk_midpoint_points: float
    risk_opposite_points: float
    risk_1_5_atr_points: float
    risk_2_0_atr_points: float
    risk_midpoint_dollars: float
    risk_opposite_dollars: float
    risk_1_5_atr_dollars: float
    risk_2_0_atr_dollars: float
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
    futures_momentum_direction: str
    signal_confirmed_time: datetime
    momentum_direction_at_confirmation: str
    momentum_asof_timestamp: datetime
    momentum_source_last_completed_bar: datetime | None
    cross_market_state_at_confirmation: str
    validation_status: str
    validation_reason: str
    vwap_at_breakout: float
    ema_9_at_breakout: float
    ema_20_at_breakout: float
    signal_id: str
    notes: str
    contract_con_id: int | None = None

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for field_name in (
            "opening_range_start",
            "opening_range_end",
            "breakout_candle_time",
            "signal_confirmed_time",
            "momentum_asof_timestamp",
            "momentum_source_last_completed_bar",
        ):
            value = row[field_name]
            row[field_name] = value.isoformat() if value is not None else None
        return row


FUTURES_ORB_SIGNAL_CSV_COLUMNS = [
    field.name for field in fields(FuturesORBSignal)
] + ORB_QUALITY_COLUMNS


@dataclass(frozen=True, slots=True)
class FuturesORBDiagnostic:
    """One ORB detection or rejection diagnostic row."""

    date: str
    symbol: str
    local_symbol: str
    contract_month: str
    strategy_name: str
    orb_window_minutes: int
    diagnostic_time: datetime
    direction_checked: str
    opening_range_start: datetime | None
    opening_range_end: datetime | None
    opening_range_high: float | None
    opening_range_low: float | None
    opening_range_size: float | None
    candidate_breakout_time: datetime | None
    candidate_breakout_close: float | None
    status: str
    rejection_reason: str
    range_size_check: str
    close_outside_range_check: str
    momentum_alignment_check: str
    entry_extension_check: str
    candle_strength_check: str
    risk_reward_check: str
    duplicate_check: str
    notes: str
    candidate_id: str = ""
    signal_confirmed_time: datetime | None = None
    momentum_direction_at_confirmation: str = ""
    momentum_asof_timestamp: datetime | None = None
    momentum_source_last_completed_bar: datetime | None = None
    cross_market_state_at_confirmation: str = ""
    atr_at_confirmation: float | None = None
    quality_score_at_confirmation: float | None = None
    validation_status: str = "EVALUATION_DATA_INCOMPLETE"
    validation_reason: str = ""

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for field_name in (
            "diagnostic_time",
            "opening_range_start",
            "opening_range_end",
            "candidate_breakout_time",
            "signal_confirmed_time",
            "momentum_asof_timestamp",
            "momentum_source_last_completed_bar",
        ):
            value = row[field_name]
            row[field_name] = value.isoformat() if value is not None else None
        return row


FUTURES_ORB_DIAGNOSTIC_CSV_COLUMNS = [
    field.name for field in fields(FuturesORBDiagnostic)
]


@dataclass(frozen=True, slots=True)
class FuturesORBComparison:
    """One per-symbol/per-window ORB summary row for comparison review."""

    date: str
    symbol: str
    local_symbol: str
    contract_month: str
    orb_window_minutes: int
    direction: str
    signal_detected: bool
    entry_price: float | None
    opening_range_size: float | None
    opening_range_size_atr_multiple: float | None
    first_outcome_by_stop_model: str
    hit_1R_any_model: bool
    hit_1_5R_any_model: bool
    hit_2R_any_model: bool
    hit_measured_move: bool
    best_stop_model_by_R: str
    worst_stop_model_by_R: str
    max_favorable_points: float | None
    max_adverse_points: float | None
    notes: str

    def as_dict(self) -> dict:
        """Return a stable CSV row."""
        return asdict(self)


FUTURES_ORB_COMPARISON_CSV_COLUMNS = [
    field.name for field in fields(FuturesORBComparison)
]


@dataclass(frozen=True, slots=True)
class FuturesORBDetectionResult:
    """Signals, diagnostics, and comparison rows for one futures contract."""

    signals: tuple[FuturesORBSignal, ...]
    diagnostics: tuple[FuturesORBDiagnostic, ...]
    comparisons: tuple[FuturesORBComparison, ...]
    two_minute_bar_count: int
    five_minute_bar_count: int


class FuturesORBDetector:
    """Detect futures Opening Range Breakout signals on two-minute triggers."""

    def __init__(
        self,
        scanner_config: ScannerConfig,
        logger: logging.Logger | None = None,
        momentum_analyzer: FuturesMomentumAnalyzer | None = None,
    ) -> None:
        """Store ORB thresholds and logger."""
        self.config = scanner_config
        self.logger = logger or logging.getLogger(__name__)
        self.momentum_analyzer = momentum_analyzer or FuturesMomentumAnalyzer(
            scanner_config
        )
        self.research_reporter = FuturesORBResearchReporter(
            scanner_config,
            self.logger,
        )

    def detect(
        self,
        *,
        symbol: str,
        local_symbol: str,
        contract_month: str,
        bars_2min: pd.DataFrame,
        bars_5min: pd.DataFrame,
        futures_momentum_direction: str | None,
        detection_time: datetime,
        momentum_bars_by_symbol: Mapping[str, pd.DataFrame] | None = None,
    ) -> FuturesORBDetectionResult:
        """Evaluate each ORB window using state frozen at candidate confirmation.

        ``futures_momentum_direction`` remains in the API for compatibility with
        older callers, but historical candidates never use that current/latest
        value. Momentum is reconstructed from completed bars as of each
        candidate's own confirmation timestamp.
        """
        market_zone = ZoneInfo(self.config.market_timezone)
        timestamp = pd.Timestamp(detection_time)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(market_zone)
        else:
            timestamp = timestamp.tz_convert(market_zone)
        resolved_detection_time = timestamp.to_pydatetime()

        normalized_symbol = str(symbol).strip().upper()
        normalized_local_symbol = str(local_symbol or normalized_symbol).strip()
        normalized_contract_month = str(contract_month or "").strip()
        bars_2 = self._prepare_bars(
            bars_2min,
            timeframe_minutes=self._timeframe_minutes(
                self.config.futures_orb_entry_timeframe
            ),
        )
        bars_5 = self._prepare_bars(bars_5min, timeframe_minutes=5)
        momentum_sources = {
            str(source_symbol).strip().upper(): source_bars
            for source_symbol, source_bars in (momentum_bars_by_symbol or {}).items()
        }
        momentum_sources.setdefault(normalized_symbol, bars_5min)

        signals: list[FuturesORBSignal] = []
        diagnostics: list[FuturesORBDiagnostic] = []
        comparisons: list[FuturesORBComparison] = []

        for window_minutes in self.config.futures_orb_windows_minutes:
            signal, diagnostic, comparison = self._evaluate_window(
                symbol=normalized_symbol,
                local_symbol=normalized_local_symbol,
                contract_month=normalized_contract_month,
                window_minutes=int(window_minutes),
                bars_2min=bars_2,
                bars_5min=bars_5,
                momentum_bars_by_symbol=momentum_sources,
                detection_time=resolved_detection_time,
            )
            diagnostics.append(diagnostic)
            comparisons.append(comparison)
            if signal is not None:
                signals.append(signal)

        return FuturesORBDetectionResult(
            signals=tuple(signals),
            diagnostics=tuple(diagnostics),
            comparisons=tuple(comparisons),
            two_minute_bar_count=len(bars_2),
            five_minute_bar_count=len(bars_5),
        )

    def _evaluate_window(
        self,
        *,
        symbol: str,
        local_symbol: str,
        contract_month: str,
        window_minutes: int,
        bars_2min: pd.DataFrame,
        bars_5min: pd.DataFrame,
        momentum_bars_by_symbol: Mapping[str, pd.DataFrame],
        detection_time: datetime,
    ) -> tuple[FuturesORBSignal | None, FuturesORBDiagnostic, FuturesORBComparison]:
        """Evaluate one 15/20/25-minute opening range."""
        date_text = detection_time.date().isoformat()
        opening_start = self._session_start_datetime(detection_time.date())
        opening_end = opening_start + timedelta(minutes=window_minutes)

        if detection_time < opening_end:
            diagnostic = self._diagnostic(
                date_text=date_text,
                symbol=symbol,
                local_symbol=local_symbol,
                contract_month=contract_month,
                window_minutes=window_minutes,
                detection_time=detection_time,
                direction_checked="UNKNOWN",
                opening_start=opening_start,
                opening_end=opening_end,
                opening_high=None,
                opening_low=None,
                opening_size=None,
                breakout_time=None,
                breakout_close=None,
                status="NOT_ENOUGH_DATA",
                rejection_reason="opening range is not complete yet",
                range_size_check="NOT_CHECKED",
                close_outside_range_check="NOT_CHECKED",
                momentum_alignment_check="NOT_CHECKED",
                entry_extension_check="NOT_CHECKED",
                candle_strength_check="NOT_CHECKED",
                risk_reward_check="NOT_CHECKED",
                notes="Waiting for opening range end time.",
            )
            return None, diagnostic, self._comparison_from_diagnostic(diagnostic)

        opening_bars = bars_5min[
            (bars_5min["date"] >= pd.Timestamp(opening_start))
            & (bars_5min["date"] < pd.Timestamp(opening_end))
            & (bars_5min["bar_end"] <= pd.Timestamp(opening_end))
        ].copy()
        if opening_bars.empty:
            diagnostic = self._diagnostic(
                date_text=date_text,
                symbol=symbol,
                local_symbol=local_symbol,
                contract_month=contract_month,
                window_minutes=window_minutes,
                detection_time=detection_time,
                direction_checked="UNKNOWN",
                opening_start=opening_start,
                opening_end=opening_end,
                opening_high=None,
                opening_low=None,
                opening_size=None,
                breakout_time=None,
                breakout_close=None,
                status="NOT_ENOUGH_DATA",
                rejection_reason="not enough 5-minute bars for opening range",
                range_size_check="NOT_CHECKED",
                close_outside_range_check="NOT_CHECKED",
                momentum_alignment_check="NOT_CHECKED",
                entry_extension_check="NOT_CHECKED",
                candle_strength_check="NOT_CHECKED",
                risk_reward_check="NOT_CHECKED",
                notes="Opening range is calculated from completed 5-minute bars.",
            )
            return None, diagnostic, self._comparison_from_diagnostic(diagnostic)

        opening_high = float(opening_bars["high"].max())
        opening_low = float(opening_bars["low"].min())
        opening_midpoint = (opening_high + opening_low) / 2.0
        opening_size = opening_high - opening_low

        trigger_bars = bars_2min[
            (bars_2min["date"] >= pd.Timestamp(opening_end))
            & (bars_2min["bar_end"] <= pd.Timestamp(detection_time))
        ].copy()
        if trigger_bars.empty:
            diagnostic = self._diagnostic(
                date_text=date_text,
                symbol=symbol,
                local_symbol=local_symbol,
                contract_month=contract_month,
                window_minutes=window_minutes,
                detection_time=detection_time,
                direction_checked="UNKNOWN",
                opening_start=opening_start,
                opening_end=opening_end,
                opening_high=opening_high,
                opening_low=opening_low,
                opening_size=opening_size,
                breakout_time=None,
                breakout_close=None,
                status="NOT_ENOUGH_DATA",
                rejection_reason="no completed 2-minute trigger bars after range",
                range_size_check="NOT_CHECKED",
                close_outside_range_check="NOT_CHECKED",
                momentum_alignment_check="NOT_CHECKED",
                entry_extension_check="NOT_CHECKED",
                candle_strength_check="NOT_CHECKED",
                risk_reward_check="NOT_CHECKED",
                notes="Entry trigger requires completed 2-minute candles.",
            )
            return None, diagnostic, self._comparison_from_diagnostic(diagnostic)

        candidate = self._first_close_outside_range(
            trigger_bars,
            opening_high=opening_high,
            opening_low=opening_low,
        )
        if candidate is None:
            wick_candidate = self._first_wick_outside_range(
                trigger_bars,
                opening_high=opening_high,
                opening_low=opening_low,
            )
            rejection = (
                "wick outside range but close remained inside"
                if wick_candidate is not None
                else "no 2-minute close outside opening range"
            )
            diagnostic = self._diagnostic(
                date_text=date_text,
                symbol=symbol,
                local_symbol=local_symbol,
                contract_month=contract_month,
                window_minutes=window_minutes,
                detection_time=detection_time,
                direction_checked="UNKNOWN",
                opening_start=opening_start,
                opening_end=opening_end,
                opening_high=opening_high,
                opening_low=opening_low,
                opening_size=opening_size,
                breakout_time=(
                    self._as_datetime(wick_candidate["date"])
                    if wick_candidate is not None
                    else None
                ),
                breakout_close=(
                    float(wick_candidate["close"]) if wick_candidate is not None else None
                ),
                status="REJECTED",
                rejection_reason=rejection,
                range_size_check="NOT_CHECKED",
                close_outside_range_check="FAIL",
                momentum_alignment_check="NOT_CHECKED",
                entry_extension_check="NOT_CHECKED",
                candle_strength_check="NOT_CHECKED",
                risk_reward_check="NOT_CHECKED",
                notes="ORB trigger requires the candle body to close outside.",
            )
            return None, diagnostic, self._comparison_from_diagnostic(diagnostic)

        direction = (
            "LONG"
            if float(candidate["close"]) > opening_high
            else "SHORT"
        )
        breakout_time = self._as_datetime(candidate["date"])
        signal_confirmed_time = breakout_time + timedelta(
            minutes=self._timeframe_minutes(self.config.futures_orb_entry_timeframe)
        )
        candidate_id = self.build_signal_id(
            symbol=symbol,
            local_symbol=local_symbol,
            contract_month=contract_month,
            window_minutes=window_minutes,
            opening_start=opening_start,
            opening_end=opening_end,
            direction=direction,
            breakout_time=breakout_time,
        )
        momentum_by_symbol = self._momentum_states_as_of(
            target_symbol=symbol,
            target_local_symbol=local_symbol,
            target_contract_month=contract_month,
            signal_confirmed_time=signal_confirmed_time,
            momentum_bars_by_symbol=momentum_bars_by_symbol,
        )
        target_momentum = momentum_by_symbol[symbol]
        cross_market_state = json.dumps(
            {
                momentum_symbol: result.momentum_direction
                for momentum_symbol, result in sorted(momentum_by_symbol.items())
            },
            sort_keys=True,
        )
        if target_momentum.bars_used < 1:
            diagnostic = self._diagnostic(
                date_text=date_text,
                symbol=symbol,
                local_symbol=local_symbol,
                contract_month=contract_month,
                window_minutes=window_minutes,
                detection_time=detection_time,
                direction_checked=direction,
                opening_start=opening_start,
                opening_end=opening_end,
                opening_high=opening_high,
                opening_low=opening_low,
                opening_size=opening_size,
                breakout_time=breakout_time,
                breakout_close=float(candidate["close"]),
                status="EVALUATION_DATA_INCOMPLETE",
                rejection_reason="momentum history unavailable at signal confirmation",
                range_size_check="NOT_CHECKED",
                close_outside_range_check="PASS",
                momentum_alignment_check="NOT_CHECKED",
                entry_extension_check="NOT_CHECKED",
                candle_strength_check="NOT_CHECKED",
                risk_reward_check="NOT_CHECKED",
                notes="Candidate may be reevaluated only when same-time historical data arrives.",
                candidate_id=candidate_id,
                signal_confirmed_time=signal_confirmed_time,
                momentum_direction_at_confirmation="UNAVAILABLE",
                momentum_asof_timestamp=signal_confirmed_time,
                momentum_source_last_completed_bar=None,
                cross_market_state_at_confirmation=cross_market_state,
                validation_status="EVALUATION_DATA_INCOMPLETE",
                validation_reason="MOMENTUM_HISTORY_UNAVAILABLE_AT_CONFIRMATION",
            )
            return None, diagnostic, self._comparison_from_diagnostic(diagnostic)

        measurements = self._measure_candidate(
            symbol=symbol,
            local_symbol=local_symbol,
            contract_month=contract_month,
            window_minutes=window_minutes,
            direction=direction,
            opening_start=opening_start,
            opening_end=opening_end,
            opening_high=opening_high,
            opening_low=opening_low,
            opening_midpoint=opening_midpoint,
            opening_size=opening_size,
            breakout=candidate,
            momentum_result=target_momentum,
            signal_confirmed_time=signal_confirmed_time,
            cross_market_state_at_confirmation=cross_market_state,
        )
        rejection_reasons = self._rejection_reasons(measurements)
        status = "REJECTED" if rejection_reasons else "DETECTED"
        diagnostic = self._diagnostic(
            date_text=date_text,
            symbol=symbol,
            local_symbol=local_symbol,
            contract_month=contract_month,
            window_minutes=window_minutes,
            detection_time=detection_time,
            direction_checked=direction,
            opening_start=opening_start,
            opening_end=opening_end,
            opening_high=opening_high,
            opening_low=opening_low,
            opening_size=opening_size,
            breakout_time=breakout_time,
            breakout_close=float(candidate["close"]),
            status=status,
            rejection_reason="; ".join(rejection_reasons),
            range_size_check=measurements["range_size_check"],
            close_outside_range_check=measurements["close_outside_range_check"],
            momentum_alignment_check=measurements["momentum_alignment_check"],
            entry_extension_check=measurements["entry_extension_check"],
            candle_strength_check=measurements["candle_strength_check"],
            risk_reward_check=measurements["risk_reward_check"],
            notes=measurements["notes"],
            candidate_id=candidate_id,
            signal_confirmed_time=signal_confirmed_time,
            momentum_direction_at_confirmation=target_momentum.momentum_direction,
            momentum_asof_timestamp=target_momentum.timestamp,
            momentum_source_last_completed_bar=(
                target_momentum.source_last_completed_bar
            ),
            cross_market_state_at_confirmation=cross_market_state,
            atr_at_confirmation=measurements["atr_value"],
            quality_score_at_confirmation=measurements[
                "quality_score_at_confirmation"
            ],
            validation_status=(
                "STRATEGY_REJECTED" if rejection_reasons else "VALID"
            ),
            validation_reason="; ".join(rejection_reasons),
        )
        if rejection_reasons:
            return None, diagnostic, self._comparison_from_diagnostic(diagnostic)

        signal = self._build_signal(
            date_text=date_text,
            symbol=symbol,
            local_symbol=local_symbol,
            contract_month=contract_month,
            window_minutes=window_minutes,
            direction=direction,
            opening_start=opening_start,
            opening_end=opening_end,
            measurements=measurements,
        )
        return signal, diagnostic, self._comparison_from_signal(signal)

    def _measure_candidate(
        self,
        *,
        symbol: str,
        local_symbol: str,
        contract_month: str,
        window_minutes: int,
        direction: str,
        opening_start: datetime,
        opening_end: datetime,
        opening_high: float,
        opening_low: float,
        opening_midpoint: float,
        opening_size: float,
        breakout: pd.Series,
        momentum_result: FuturesMomentumResult,
        signal_confirmed_time: datetime,
        cross_market_state_at_confirmation: str,
    ) -> dict[str, Any]:
        """Calculate all ORB signal, risk, and filter values."""
        futures_momentum_direction = momentum_result.momentum_direction
        entry_price = float(breakout["close"])
        atr_value = float(breakout["atr"])
        atr_value = atr_value if atr_value > 0 else float(breakout["range"])
        point_value = float(self.config.futures_point_values.get(symbol, 0.0))
        breakout_range = float(breakout["high"] - breakout["low"])
        close_location = (
            (entry_price - float(breakout["low"])) / breakout_range
            if breakout_range > 0
            else 0.5
        )
        opening_range_size_atr_multiple = (
            opening_size / atr_value if atr_value > 0 else 0.0
        )

        if direction == "LONG":
            stop_midpoint = opening_midpoint
            stop_opposite = opening_low
            stop_1_5_atr = entry_price - 1.5 * atr_value
            stop_2_0_atr = entry_price - 2.0 * atr_value
            extension = entry_price - opening_high
            measured_move_target = entry_price + opening_size
            close_strength_ok = (
                close_location
                >= 1.0 - self.config.futures_orb_breakout_close_strength_percent
            )
            momentum_opposite = futures_momentum_direction == "SHORT"
            momentum_exact = futures_momentum_direction == "LONG"
        else:
            stop_midpoint = opening_midpoint
            stop_opposite = opening_high
            stop_1_5_atr = entry_price + 1.5 * atr_value
            stop_2_0_atr = entry_price + 2.0 * atr_value
            extension = opening_low - entry_price
            measured_move_target = entry_price - opening_size
            close_strength_ok = (
                close_location
                <= self.config.futures_orb_breakout_close_strength_percent
            )
            momentum_opposite = futures_momentum_direction == "LONG"
            momentum_exact = futures_momentum_direction == "SHORT"

        risks = {
            "midpoint": self._risk_points(direction, entry_price, stop_midpoint),
            "opposite": self._risk_points(direction, entry_price, stop_opposite),
            "1_5_atr": self._risk_points(direction, entry_price, stop_1_5_atr),
            "2_0_atr": self._risk_points(direction, entry_price, stop_2_0_atr),
        }
        targets = self._targets(
            direction=direction,
            entry_price=entry_price,
            risks=risks,
        )
        measured_move_r_midpoint = (
            opening_size / risks["midpoint"] if risks["midpoint"] > 0 else 0.0
        )
        range_too_narrow = (
            opening_range_size_atr_multiple
            < self.config.futures_orb_min_range_atr_multiple
        )
        range_too_wide = (
            opening_range_size_atr_multiple
            > self.config.futures_orb_max_range_atr_multiple
        )
        entry_extension_ok = (
            extension >= 0
            and extension <= atr_value * self.config.futures_orb_max_entry_extension_atr
        )
        if self.config.futures_orb_require_momentum_alignment:
            if momentum_opposite:
                momentum_ok = False
            elif futures_momentum_direction == "NEUTRAL":
                momentum_ok = self.config.futures_orb_allow_neutral_momentum
            else:
                momentum_ok = momentum_exact
        else:
            momentum_ok = True
        risks_valid = all(value > 0 for value in risks.values())
        measured_move_rr_ok = measured_move_r_midpoint >= 1.0

        measurements = {
            "symbol": symbol,
            "local_symbol": local_symbol,
            "contract_month": contract_month,
            "window_minutes": window_minutes,
            "direction": direction,
            "opening_start": opening_start,
            "opening_end": opening_end,
            "opening_high": opening_high,
            "opening_low": opening_low,
            "opening_midpoint": opening_midpoint,
            "opening_size": opening_size,
            "opening_range_size_atr_multiple": opening_range_size_atr_multiple,
            "breakout": breakout,
            "breakout_time": self._as_datetime(breakout["date"]),
            "breakout_close_location_percent": close_location * 100.0,
            "entry_price": entry_price,
            "atr_value": atr_value,
            "point_value": point_value,
            "stop_midpoint": stop_midpoint,
            "stop_opposite": stop_opposite,
            "stop_1_5_atr": stop_1_5_atr,
            "stop_2_0_atr": stop_2_0_atr,
            "risks": risks,
            "targets": targets,
            "measured_move_target": measured_move_target,
            "futures_momentum_direction": futures_momentum_direction,
            "signal_confirmed_time": signal_confirmed_time,
            "momentum_direction_at_confirmation": futures_momentum_direction,
            "momentum_asof_timestamp": momentum_result.timestamp,
            "momentum_source_last_completed_bar": (
                momentum_result.source_last_completed_bar
            ),
            "cross_market_state_at_confirmation": (
                cross_market_state_at_confirmation
            ),
            "vwap_at_breakout": float(breakout["vwap"]),
            "ema_9_at_breakout": float(breakout["ema_9"]),
            "ema_20_at_breakout": float(breakout["ema_20"]),
            "range_size_check": (
                "PASS" if not range_too_narrow and not range_too_wide else "FAIL"
            ),
            "close_outside_range_check": "PASS",
            "momentum_alignment_check": "PASS" if momentum_ok else "FAIL",
            "entry_extension_check": "PASS" if entry_extension_ok else "FAIL",
            "candle_strength_check": "PASS" if close_strength_ok else "FAIL",
            "risk_reward_check": (
                "PASS" if risks_valid and measured_move_rr_ok else "FAIL"
            ),
            "range_too_narrow": range_too_narrow,
            "range_too_wide": range_too_wide,
            "entry_extension_ok": entry_extension_ok,
            "close_strength_ok": close_strength_ok,
            "momentum_ok": momentum_ok,
            "risks_valid": risks_valid,
            "measured_move_rr_ok": measured_move_rr_ok,
            "notes": (
                "ATR value is calculated from two-minute true range; "
                "opening range is calculated from five-minute bars."
            ),
        }
        quality = self.research_reporter.quality_fields(
            {
                "symbol": symbol,
                "direction": direction,
                "orb_window_minutes": window_minutes,
                "breakout_candle_time": measurements["breakout_time"],
                "breakout_candle_close": entry_price,
                "breakout_close_location_percent": (
                    measurements["breakout_close_location_percent"]
                ),
                "opening_range_high": opening_high,
                "opening_range_low": opening_low,
                "opening_range_size_atr_multiple": (
                    opening_range_size_atr_multiple
                ),
                "atr_value": atr_value,
                "risk_1_5_atr_dollars": risks["1_5_atr"] * point_value,
                "risk_2_0_atr_dollars": risks["2_0_atr"] * point_value,
                "futures_momentum_direction": futures_momentum_direction,
                "cross_market_state_at_confirmation": (
                    cross_market_state_at_confirmation
                ),
            }
        )
        measurements["quality_score_at_confirmation"] = quality[
            "orb_quality_score"
        ]
        return measurements

    def _rejection_reasons(self, measurements: dict[str, Any]) -> list[str]:
        """Return ordered ORB rejection reasons for the candidate."""
        reasons: list[str] = []
        self._add_reason_if(
            reasons,
            measurements["range_too_narrow"],
            "opening range too narrow",
        )
        self._add_reason_if(
            reasons,
            measurements["range_too_wide"],
            "opening range too wide",
        )
        if self.config.futures_orb_require_momentum_alignment:
            self._add_reason_if(
                reasons,
                not measurements["momentum_ok"],
                "futures momentum opposite or not aligned",
            )
        self._add_reason_if(
            reasons,
            not measurements["entry_extension_ok"],
            "entry too extended beyond opening range",
        )
        self._add_reason_if(
            reasons,
            not measurements["close_strength_ok"],
            "breakout candle close not strong enough",
        )
        self._add_reason_if(
            reasons,
            not measurements["risks_valid"],
            "risk invalid for one or more stop models",
        )
        self._add_reason_if(
            reasons,
            not measurements["measured_move_rr_ok"],
            "risk/reward unacceptable",
        )
        return reasons

    def _build_signal(
        self,
        *,
        date_text: str,
        symbol: str,
        local_symbol: str,
        contract_month: str,
        window_minutes: int,
        direction: str,
        opening_start: datetime,
        opening_end: datetime,
        measurements: dict[str, Any],
    ) -> FuturesORBSignal:
        """Build a CSV-ready signal row from accepted ORB measurements."""
        breakout = measurements["breakout"]
        risks = measurements["risks"]
        targets = measurements["targets"]
        point_value = measurements["point_value"]
        signal_id = self.build_signal_id(
            symbol=symbol,
            local_symbol=local_symbol,
            contract_month=contract_month,
            window_minutes=window_minutes,
            opening_start=opening_start,
            opening_end=opening_end,
            direction=direction,
            breakout_time=measurements["breakout_time"],
        )
        return FuturesORBSignal(
            date=date_text,
            symbol=symbol,
            local_symbol=local_symbol,
            contract_month=contract_month,
            strategy_name=STRATEGY_NAME,
            orb_window_minutes=window_minutes,
            direction=direction,
            opening_range_start=opening_start,
            opening_range_end=opening_end,
            opening_range_high=self._round(measurements["opening_high"]),
            opening_range_low=self._round(measurements["opening_low"]),
            opening_range_midpoint=self._round(measurements["opening_midpoint"]),
            opening_range_size=self._round(measurements["opening_size"]),
            opening_range_size_atr_multiple=self._round(
                measurements["opening_range_size_atr_multiple"]
            ),
            breakout_candle_time=measurements["breakout_time"],
            breakout_candle_open=self._round(breakout["open"]),
            breakout_candle_high=self._round(breakout["high"]),
            breakout_candle_low=self._round(breakout["low"]),
            breakout_candle_close=self._round(breakout["close"]),
            breakout_candle_volume=self._round(breakout["volume"]),
            breakout_close_location_percent=self._round(
                measurements["breakout_close_location_percent"]
            ),
            entry_price=self._round(measurements["entry_price"]),
            atr_value=self._round(measurements["atr_value"]),
            stop_midpoint=self._round(measurements["stop_midpoint"]),
            stop_opposite_side=self._round(measurements["stop_opposite"]),
            stop_1_5_atr=self._round(measurements["stop_1_5_atr"]),
            stop_2_0_atr=self._round(measurements["stop_2_0_atr"]),
            risk_midpoint_points=self._round(risks["midpoint"]),
            risk_opposite_points=self._round(risks["opposite"]),
            risk_1_5_atr_points=self._round(risks["1_5_atr"]),
            risk_2_0_atr_points=self._round(risks["2_0_atr"]),
            risk_midpoint_dollars=self._round(risks["midpoint"] * point_value),
            risk_opposite_dollars=self._round(risks["opposite"] * point_value),
            risk_1_5_atr_dollars=self._round(risks["1_5_atr"] * point_value),
            risk_2_0_atr_dollars=self._round(risks["2_0_atr"] * point_value),
            target_1R_midpoint=self._round(targets["midpoint"][1.0]),
            target_1_5R_midpoint=self._round(targets["midpoint"][1.5]),
            target_2R_midpoint=self._round(targets["midpoint"][2.0]),
            target_1R_opposite=self._round(targets["opposite"][1.0]),
            target_1_5R_opposite=self._round(targets["opposite"][1.5]),
            target_2R_opposite=self._round(targets["opposite"][2.0]),
            target_1R_1_5_atr=self._round(targets["1_5_atr"][1.0]),
            target_1_5R_1_5_atr=self._round(targets["1_5_atr"][1.5]),
            target_2R_1_5_atr=self._round(targets["1_5_atr"][2.0]),
            target_1R_2_0_atr=self._round(targets["2_0_atr"][1.0]),
            target_1_5R_2_0_atr=self._round(targets["2_0_atr"][1.5]),
            target_2R_2_0_atr=self._round(targets["2_0_atr"][2.0]),
            measured_move_target=self._round(measurements["measured_move_target"]),
            futures_momentum_direction=measurements["futures_momentum_direction"],
            signal_confirmed_time=measurements["signal_confirmed_time"],
            momentum_direction_at_confirmation=measurements[
                "momentum_direction_at_confirmation"
            ],
            momentum_asof_timestamp=measurements["momentum_asof_timestamp"],
            momentum_source_last_completed_bar=measurements[
                "momentum_source_last_completed_bar"
            ],
            cross_market_state_at_confirmation=measurements[
                "cross_market_state_at_confirmation"
            ],
            validation_status="VALID",
            validation_reason="",
            vwap_at_breakout=self._round(measurements["vwap_at_breakout"]),
            ema_9_at_breakout=self._round(measurements["ema_9_at_breakout"]),
            ema_20_at_breakout=self._round(measurements["ema_20_at_breakout"]),
            signal_id=signal_id,
            notes=measurements["notes"],
        )

    def _diagnostic(
        self,
        *,
        date_text: str,
        symbol: str,
        local_symbol: str,
        contract_month: str,
        window_minutes: int,
        detection_time: datetime,
        direction_checked: str,
        opening_start: datetime | None,
        opening_end: datetime | None,
        opening_high: float | None,
        opening_low: float | None,
        opening_size: float | None,
        breakout_time: datetime | None,
        breakout_close: float | None,
        status: str,
        rejection_reason: str,
        range_size_check: str,
        close_outside_range_check: str,
        momentum_alignment_check: str,
        entry_extension_check: str,
        candle_strength_check: str,
        risk_reward_check: str,
        notes: str,
        candidate_id: str = "",
        signal_confirmed_time: datetime | None = None,
        momentum_direction_at_confirmation: str = "",
        momentum_asof_timestamp: datetime | None = None,
        momentum_source_last_completed_bar: datetime | None = None,
        cross_market_state_at_confirmation: str = "",
        atr_at_confirmation: float | None = None,
        quality_score_at_confirmation: float | None = None,
        validation_status: str = "EVALUATION_DATA_INCOMPLETE",
        validation_reason: str = "",
    ) -> FuturesORBDiagnostic:
        """Build one diagnostic row."""
        return FuturesORBDiagnostic(
            date=date_text,
            symbol=symbol,
            local_symbol=local_symbol,
            contract_month=contract_month,
            strategy_name=STRATEGY_NAME,
            orb_window_minutes=window_minutes,
            diagnostic_time=detection_time,
            direction_checked=direction_checked,
            opening_range_start=opening_start,
            opening_range_end=opening_end,
            opening_range_high=self._round_optional(opening_high),
            opening_range_low=self._round_optional(opening_low),
            opening_range_size=self._round_optional(opening_size),
            candidate_breakout_time=breakout_time,
            candidate_breakout_close=self._round_optional(breakout_close),
            status=status,
            rejection_reason=rejection_reason,
            range_size_check=range_size_check,
            close_outside_range_check=close_outside_range_check,
            momentum_alignment_check=momentum_alignment_check,
            entry_extension_check=entry_extension_check,
            candle_strength_check=candle_strength_check,
            risk_reward_check=risk_reward_check,
            duplicate_check="NOT_CHECKED",
            notes=notes,
            candidate_id=candidate_id,
            signal_confirmed_time=signal_confirmed_time,
            momentum_direction_at_confirmation=momentum_direction_at_confirmation,
            momentum_asof_timestamp=momentum_asof_timestamp,
            momentum_source_last_completed_bar=momentum_source_last_completed_bar,
            cross_market_state_at_confirmation=cross_market_state_at_confirmation,
            atr_at_confirmation=self._round_optional(atr_at_confirmation),
            quality_score_at_confirmation=self._round_optional(
                quality_score_at_confirmation
            ),
            validation_status=validation_status,
            validation_reason=validation_reason,
        )

    def _comparison_from_signal(self, signal: FuturesORBSignal) -> FuturesORBComparison:
        """Create the initial comparison row for a detected signal."""
        return FuturesORBComparison(
            date=signal.date,
            symbol=signal.symbol,
            local_symbol=signal.local_symbol,
            contract_month=signal.contract_month,
            orb_window_minutes=signal.orb_window_minutes,
            direction=signal.direction,
            signal_detected=True,
            entry_price=signal.entry_price,
            opening_range_size=signal.opening_range_size,
            opening_range_size_atr_multiple=signal.opening_range_size_atr_multiple,
            first_outcome_by_stop_model="PENDING",
            hit_1R_any_model=False,
            hit_1_5R_any_model=False,
            hit_2R_any_model=False,
            hit_measured_move=False,
            best_stop_model_by_R="PENDING",
            worst_stop_model_by_R="PENDING",
            max_favorable_points=None,
            max_adverse_points=None,
            notes=f"Signal pending outcome tracking: {signal.signal_id}",
        )

    def _comparison_from_diagnostic(
        self,
        diagnostic: FuturesORBDiagnostic,
    ) -> FuturesORBComparison:
        """Create a comparison row when no ORB signal was accepted."""
        return FuturesORBComparison(
            date=diagnostic.date,
            symbol=diagnostic.symbol,
            local_symbol=diagnostic.local_symbol,
            contract_month=diagnostic.contract_month,
            orb_window_minutes=diagnostic.orb_window_minutes,
            direction=diagnostic.direction_checked,
            signal_detected=False,
            entry_price=diagnostic.candidate_breakout_close,
            opening_range_size=diagnostic.opening_range_size,
            opening_range_size_atr_multiple=None,
            first_outcome_by_stop_model="NO_SIGNAL",
            hit_1R_any_model=False,
            hit_1_5R_any_model=False,
            hit_2R_any_model=False,
            hit_measured_move=False,
            best_stop_model_by_R="NO_SIGNAL",
            worst_stop_model_by_R="NO_SIGNAL",
            max_favorable_points=None,
            max_adverse_points=None,
            notes=diagnostic.rejection_reason or diagnostic.status,
        )

    def _momentum_states_as_of(
        self,
        *,
        target_symbol: str,
        target_local_symbol: str,
        target_contract_month: str,
        signal_confirmed_time: datetime,
        momentum_bars_by_symbol: Mapping[str, pd.DataFrame],
    ) -> dict[str, FuturesMomentumResult]:
        """Return causal momentum snapshots for the target and peer markets."""
        normalized_target = str(target_symbol).strip().upper()
        symbols = {
            str(symbol).strip().upper()
            for symbol in self.config.futures_orb_research_symbols
            if str(symbol).strip()
        }
        symbols.add(normalized_target)
        snapshots: dict[str, FuturesMomentumResult] = {}
        for symbol in sorted(symbols):
            snapshots[symbol] = self.momentum_analyzer.analyze_as_of(
                momentum_bars_by_symbol.get(symbol, pd.DataFrame()),
                symbol=symbol,
                contract_local_symbol=(
                    target_local_symbol if symbol == normalized_target else symbol
                ),
                contract_month=(
                    target_contract_month if symbol == normalized_target else ""
                ),
                as_of=signal_confirmed_time,
                timeframe_minutes=5,
            )
        return snapshots

    def _prepare_bars(
        self,
        bars: pd.DataFrame,
        *,
        timeframe_minutes: int,
    ) -> pd.DataFrame:
        """Normalize OHLCV bars and add VWAP, EMA, ATR, and range columns."""
        required = ["date", "open", "high", "low", "close", "volume"]
        if bars is None or bars.empty or not set(required).issubset(bars.columns):
            return pd.DataFrame(columns=required)

        normalized = bars.copy()
        normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")
        market_zone = ZoneInfo(self.config.market_timezone)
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
        normalized = normalized.dropna(subset=required)
        normalized = normalized.sort_values("date").reset_index(drop=True)
        if normalized.empty:
            return normalized

        normalized["range"] = normalized["high"] - normalized["low"]
        typical_price = (
            normalized["high"] + normalized["low"] + normalized["close"]
        ) / 3.0
        volume = normalized["volume"].clip(lower=0)
        cumulative_volume = volume.cumsum()
        normalized["vwap"] = (
            (typical_price * volume).cumsum() / cumulative_volume.replace(0, pd.NA)
        ).ffill()
        normalized["ema_9"] = normalized["close"].ewm(span=9, adjust=False).mean()
        normalized["ema_20"] = normalized["close"].ewm(span=20, adjust=False).mean()
        period = max(2, int(self.config.futures_orb_atr_period))
        normalized = add_average_true_range(normalized, period)
        normalized["bar_end"] = normalized["date"] + pd.Timedelta(
            minutes=timeframe_minutes
        )
        return normalized.dropna(
            subset=["vwap", "ema_9", "ema_20", "atr"]
        ).reset_index(drop=True)

    @staticmethod
    def _first_close_outside_range(
        bars: pd.DataFrame,
        *,
        opening_high: float,
        opening_low: float,
    ) -> pd.Series | None:
        """Return the first two-minute candle that closes outside the range."""
        for _, bar in bars.iterrows():
            close = float(bar["close"])
            if close > opening_high or close < opening_low:
                return bar
        return None

    @staticmethod
    def _first_wick_outside_range(
        bars: pd.DataFrame,
        *,
        opening_high: float,
        opening_low: float,
    ) -> pd.Series | None:
        """Return the first wick-only break when no close outside exists."""
        for _, bar in bars.iterrows():
            close = float(bar["close"])
            wick_broke = float(bar["high"]) > opening_high or float(bar["low"]) < opening_low
            close_inside = opening_low <= close <= opening_high
            if wick_broke and close_inside:
                return bar
        return None

    def _session_start_datetime(self, session_date: date) -> datetime:
        """Return the configured ORB session start as an Eastern timestamp."""
        market_zone = ZoneInfo(self.config.market_timezone)
        start_time = time.fromisoformat(self.config.futures_orb_session_start)
        return datetime.combine(session_date, start_time, tzinfo=market_zone)

    @staticmethod
    def _risk_points(direction: str, entry_price: float, stop_price: float) -> float:
        """Return positive point risk for a LONG or SHORT stop model."""
        if direction == "LONG":
            return entry_price - stop_price
        return stop_price - entry_price

    @staticmethod
    def _targets(
        *,
        direction: str,
        entry_price: float,
        risks: dict[str, float],
    ) -> dict[str, dict[float, float]]:
        """Calculate 1R, 1.5R, and 2R targets for every stop model."""
        targets: dict[str, dict[float, float]] = {}
        for model, risk in risks.items():
            model_targets: dict[float, float] = {}
            for r_multiple in (1.0, 1.5, 2.0):
                if direction == "LONG":
                    model_targets[r_multiple] = entry_price + risk * r_multiple
                else:
                    model_targets[r_multiple] = entry_price - risk * r_multiple
            targets[model] = model_targets
        return targets

    @staticmethod
    def build_signal_id(
        *,
        symbol: str,
        local_symbol: str,
        contract_month: str,
        window_minutes: int,
        opening_start: datetime,
        opening_end: datetime,
        direction: str,
        breakout_time: datetime,
    ) -> str:
        """Build the stable daily signal ID used for deduplication."""
        return "|".join(
            (
                str(symbol).strip().upper(),
                str(local_symbol).strip(),
                str(contract_month).strip(),
                str(window_minutes),
                pd.Timestamp(opening_start).isoformat(),
                pd.Timestamp(opening_end).isoformat(),
                str(direction).strip().upper(),
                pd.Timestamp(breakout_time).isoformat(),
            )
        )

    @staticmethod
    def _timeframe_minutes(value: str) -> int:
        """Parse strings such as ``2 mins`` or ``5 mins`` into minutes."""
        text = str(value).strip().lower()
        first_token = text.split()[0]
        return int(first_token)

    @staticmethod
    def _as_datetime(value: object) -> datetime:
        """Convert a pandas timestamp-like value into a Python datetime."""
        return pd.Timestamp(value).to_pydatetime()

    @staticmethod
    def _add_reason_if(reasons: list[str], condition: bool, reason: str) -> None:
        """Append one rejection reason once when a filter fails."""
        if condition and reason not in reasons:
            reasons.append(reason)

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
