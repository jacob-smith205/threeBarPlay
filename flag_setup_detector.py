"""Bull Flag / Bear Flag setup detection for finalized stock watchlists.

This detector is separate from the existing 3-Bar / 4-Bar Play detector. It
evaluates slower continuation flags on completed five-minute stock bars and
returns signal/diagnostic records only. It does not create trade plans and does
not place orders.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from typing import Any

import pandas as pd

from config import ScannerConfig


STRATEGY_NAME = "BULL_BEAR_FLAG"


@dataclass(frozen=True, slots=True)
class FlagSetupSignal:
    """One detected Bull Flag or Bear Flag setup."""

    flag_setup_id: str
    date: str
    symbol: str
    direction: str
    strategy_name: str
    setup_type: str
    bias_direction: str
    detection_time: datetime
    pole_start_time: datetime
    pole_end_time: datetime
    flag_start_time: datetime
    flag_end_time: datetime
    breakout_time: datetime
    pole_start_price: float
    pole_end_price: float
    pole_height: float
    pole_height_atr_multiple: float
    flag_high: float
    flag_low: float
    flag_length_bars: int
    flag_retracement_percent: float
    flag_volume_avg: float
    pole_volume_avg: float
    breakout_volume: float
    breakout_volume_vs_flag_avg: float
    entry_price: float
    stop_a: float
    stop_b: float
    risk_a: float
    risk_b: float
    target_1_5R_stop_a: float
    target_2R_stop_a: float
    target_1_5R_stop_b: float
    target_2R_stop_b: float
    measured_move_target: float
    vwap_at_breakout: float
    ema_9_at_breakout: float
    ema_20_at_breakout: float
    close_at_breakout: float
    notes: str

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for timestamp_field in (
            "detection_time",
            "pole_start_time",
            "pole_end_time",
            "flag_start_time",
            "flag_end_time",
            "breakout_time",
        ):
            row[timestamp_field] = row[timestamp_field].isoformat()
        return row


FLAG_SETUP_SIGNAL_CSV_COLUMNS = [
    field.name for field in fields(FlagSetupSignal)
]


@dataclass(frozen=True, slots=True)
class FlagSetupDiagnostic:
    """One evaluated Bull/Bear Flag candidate window."""

    flag_diagnostic_id: str
    date: str
    symbol: str
    direction_checked: str
    strategy_name: str
    diagnostic_time: datetime
    candidate_pole_start_time: datetime | None
    candidate_pole_end_time: datetime | None
    candidate_flag_start_time: datetime | None
    candidate_flag_end_time: datetime | None
    candidate_breakout_time: datetime | None
    status: str
    rejection_reason: str
    pole_height: float | None
    pole_height_atr_multiple: float | None
    flag_length_bars: int | None
    flag_retracement_percent: float | None
    price_vs_vwap: float | None
    ema_alignment: str
    pole_volume_check: str
    flag_volume_check: str
    breakout_volume_check: str
    breakout_close_check: str
    risk_reward_check: str
    notes: str

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for timestamp_field in (
            "diagnostic_time",
            "candidate_pole_start_time",
            "candidate_pole_end_time",
            "candidate_flag_start_time",
            "candidate_flag_end_time",
            "candidate_breakout_time",
        ):
            value = row[timestamp_field]
            row[timestamp_field] = value.isoformat() if value is not None else None
        return row


FLAG_SETUP_DIAGNOSTIC_CSV_COLUMNS = [
    field.name for field in fields(FlagSetupDiagnostic)
]


@dataclass(frozen=True, slots=True)
class FlagDetectionResult:
    """Signals, diagnostics, and bar metadata for one stock symbol."""

    session_bar_count: int
    signals: tuple[FlagSetupSignal, ...] = ()
    diagnostics: tuple[FlagSetupDiagnostic, ...] = ()


class FlagSetupDetector:
    """Detect strict Bull Flag / Bear Flag continuation setups."""

    def __init__(
        self,
        scanner_config: ScannerConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        """Store flag-specific thresholds from the shared configuration."""
        self.config = scanner_config
        self.logger = logger or logging.getLogger(__name__)

    def detect(
        self,
        symbol: str,
        bars: pd.DataFrame,
        *,
        bias_direction: str,
        detection_time: datetime,
    ) -> FlagDetectionResult:
        """Evaluate recent flag windows in the scanner-provided bias direction."""
        normalized_symbol = str(symbol).strip().upper()
        normalized_bias = self._normalize_direction(bias_direction)
        prepared_bars = self._prepare_bars(bars)
        session_bar_count = len(prepared_bars)
        diagnostics: list[FlagSetupDiagnostic] = []
        signals: list[FlagSetupSignal] = []

        minimum_bars = (
            self.config.flag_min_pole_bars
            + self.config.flag_min_flag_bars
            + 1
        )
        if session_bar_count < minimum_bars:
            diagnostics.append(
                self._not_enough_data_diagnostic(
                    symbol=normalized_symbol,
                    direction_checked=normalized_bias,
                    detection_time=detection_time,
                    session_bar_count=session_bar_count,
                )
            )
            return FlagDetectionResult(
                session_bar_count=session_bar_count,
                diagnostics=tuple(diagnostics),
            )

        if normalized_bias not in {"LONG", "SHORT"}:
            diagnostics.append(
                self._rejected_bias_diagnostic(
                    symbol=normalized_symbol,
                    direction_checked=normalized_bias,
                    detection_time=detection_time,
                )
            )
            return FlagDetectionResult(
                session_bar_count=session_bar_count,
                diagnostics=tuple(diagnostics),
            )

        # Review the most recent portion of the morning session. Older windows
        # are still deduped in CSV, but limiting the scan keeps diagnostics useful.
        max_window = (
            self.config.flag_max_pole_bars
            + self.config.flag_max_flag_bars
            + 1
        )
        search_start = max(0, session_bar_count - max(24, max_window + 8))
        for pole_start_index in range(search_start, session_bar_count):
            for pole_length in range(
                self.config.flag_min_pole_bars,
                self.config.flag_max_pole_bars + 1,
            ):
                flag_start_index = pole_start_index + pole_length
                if flag_start_index >= session_bar_count:
                    continue

                for flag_length in range(
                    self.config.flag_min_flag_bars,
                    self.config.flag_max_flag_bars + 1,
                ):
                    breakout_index = flag_start_index + flag_length
                    if breakout_index >= session_bar_count:
                        continue

                    signal, diagnostic = self._evaluate_window(
                        symbol=normalized_symbol,
                        direction=normalized_bias,
                        bars=prepared_bars,
                        pole_start_index=pole_start_index,
                        pole_length=pole_length,
                        flag_length=flag_length,
                        detection_time=detection_time,
                    )
                    diagnostics.append(diagnostic)
                    if signal is not None:
                        signals.append(signal)

        selected_signals = self._select_best_signals_by_breakout(signals)
        return FlagDetectionResult(
            session_bar_count=session_bar_count,
            signals=tuple(selected_signals),
            diagnostics=tuple(diagnostics),
        )

    def _select_best_signals_by_breakout(
        self,
        signals: list[FlagSetupSignal],
    ) -> list[FlagSetupSignal]:
        """Keep one best-quality signal per breakout candle.

        The detector evaluates many overlapping pole/flag windows. This
        prevents one clean flag from being logged several times in the same run
        simply because nearby pole lengths also satisfy the rules.
        """
        best_by_key: dict[tuple[str, str, datetime], FlagSetupSignal] = {}
        for signal in signals:
            key = (signal.symbol, signal.direction, signal.breakout_time)
            current_best = best_by_key.get(key)
            if current_best is None or self._signal_quality_score(
                signal
            ) > self._signal_quality_score(current_best):
                best_by_key[key] = signal
        return sorted(best_by_key.values(), key=lambda item: item.breakout_time)

    def _signal_quality_score(self, signal: FlagSetupSignal) -> tuple[float, ...]:
        """Rank overlapping valid flags without changing the detection rules."""
        ideal_midpoint = (
            self.config.flag_ideal_min_retracement
            + self.config.flag_ideal_max_retracement
        ) * 50.0
        retracement_distance = abs(signal.flag_retracement_percent - ideal_midpoint)
        return (
            -retracement_distance,
            signal.pole_height_atr_multiple,
            signal.breakout_volume_vs_flag_avg,
            -max(signal.risk_a, signal.risk_b),
            -float(signal.flag_length_bars),
        )

    def _evaluate_window(
        self,
        *,
        symbol: str,
        direction: str,
        bars: pd.DataFrame,
        pole_start_index: int,
        pole_length: int,
        flag_length: int,
        detection_time: datetime,
    ) -> tuple[FlagSetupSignal | None, FlagSetupDiagnostic]:
        """Evaluate one pole/flag/breakout candidate."""
        pole_end_index = pole_start_index + pole_length - 1
        flag_start_index = pole_end_index + 1
        flag_end_index = flag_start_index + flag_length - 1
        breakout_index = flag_end_index + 1

        pole = bars.iloc[pole_start_index : pole_end_index + 1]
        flag = bars.iloc[flag_start_index : flag_end_index + 1]
        breakout = bars.iloc[breakout_index]
        pole_start = pole.iloc[0]
        pole_end = pole.iloc[-1]
        date_text = pd.Timestamp(detection_time).date().isoformat()

        measurements = self._measure_window(
            direction=direction,
            bars=bars,
            pole=pole,
            flag=flag,
            breakout=breakout,
            pole_start_index=pole_start_index,
        )
        rejection_reasons = self._rejection_reasons(
            direction=direction,
            measurements=measurements,
        )

        status = "REJECTED" if rejection_reasons else "DETECTED"
        rejection_reason = "; ".join(rejection_reasons)
        flag_setup_id = self.build_flag_setup_id(
            symbol=symbol,
            direction=direction,
            pole_start_time=pole_start["date"],
            pole_end_time=pole_end["date"],
            flag_start_time=flag.iloc[0]["date"],
            flag_end_time=flag.iloc[-1]["date"],
            breakout_time=breakout["date"],
        )
        diagnostic_id = self.build_flag_diagnostic_id(
            flag_setup_id=flag_setup_id,
            rejection_reason=rejection_reason,
        )
        diagnostic = FlagSetupDiagnostic(
            flag_diagnostic_id=diagnostic_id,
            date=date_text,
            symbol=symbol,
            direction_checked=direction,
            strategy_name=STRATEGY_NAME,
            diagnostic_time=detection_time,
            candidate_pole_start_time=self._as_datetime(pole_start["date"]),
            candidate_pole_end_time=self._as_datetime(pole_end["date"]),
            candidate_flag_start_time=self._as_datetime(flag.iloc[0]["date"]),
            candidate_flag_end_time=self._as_datetime(flag.iloc[-1]["date"]),
            candidate_breakout_time=self._as_datetime(breakout["date"]),
            status=status,
            rejection_reason=rejection_reason,
            pole_height=self._round_optional(measurements["pole_height"]),
            pole_height_atr_multiple=self._round_optional(
                measurements["pole_height_atr_multiple"]
            ),
            flag_length_bars=flag_length,
            flag_retracement_percent=self._round_optional(
                measurements["flag_retracement_percent"]
            ),
            price_vs_vwap=self._round_optional(measurements["price_vs_vwap"]),
            ema_alignment=measurements["ema_alignment"],
            pole_volume_check=measurements["pole_volume_check"],
            flag_volume_check=measurements["flag_volume_check"],
            breakout_volume_check=measurements["breakout_volume_check"],
            breakout_close_check=measurements["breakout_close_check"],
            risk_reward_check=measurements["risk_reward_check"],
            notes=measurements["notes"],
        )

        if rejection_reasons:
            return None, diagnostic

        setup_type = "BULL_FLAG" if direction == "LONG" else "BEAR_FLAG"
        signal = FlagSetupSignal(
            flag_setup_id=flag_setup_id,
            date=date_text,
            symbol=symbol,
            direction=direction,
            strategy_name=STRATEGY_NAME,
            setup_type=setup_type,
            bias_direction=direction,
            detection_time=detection_time,
            pole_start_time=self._as_datetime(pole_start["date"]),
            pole_end_time=self._as_datetime(pole_end["date"]),
            flag_start_time=self._as_datetime(flag.iloc[0]["date"]),
            flag_end_time=self._as_datetime(flag.iloc[-1]["date"]),
            breakout_time=self._as_datetime(breakout["date"]),
            pole_start_price=self._round(measurements["pole_start_price"]),
            pole_end_price=self._round(measurements["pole_end_price"]),
            pole_height=self._round(measurements["pole_height"]),
            pole_height_atr_multiple=self._round(
                measurements["pole_height_atr_multiple"]
            ),
            flag_high=self._round(measurements["flag_high"]),
            flag_low=self._round(measurements["flag_low"]),
            flag_length_bars=flag_length,
            flag_retracement_percent=self._round(
                measurements["flag_retracement_percent"]
            ),
            flag_volume_avg=self._round(measurements["flag_volume_avg"]),
            pole_volume_avg=self._round(measurements["pole_volume_avg"]),
            breakout_volume=self._round(measurements["breakout_volume"]),
            breakout_volume_vs_flag_avg=self._round(
                measurements["breakout_volume_vs_flag_avg"]
            ),
            entry_price=self._round(measurements["entry_price"]),
            stop_a=self._round(measurements["stop_a"]),
            stop_b=self._round(measurements["stop_b"]),
            risk_a=self._round(measurements["risk_a"]),
            risk_b=self._round(measurements["risk_b"]),
            target_1_5R_stop_a=self._round(measurements["target_1_5R_stop_a"]),
            target_2R_stop_a=self._round(measurements["target_2R_stop_a"]),
            target_1_5R_stop_b=self._round(measurements["target_1_5R_stop_b"]),
            target_2R_stop_b=self._round(measurements["target_2R_stop_b"]),
            measured_move_target=self._round(measurements["measured_move_target"]),
            vwap_at_breakout=self._round(measurements["vwap_at_breakout"]),
            ema_9_at_breakout=self._round(measurements["ema_9_at_breakout"]),
            ema_20_at_breakout=self._round(measurements["ema_20_at_breakout"]),
            close_at_breakout=self._round(measurements["close_at_breakout"]),
            notes=measurements["notes"],
        )
        return signal, diagnostic

    def _measure_window(
        self,
        *,
        direction: str,
        bars: pd.DataFrame,
        pole: pd.DataFrame,
        flag: pd.DataFrame,
        breakout: pd.Series,
        pole_start_index: int,
    ) -> dict[str, Any]:
        """Calculate all metrics needed by signals and diagnostics."""
        pole_start_price = float(pole.iloc[0]["open"])
        pole_end_price = float(pole.iloc[-1]["close"])
        flag_high = float(flag["high"].max())
        flag_low = float(flag["low"].min())
        pole_high = float(pole["high"].max())
        pole_low = float(pole["low"].min())
        entry_price = float(breakout["close"])
        atr = float(breakout["atr"])
        atr = atr if atr > 0 else float(bars["range"].tail(14).mean())
        recent_volume_avg = self._recent_average_volume(bars, pole_start_index)
        pole_volume_avg = float(pole["volume"].mean())
        flag_volume_avg = float(flag["volume"].mean())
        breakout_volume = float(breakout["volume"])
        breakout_range = float(breakout["high"] - breakout["low"])
        breakout_close_location = (
            (float(breakout["close"]) - float(breakout["low"])) / breakout_range
            if breakout_range > 0
            else 0.5
        )
        vwap_at_breakout = float(breakout["vwap"])
        ema_9 = float(breakout["ema_9"])
        ema_20 = float(breakout["ema_20"])
        price_vs_vwap = entry_price - vwap_at_breakout

        if direction == "LONG":
            pole_height = pole_end_price - pole_start_price
            retracement = (
                (pole_end_price - flag_low) / pole_height if pole_height > 0 else 0.0
            )
            flag_counter_volume = flag[flag["close"] < flag["open"]]["volume"]
            stop_a = flag_low
            stop_b = float(min(breakout["low"], flag.iloc[-1]["low"]))
            risk_a = entry_price - stop_a
            risk_b = entry_price - stop_b
            target_1_5R_stop_a = entry_price + risk_a * 1.5
            target_2R_stop_a = entry_price + risk_a * 2.0
            target_1_5R_stop_b = entry_price + risk_b * 1.5
            target_2R_stop_b = entry_price + risk_b * 2.0
            measured_move_target = entry_price + pole_height
            breakout_boundary = flag_high
            breakout_close_ok = entry_price > flag_high
            breakout_too_far = entry_price - flag_high > atr * 0.5
            close_strength_ok = (
                breakout_close_location
                >= 1.0 - self.config.flag_breakout_close_strength_percent
            )
            context_vwap_ok = entry_price > vwap_at_breakout
            context_ema_ok = ema_9 > ema_20
            price_near_ema_ok = entry_price >= ema_20 - atr * 0.25
            flag_vwap_ok = bool((flag["close"] > flag["vwap"]).all())
            flag_ema_ok = bool((flag["close"] >= flag["ema_20"] - atr * 0.25).all())
            structure_ok = bool(flag.iloc[-1]["close"] <= flag.iloc[0]["close"] + atr * 0.2)
            pole_direction_ok = pole_end_price > pole_start_price and pole.iloc[-1]["high"] > pole.iloc[0]["high"]
            pole_close_location = (
                (pole_end_price - pole_low) / (pole_high - pole_low)
                if pole_high > pole_low
                else 0.5
            )
            measured_move_rr_ok = (
                measured_move_target - entry_price
            ) >= max(risk_a, risk_b) * self.config.flag_min_rr
        else:
            pole_height = pole_start_price - pole_end_price
            retracement = (
                (flag_high - pole_end_price) / pole_height if pole_height > 0 else 0.0
            )
            flag_counter_volume = flag[flag["close"] > flag["open"]]["volume"]
            stop_a = flag_high
            stop_b = float(max(breakout["high"], flag.iloc[-1]["high"]))
            risk_a = stop_a - entry_price
            risk_b = stop_b - entry_price
            target_1_5R_stop_a = entry_price - risk_a * 1.5
            target_2R_stop_a = entry_price - risk_a * 2.0
            target_1_5R_stop_b = entry_price - risk_b * 1.5
            target_2R_stop_b = entry_price - risk_b * 2.0
            measured_move_target = entry_price - pole_height
            breakout_boundary = flag_low
            breakout_close_ok = entry_price < flag_low
            breakout_too_far = flag_low - entry_price > atr * 0.5
            close_strength_ok = (
                breakout_close_location
                <= self.config.flag_breakout_close_strength_percent
            )
            context_vwap_ok = entry_price < vwap_at_breakout
            context_ema_ok = ema_9 < ema_20
            price_near_ema_ok = entry_price <= ema_20 + atr * 0.25
            flag_vwap_ok = bool((flag["close"] < flag["vwap"]).all())
            flag_ema_ok = bool((flag["close"] <= flag["ema_20"] + atr * 0.25).all())
            structure_ok = bool(flag.iloc[-1]["close"] >= flag.iloc[0]["close"] - atr * 0.2)
            pole_direction_ok = pole_end_price < pole_start_price and pole.iloc[-1]["low"] < pole.iloc[0]["low"]
            pole_close_location = (
                (pole_end_price - pole_low) / (pole_high - pole_low)
                if pole_high > pole_low
                else 0.5
            )
            measured_move_rr_ok = (
                entry_price - measured_move_target
            ) >= max(risk_a, risk_b) * self.config.flag_min_rr

        pole_height_atr_multiple = pole_height / atr if atr > 0 else 0.0
        flag_range = flag_high - flag_low
        flag_too_wide = flag_range > pole_height * 0.75 if pole_height > 0 else True
        flag_volume_faded = flag_volume_avg < pole_volume_avg
        counter_volume_ok = (
            flag_counter_volume.empty
            or float(flag_counter_volume.max()) <= pole_volume_avg * 1.2
        )
        breakout_volume_vs_flag = (
            breakout_volume / flag_volume_avg if flag_volume_avg > 0 else 0.0
        )
        breakout_volume_ok = breakout_volume > flag_volume_avg
        pole_volume_ok = pole_volume_avg > recent_volume_avg and (
            pole["volume"] > recent_volume_avg
        ).any()
        pole_body_ok = bool(
            (
                (pole["close"] - pole["open"]).abs()
                / (pole["high"] - pole["low"]).replace(0, pd.NA)
            )
            .fillna(0)
            .max()
            >= 0.45
        )
        exhaustion_ok = pole_height <= atr * 5.0 if atr > 0 else True
        price_chopping_vwap = abs(price_vs_vwap) <= atr * 0.10 if atr > 0 else False
        emas_tangled = abs(ema_9 - ema_20) <= atr * 0.05 if atr > 0 else False
        extension_ok = (
            abs(price_vs_vwap) <= atr * self.config.flag_max_extension_from_vwap_atr
            if atr > 0
            else True
        )
        risk_a_ok = risk_a > 0 and risk_a <= atr * self.config.flag_max_risk_atr_multiple
        risk_b_ok = risk_b > 0 and risk_b <= atr * self.config.flag_max_risk_atr_multiple

        ema_alignment = (
            "LONG_ALIGNED"
            if ema_9 > ema_20
            else "SHORT_ALIGNED"
            if ema_9 < ema_20
            else "TANGLED"
        )
        notes = []
        if (
            self.config.flag_ideal_min_retracement
            <= retracement
            <= self.config.flag_ideal_max_retracement
        ):
            notes.append("retracement in ideal zone")
        else:
            notes.append("retracement outside ideal zone but within max if accepted")

        return {
            "pole_start_price": pole_start_price,
            "pole_end_price": pole_end_price,
            "pole_height": pole_height,
            "pole_height_atr_multiple": pole_height_atr_multiple,
            "pole_direction_ok": pole_direction_ok,
            "pole_close_location": pole_close_location,
            "pole_volume_avg": pole_volume_avg,
            "pole_volume_check": "PASS" if pole_volume_ok else "FAIL",
            "pole_body_ok": pole_body_ok,
            "exhaustion_ok": exhaustion_ok,
            "recent_volume_avg": recent_volume_avg,
            "flag_high": flag_high,
            "flag_low": flag_low,
            "flag_retracement_percent": retracement * 100.0,
            "flag_retracement_fraction": retracement,
            "flag_volume_avg": flag_volume_avg,
            "flag_volume_check": (
                "PASS" if flag_volume_faded and counter_volume_ok else "FAIL"
            ),
            "flag_volume_faded": flag_volume_faded,
            "counter_volume_ok": counter_volume_ok,
            "flag_too_wide": flag_too_wide,
            "flag_vwap_ok": flag_vwap_ok,
            "flag_ema_ok": flag_ema_ok,
            "structure_ok": structure_ok,
            "breakout_volume": breakout_volume,
            "breakout_volume_vs_flag_avg": breakout_volume_vs_flag,
            "breakout_volume_check": "PASS" if breakout_volume_ok else "FAIL",
            "breakout_close_check": (
                "PASS" if breakout_close_ok and close_strength_ok else "FAIL"
            ),
            "breakout_close_ok": breakout_close_ok,
            "breakout_boundary": breakout_boundary,
            "breakout_too_far": breakout_too_far,
            "close_strength_ok": close_strength_ok,
            "entry_price": entry_price,
            "stop_a": stop_a,
            "stop_b": stop_b,
            "risk_a": risk_a,
            "risk_b": risk_b,
            "risk_reward_check": (
                "PASS" if risk_a_ok and risk_b_ok and measured_move_rr_ok else "FAIL"
            ),
            "risk_a_ok": risk_a_ok,
            "risk_b_ok": risk_b_ok,
            "measured_move_rr_ok": measured_move_rr_ok,
            "target_1_5R_stop_a": target_1_5R_stop_a,
            "target_2R_stop_a": target_2R_stop_a,
            "target_1_5R_stop_b": target_1_5R_stop_b,
            "target_2R_stop_b": target_2R_stop_b,
            "measured_move_target": measured_move_target,
            "vwap_at_breakout": vwap_at_breakout,
            "ema_9_at_breakout": ema_9,
            "ema_20_at_breakout": ema_20,
            "close_at_breakout": entry_price,
            "price_vs_vwap": price_vs_vwap,
            "ema_alignment": ema_alignment,
            "context_vwap_ok": context_vwap_ok,
            "context_ema_ok": context_ema_ok,
            "price_near_ema_ok": price_near_ema_ok,
            "price_chopping_vwap": price_chopping_vwap,
            "emas_tangled": emas_tangled,
            "extension_ok": extension_ok,
            "notes": "; ".join(notes),
        }

    def _rejection_reasons(
        self,
        *,
        direction: str,
        measurements: dict[str, Any],
    ) -> list[str]:
        """Return ordered rejection reasons for one candidate window."""
        reasons: list[str] = []
        self._add_reason_if(
            reasons,
            measurements["pole_height"] <= 0,
            "flagpole did not move in bias direction",
        )
        self._add_reason_if(
            reasons,
            measurements["pole_height_atr_multiple"]
            < self.config.flag_min_pole_atr_multiple,
            "flagpole height below ATR threshold",
        )
        self._add_reason_if(
            reasons,
            not measurements["pole_direction_ok"],
            "flagpole did not make a clear directional high/low",
        )
        strong_pole_close_ok = (
            measurements["pole_close_location"] >= 0.75
            if direction == "LONG"
            else measurements["pole_close_location"] <= 0.25
        )
        self._add_reason_if(
            reasons,
            not strong_pole_close_ok,
            "flagpole did not close near directional extreme",
        )
        self._add_reason_if(
            reasons,
            not measurements["pole_body_ok"],
            "flagpole candle bodies too weak",
        )
        self._add_reason_if(
            reasons,
            measurements["pole_volume_check"] != "PASS",
            "flagpole volume too low",
        )
        self._add_reason_if(
            reasons,
            not measurements["exhaustion_ok"],
            "possible exhaustion spike",
        )
        if self.config.flag_require_vwap_alignment:
            self._add_reason_if(
                reasons,
                not measurements["context_vwap_ok"],
                "price not aligned with VWAP",
            )
            self._add_reason_if(
                reasons,
                measurements["price_chopping_vwap"],
                "price chopping around VWAP",
            )
        if self.config.flag_require_ema_alignment:
            self._add_reason_if(
                reasons,
                not measurements["context_ema_ok"],
                "EMA alignment unclear",
            )
            self._add_reason_if(
                reasons,
                measurements["emas_tangled"],
                "EMAs tangled",
            )
            self._add_reason_if(
                reasons,
                not measurements["price_near_ema_ok"],
                "price too far through 20 EMA",
            )
        self._add_reason_if(
            reasons,
            not measurements["extension_ok"],
            "price too extended from VWAP",
        )
        self._add_reason_if(
            reasons,
            measurements["flag_retracement_fraction"]
            > self.config.flag_max_retracement,
            "flag retracement too deep",
        )
        self._add_reason_if(
            reasons,
            measurements["flag_too_wide"],
            "flag too wide or choppy",
        )
        self._add_reason_if(
            reasons,
            not measurements["structure_ok"],
            "flag structure not controlled",
        )
        if self.config.flag_require_vwap_alignment:
            self._add_reason_if(
                reasons,
                not measurements["flag_vwap_ok"],
                "flag lost VWAP alignment",
            )
        if self.config.flag_require_ema_alignment:
            self._add_reason_if(
                reasons,
                not measurements["flag_ema_ok"],
                "flag failed to hold near 20 EMA",
            )
        if self.config.flag_require_volume_fade:
            self._add_reason_if(
                reasons,
                measurements["flag_volume_check"] != "PASS",
                "flag volume did not fade",
            )
        if self.config.flag_require_breakout_close:
            self._add_reason_if(
                reasons,
                not measurements["breakout_close_ok"],
                "breakout only wicked outside flag or did not close outside",
            )
            self._add_reason_if(
                reasons,
                not measurements["close_strength_ok"],
                "breakout candle close not strong enough",
            )
        if self.config.flag_require_breakout_volume_expansion:
            self._add_reason_if(
                reasons,
                measurements["breakout_volume_check"] != "PASS",
                "breakout volume did not expand",
            )
        self._add_reason_if(
            reasons,
            measurements["breakout_too_far"],
            "entry too far beyond flag boundary",
        )
        self._add_reason_if(
            reasons,
            not measurements["risk_a_ok"] or not measurements["risk_b_ok"],
            "risk too large or invalid",
        )
        self._add_reason_if(
            reasons,
            not measurements["measured_move_rr_ok"],
            "risk/reward below minimum",
        )
        return reasons

    def _prepare_bars(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Normalize OHLCV bars and add VWAP, EMAs, ATR, and volume baselines."""
        columns = ["date", "open", "high", "low", "close", "volume"]
        if bars is None or bars.empty or not set(columns).issubset(bars.columns):
            return pd.DataFrame(columns=columns)

        normalized = bars.copy()
        normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")
        for column in ("open", "high", "low", "close", "volume"):
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
        normalized = normalized.dropna(subset=columns)
        normalized = normalized.sort_values("date").reset_index(drop=True)
        if normalized.empty:
            return normalized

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
        normalized["range"] = normalized["high"] - normalized["low"]
        previous_close = normalized["close"].shift(1)
        true_range = pd.concat(
            (
                normalized["range"],
                (normalized["high"] - previous_close).abs(),
                (normalized["low"] - previous_close).abs(),
            ),
            axis=1,
        ).max(axis=1)
        normalized["atr"] = true_range.rolling(14, min_periods=3).mean()
        normalized["atr"] = normalized["atr"].fillna(normalized["range"].expanding().mean())
        normalized["avg_volume_10"] = (
            normalized["volume"].rolling(10, min_periods=3).mean()
        )
        normalized["avg_volume_10"] = normalized["avg_volume_10"].fillna(
            normalized["volume"].expanding().mean()
        )
        return normalized.dropna(
            subset=["vwap", "ema_9", "ema_20", "atr", "avg_volume_10"]
        ).reset_index(drop=True)

    @staticmethod
    def _recent_average_volume(bars: pd.DataFrame, pole_start_index: int) -> float:
        """Return average volume before the pole, falling back gracefully."""
        prior_volume = bars.iloc[:pole_start_index]["volume"].tail(10)
        prior_volume = prior_volume[prior_volume > 0]
        if len(prior_volume) >= 3:
            return float(prior_volume.mean())
        fallback = bars.iloc[: pole_start_index + 1]["volume"]
        fallback = fallback[fallback > 0]
        return float(fallback.mean()) if not fallback.empty else 0.0

    def _not_enough_data_diagnostic(
        self,
        *,
        symbol: str,
        direction_checked: str,
        detection_time: datetime,
        session_bar_count: int,
    ) -> FlagSetupDiagnostic:
        """Create a NOT_ENOUGH_DATA diagnostic for a symbol."""
        date_text = pd.Timestamp(detection_time).date().isoformat()
        diagnostic_id = "|".join(
            (
                date_text,
                symbol,
                direction_checked,
                "NOT_ENOUGH_DATA",
                str(session_bar_count),
            )
        )
        return FlagSetupDiagnostic(
            flag_diagnostic_id=diagnostic_id,
            date=date_text,
            symbol=symbol,
            direction_checked=direction_checked,
            strategy_name=STRATEGY_NAME,
            diagnostic_time=detection_time,
            candidate_pole_start_time=None,
            candidate_pole_end_time=None,
            candidate_flag_start_time=None,
            candidate_flag_end_time=None,
            candidate_breakout_time=None,
            status="NOT_ENOUGH_DATA",
            rejection_reason="not enough bars",
            pole_height=None,
            pole_height_atr_multiple=None,
            flag_length_bars=None,
            flag_retracement_percent=None,
            price_vs_vwap=None,
            ema_alignment="UNKNOWN",
            pole_volume_check="UNKNOWN",
            flag_volume_check="UNKNOWN",
            breakout_volume_check="UNKNOWN",
            breakout_close_check="UNKNOWN",
            risk_reward_check="UNKNOWN",
            notes=f"session bars available: {session_bar_count}",
        )

    def _rejected_bias_diagnostic(
        self,
        *,
        symbol: str,
        direction_checked: str,
        detection_time: datetime,
    ) -> FlagSetupDiagnostic:
        """Create a diagnostic when the scanner direction is unavailable."""
        date_text = pd.Timestamp(detection_time).date().isoformat()
        diagnostic_id = "|".join(
            (date_text, symbol, direction_checked, "INVALID_BIAS")
        )
        return FlagSetupDiagnostic(
            flag_diagnostic_id=diagnostic_id,
            date=date_text,
            symbol=symbol,
            direction_checked=direction_checked,
            strategy_name=STRATEGY_NAME,
            diagnostic_time=detection_time,
            candidate_pole_start_time=None,
            candidate_pole_end_time=None,
            candidate_flag_start_time=None,
            candidate_flag_end_time=None,
            candidate_breakout_time=None,
            status="REJECTED",
            rejection_reason="direction bias is not LONG or SHORT",
            pole_height=None,
            pole_height_atr_multiple=None,
            flag_length_bars=None,
            flag_retracement_percent=None,
            price_vs_vwap=None,
            ema_alignment="UNKNOWN",
            pole_volume_check="UNKNOWN",
            flag_volume_check="UNKNOWN",
            breakout_volume_check="UNKNOWN",
            breakout_close_check="UNKNOWN",
            risk_reward_check="UNKNOWN",
            notes="flag detector only checks in the finalized scanner direction",
        )

    @staticmethod
    def _normalize_direction(direction: str | None) -> str:
        """Normalize direction bias while rejecting non-directional values."""
        normalized = str(direction or "").strip().upper()
        return normalized if normalized in {"LONG", "SHORT"} else "UNKNOWN"

    @staticmethod
    def build_flag_setup_id(
        *,
        symbol: str,
        direction: str,
        pole_start_time: object,
        pole_end_time: object,
        flag_start_time: object,
        flag_end_time: object,
        breakout_time: object,
    ) -> str:
        """Build a stable ID used to dedupe detected flag setups."""
        return "|".join(
            (
                str(symbol).strip().upper(),
                direction,
                FlagSetupDetector._timestamp_id_value(pole_start_time),
                FlagSetupDetector._timestamp_id_value(pole_end_time),
                FlagSetupDetector._timestamp_id_value(flag_start_time),
                FlagSetupDetector._timestamp_id_value(flag_end_time),
                FlagSetupDetector._timestamp_id_value(breakout_time),
            )
        )

    @staticmethod
    def build_flag_diagnostic_id(
        *,
        flag_setup_id: str,
        rejection_reason: str,
    ) -> str:
        """Build a stable diagnostic ID from the setup window and result."""
        return f"{flag_setup_id}|{rejection_reason or 'DETECTED'}"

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
        """Convert a pandas timestamp into a Python datetime."""
        return pd.Timestamp(value).to_pydatetime()

    @staticmethod
    def _add_reason_if(reasons: list[str], condition: bool, reason: str) -> None:
        """Append one rejection reason once when a rule fails."""
        if condition and reason not in reasons:
            reasons.append(reason)

    @staticmethod
    def _round(value: float) -> float:
        """Round numeric signal values for CSV readability."""
        return round(float(value), 6)

    @staticmethod
    def _round_optional(value: float | None) -> float | None:
        """Round optional diagnostic values while preserving blanks."""
        if value is None or pd.isna(value):
            return None
        return round(float(value), 6)
