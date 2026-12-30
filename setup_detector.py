"""Pattern detection and diagnostics for 3-Bar and 4-Bar Play setups.

This module evaluates historical OHLCV bars only. It creates signal and
diagnostic records but has no Interactive Brokers order or execution logic.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields
from datetime import datetime

import pandas as pd


@dataclass(frozen=True, slots=True)
class SetupDetectionConfig:
    """Thresholds used to turn the strategy description into testable rules."""

    min_three_bar_bars: int = 3
    min_four_bar_bars: int = 4
    min_body_to_range: float = 0.60
    close_near_extreme_fraction: float = 0.20
    ignition_volume_multiplier: float = 1.50
    volume_lookback_bars: int = 10
    min_volume_baseline_bars: int = 3
    max_consolidation_range_fraction: float = 0.60
    max_retracement_fraction: float = 0.50
    min_risk_per_share: float = 0.05
    max_risk_per_share: float = 5.00
    reward_to_risk: float = 2.0


@dataclass(frozen=True, slots=True)
class SetupSignal:
    """One detected setup and its hypothetical, signal-only price levels."""

    ticker: str
    signal_id: str
    direction: str
    setup_type: str
    bar1_timestamp: datetime
    trigger_timestamp: datetime
    bar1_open: float
    bar1_high: float
    bar1_low: float
    bar1_close: float
    bar1_volume: float
    entry_trigger: float
    stop_price: float
    risk_per_share: float
    target_price: float
    detection_time: datetime
    status: str

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for timestamp_field in (
            "bar1_timestamp",
            "trigger_timestamp",
            "detection_time",
        ):
            row[timestamp_field] = row[timestamp_field].isoformat()
        return row


SETUP_SIGNAL_CSV_COLUMNS = [field.name for field in fields(SetupSignal)]


@dataclass(frozen=True, slots=True)
class SetupDiagnostic:
    """One evaluated setup window and the measurements behind its result."""

    timestamp: datetime
    ticker: str
    diagnostic_id: str
    scanner_direction: str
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
    risk_per_share: float | None

    def as_dict(self) -> dict:
        """Return a CSV row while preserving blanks for unavailable metrics."""
        row = asdict(self)
        for timestamp_field in (
            "timestamp",
            "bar1_timestamp",
            "bar2_timestamp",
            "bar3_timestamp",
            "bar4_timestamp",
        ):
            value = row[timestamp_field]
            row[timestamp_field] = value.isoformat() if value is not None else None
        return row


SETUP_DIAGNOSTIC_CSV_COLUMNS = [
    field.name for field in fields(SetupDiagnostic)
]


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Signals, diagnostics, and session-bar metadata for one ticker."""

    session_bar_count: int
    signals: tuple[SetupSignal, ...] = ()
    diagnostics: tuple[SetupDiagnostic, ...] = ()
    skip_reason: str | None = None


class SetupDetector:
    """Evaluate every consecutive setup window in today's completed RTH bars."""

    def __init__(
        self,
        config: SetupDetectionConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        """Store explicit pattern and risk thresholds for later tuning."""
        self.config = config or SetupDetectionConfig()
        self.logger = logger or logging.getLogger(__name__)

    def detect(
        self,
        ticker: str,
        bars: pd.DataFrame,
        detection_time: datetime,
        *,
        session_bars: pd.DataFrame | None = None,
        scanner_direction: str | None = None,
    ) -> DetectionResult:
        """Evaluate 3-Bar and 4-Bar windows and explain every outcome."""
        symbol = ticker.strip().upper()
        normalized_scanner_direction = self._normalize_direction(scanner_direction)
        normalized_bars = self._normalize_bars(bars)
        if session_bars is None:
            normalized_session_bars = self._bars_for_detection_date(
                normalized_bars,
                detection_time,
            )
        else:
            normalized_session_bars = self._bars_for_detection_date(
                self._normalize_bars(session_bars),
                detection_time,
            )

        session_bar_count = len(normalized_session_bars)
        signals: list[SetupSignal] = []
        diagnostics: list[SetupDiagnostic] = []

        if session_bar_count < self.config.min_three_bar_bars:
            diagnostics.append(
                self._not_enough_data_diagnostic(
                    ticker=symbol,
                    scanner_direction=normalized_scanner_direction,
                    setup_type="3_BAR",
                    session_bars=normalized_session_bars,
                    detection_time=detection_time,
                )
            )
            diagnostics.append(
                self._not_enough_data_diagnostic(
                    ticker=symbol,
                    scanner_direction=normalized_scanner_direction,
                    setup_type="4_BAR",
                    session_bars=normalized_session_bars,
                    detection_time=detection_time,
                )
            )
            return DetectionResult(
                session_bar_count=session_bar_count,
                diagnostics=tuple(diagnostics),
                skip_reason=(
                    "Not enough completed current-session bars "
                    "to evaluate 3-Bar setup."
                ),
            )

        for start in range(session_bar_count - 2):
            signal, diagnostic = self._evaluate_window(
                ticker=symbol,
                scanner_direction=normalized_scanner_direction,
                setup_type="3_BAR",
                window=normalized_session_bars.iloc[start : start + 3],
                all_bars=normalized_bars,
                detection_time=detection_time,
            )
            diagnostics.append(diagnostic)
            if signal is not None:
                signals.append(signal)

        if session_bar_count < self.config.min_four_bar_bars:
            diagnostics.append(
                self._not_enough_data_diagnostic(
                    ticker=symbol,
                    scanner_direction=normalized_scanner_direction,
                    setup_type="4_BAR",
                    session_bars=normalized_session_bars,
                    detection_time=detection_time,
                )
            )
        else:
            for start in range(session_bar_count - 3):
                signal, diagnostic = self._evaluate_window(
                    ticker=symbol,
                    scanner_direction=normalized_scanner_direction,
                    setup_type="4_BAR",
                    window=normalized_session_bars.iloc[start : start + 4],
                    all_bars=normalized_bars,
                    detection_time=detection_time,
                )
                diagnostics.append(diagnostic)
                if signal is not None:
                    signals.append(signal)

        return DetectionResult(
            session_bar_count=session_bar_count,
            signals=tuple(signals),
            diagnostics=tuple(diagnostics),
        )

    def _evaluate_window(
        self,
        *,
        ticker: str,
        scanner_direction: str,
        setup_type: str,
        window: pd.DataFrame,
        all_bars: pd.DataFrame,
        detection_time: datetime,
    ) -> tuple[SetupSignal | None, SetupDiagnostic]:
        """Evaluate one complete candidate window and retain every failed rule."""
        bar1 = window.iloc[0]
        bar2 = window.iloc[1]
        if setup_type == "3_BAR":
            consolidation_bars = [bar2]
            trigger_bar = window.iloc[2]
        elif setup_type == "4_BAR":
            consolidation_bars = [bar2, window.iloc[2]]
            trigger_bar = window.iloc[3]
        else:
            raise ValueError(f"Unsupported setup type: {setup_type}")

        candidate_direction = self._candidate_direction(bar1)
        ignition_range = float(bar1["high"]) - float(bar1["low"])
        candle_body = abs(float(bar1["close"]) - float(bar1["open"]))
        bar1_body_percent = (
            candle_body / ignition_range * 100.0 if ignition_range > 0 else 0.0
        )
        bar1_close_location = (
            (float(bar1["close"]) - float(bar1["low"]))
            / ignition_range
            * 100.0
            if ignition_range > 0
            else None
        )
        recent_avg_volume = self._recent_average_volume(bar1, all_bars)
        bar2_retrace_percent = self._retracement_percent(
            bar1,
            bar2,
            candidate_direction,
        )

        rejection_reasons: list[str] = []
        if (
            ignition_range <= 0
            or bar1_body_percent < self.config.min_body_to_range * 100.0
        ):
            self._add_reason(rejection_reasons, "Bar 1 body too small")

        closes_near_extreme = False
        if bar1_close_location is not None:
            if candidate_direction == "LONG":
                closes_near_extreme = (
                    bar1_close_location
                    >= (1.0 - self.config.close_near_extreme_fraction) * 100.0
                )
            elif candidate_direction == "SHORT":
                closes_near_extreme = (
                    bar1_close_location
                    <= self.config.close_near_extreme_fraction * 100.0
                )
        if not closes_near_extreme:
            self._add_reason(
                rejection_reasons,
                "Bar 1 did not close near high/low",
            )

        if (
            recent_avg_volume is None
            or float(bar1["volume"])
            < recent_avg_volume * self.config.ignition_volume_multiplier
        ):
            self._add_reason(rejection_reasons, "Bar 1 volume too low")

        if (
            scanner_direction in {"LONG", "SHORT"}
            and candidate_direction in {"LONG", "SHORT"}
            and candidate_direction != scanner_direction
        ):
            self._add_reason(
                rejection_reasons,
                "setup direction did not match scanner direction",
            )

        for consolidation_number, consolidation_bar in enumerate(
            consolidation_bars,
            start=2,
        ):
            consolidation_range = float(
                consolidation_bar["high"] - consolidation_bar["low"]
            )
            if (
                ignition_range <= 0
                or consolidation_range
                > ignition_range * self.config.max_consolidation_range_fraction
            ):
                self._add_reason(
                    rejection_reasons,
                    f"Bar {consolidation_number} candle too large",
                )

            retrace_percent = self._retracement_percent(
                bar1,
                consolidation_bar,
                candidate_direction,
            )
            if (
                retrace_percent is not None
                and retrace_percent
                > self.config.max_retracement_fraction * 100.0
            ):
                self._add_reason(
                    rejection_reasons,
                    f"Bar {consolidation_number} retraced too much",
                )

            if candidate_direction == "LONG" and float(
                consolidation_bar["high"]
            ) > float(bar1["high"]):
                self._add_reason(
                    rejection_reasons,
                    f"Bar {consolidation_number} broke Bar 1 before trigger",
                )
            elif candidate_direction == "SHORT" and float(
                consolidation_bar["low"]
            ) < float(bar1["low"]):
                self._add_reason(
                    rejection_reasons,
                    f"Bar {consolidation_number} broke Bar 1 before trigger",
                )

        entry_trigger: float | None = None
        stop_price: float | None = None
        risk_per_share: float | None = None
        breakout_happened = False

        if candidate_direction == "LONG":
            entry_trigger = max(float(bar["high"]) for bar in consolidation_bars)
            stop_price = (float(bar1["high"]) + float(bar1["low"])) / 2.0
            risk_per_share = entry_trigger - stop_price
            breakout_happened = float(trigger_bar["high"]) > entry_trigger
        elif candidate_direction == "SHORT":
            entry_trigger = min(float(bar["low"]) for bar in consolidation_bars)
            stop_price = (float(bar1["high"]) + float(bar1["low"])) / 2.0
            risk_per_share = stop_price - entry_trigger
            breakout_happened = float(trigger_bar["low"]) < entry_trigger

        if not breakout_happened:
            self._add_reason(
                rejection_reasons,
                "no breakout/breakdown trigger",
            )

        if risk_per_share is not None:
            if risk_per_share < self.config.min_risk_per_share:
                self._add_reason(rejection_reasons, "risk too small")
            elif risk_per_share > self.config.max_risk_per_share:
                self._add_reason(rejection_reasons, "risk too large")

        result = "REJECTED" if rejection_reasons else "DETECTED"
        rejection_reason = "; ".join(rejection_reasons)
        bar1_timestamp = self._as_datetime(bar1["date"])
        bar2_timestamp = self._as_datetime(bar2["date"])
        bar3_timestamp = self._as_datetime(window.iloc[2]["date"])
        bar4_timestamp = (
            self._as_datetime(window.iloc[3]["date"])
            if setup_type == "4_BAR"
            else None
        )
        diagnostic_id = self.build_diagnostic_id(
            ticker=ticker,
            setup_type_checked=setup_type,
            candidate_direction=candidate_direction,
            bar1_timestamp=bar1_timestamp,
            bar2_timestamp=bar2_timestamp,
            bar3_timestamp=bar3_timestamp,
            bar4_timestamp=bar4_timestamp,
            rejection_reason=rejection_reason,
        )
        diagnostic = SetupDiagnostic(
            timestamp=detection_time,
            ticker=ticker,
            diagnostic_id=diagnostic_id,
            scanner_direction=scanner_direction,
            setup_type_checked=setup_type,
            candidate_direction=candidate_direction,
            bar1_timestamp=bar1_timestamp,
            bar2_timestamp=bar2_timestamp,
            bar3_timestamp=bar3_timestamp,
            bar4_timestamp=bar4_timestamp,
            result=result,
            rejection_reason=rejection_reason,
            bar1_body_percent=bar1_body_percent,
            bar1_close_location=bar1_close_location,
            bar1_volume=float(bar1["volume"]),
            recent_avg_volume=recent_avg_volume,
            bar2_retrace_percent=bar2_retrace_percent,
            entry_trigger=entry_trigger,
            stop_price=stop_price,
            risk_per_share=risk_per_share,
        )

        if rejection_reasons:
            return None, diagnostic

        assert entry_trigger is not None
        assert stop_price is not None
        assert risk_per_share is not None
        target_price = (
            entry_trigger + self.config.reward_to_risk * risk_per_share
            if candidate_direction == "LONG"
            else entry_trigger - self.config.reward_to_risk * risk_per_share
        )
        trigger_timestamp = self._as_datetime(trigger_bar["date"])
        signal_id = self.build_signal_id(
            ticker=ticker,
            setup_type=setup_type,
            direction=candidate_direction,
            bar1_timestamp=bar1_timestamp,
            trigger_timestamp=trigger_timestamp,
        )
        signal = SetupSignal(
            ticker=ticker,
            signal_id=signal_id,
            direction=candidate_direction,
            setup_type=setup_type,
            bar1_timestamp=bar1_timestamp,
            trigger_timestamp=trigger_timestamp,
            bar1_open=float(bar1["open"]),
            bar1_high=float(bar1["high"]),
            bar1_low=float(bar1["low"]),
            bar1_close=float(bar1["close"]),
            bar1_volume=float(bar1["volume"]),
            entry_trigger=entry_trigger,
            stop_price=stop_price,
            risk_per_share=risk_per_share,
            target_price=target_price,
            detection_time=detection_time,
            status="DETECTED",
        )
        self.logger.info(
            "Detected %s %s setup for %s: entry=%.2f stop=%.2f target=%.2f",
            setup_type,
            candidate_direction,
            ticker,
            entry_trigger,
            stop_price,
            target_price,
        )
        return signal, diagnostic

    def _not_enough_data_diagnostic(
        self,
        *,
        ticker: str,
        scanner_direction: str,
        setup_type: str,
        session_bars: pd.DataFrame,
        detection_time: datetime,
    ) -> SetupDiagnostic:
        """Create a diagnostic row when a complete candidate window is absent."""
        timestamps = [
            self._as_datetime(value) for value in session_bars.get("date", [])
        ]
        padded_timestamps: list[datetime | None] = timestamps[:4]
        padded_timestamps.extend([None] * (4 - len(padded_timestamps)))
        candidate_direction = (
            self._candidate_direction(session_bars.iloc[0])
            if not session_bars.empty
            else "UNKNOWN"
        )
        diagnostic_id = self.build_diagnostic_id(
            ticker=ticker,
            setup_type_checked=setup_type,
            candidate_direction=candidate_direction,
            bar1_timestamp=padded_timestamps[0],
            bar2_timestamp=padded_timestamps[1],
            bar3_timestamp=padded_timestamps[2],
            bar4_timestamp=padded_timestamps[3],
            rejection_reason="not enough bars",
        )
        return SetupDiagnostic(
            timestamp=detection_time,
            ticker=ticker,
            diagnostic_id=diagnostic_id,
            scanner_direction=scanner_direction,
            setup_type_checked=setup_type,
            candidate_direction=candidate_direction,
            bar1_timestamp=padded_timestamps[0],
            bar2_timestamp=padded_timestamps[1],
            bar3_timestamp=padded_timestamps[2],
            bar4_timestamp=padded_timestamps[3],
            result="NOT_ENOUGH_DATA",
            rejection_reason="not enough bars",
            bar1_body_percent=None,
            bar1_close_location=None,
            bar1_volume=None,
            recent_avg_volume=None,
            bar2_retrace_percent=None,
            entry_trigger=None,
            stop_price=None,
            risk_per_share=None,
        )

    def _recent_average_volume(
        self,
        bar1: pd.Series,
        all_bars: pd.DataFrame,
    ) -> float | None:
        """Return the recent average volume immediately before Bar 1."""
        bar1_timestamp = pd.Timestamp(bar1["date"])
        baseline = all_bars[all_bars["date"] < bar1_timestamp].tail(
            self.config.volume_lookback_bars
        )["volume"]
        baseline = baseline[baseline > 0]
        if len(baseline) < self.config.min_volume_baseline_bars:
            return None
        return float(baseline.mean())

    @staticmethod
    def _candidate_direction(bar1: pd.Series) -> str:
        """Use Bar 1 candle color as the candidate LONG/SHORT direction."""
        close = float(bar1["close"])
        open_price = float(bar1["open"])
        if close > open_price:
            return "LONG"
        if close < open_price:
            return "SHORT"
        return "UNKNOWN"

    @staticmethod
    def _normalize_direction(direction: str | None) -> str:
        """Normalize scanner direction while allowing standalone detector use."""
        normalized = str(direction or "").strip().upper()
        return normalized if normalized in {"LONG", "SHORT"} else "UNKNOWN"

    @staticmethod
    def _retracement_percent(
        bar1: pd.Series,
        consolidation_bar: pd.Series,
        direction: str,
    ) -> float | None:
        """Measure how far a consolidation candle retraced through Bar 1."""
        ignition_range = float(bar1["high"]) - float(bar1["low"])
        if ignition_range <= 0:
            return None
        if direction == "LONG":
            return (
                (float(bar1["high"]) - float(consolidation_bar["low"]))
                / ignition_range
                * 100.0
            )
        if direction == "SHORT":
            return (
                (float(consolidation_bar["high"]) - float(bar1["low"]))
                / ignition_range
                * 100.0
            )
        return None

    @staticmethod
    def _add_reason(reasons: list[str], reason: str) -> None:
        """Append one rejection reason without duplicating it."""
        if reason not in reasons:
            reasons.append(reason)

    @staticmethod
    def build_signal_id(
        *,
        ticker: str,
        setup_type: str,
        direction: str,
        bar1_timestamp: datetime,
        trigger_timestamp: datetime,
    ) -> str:
        """Build the stable identity used to suppress repeat detections."""
        return "|".join(
            (
                ticker.strip().upper(),
                setup_type,
                direction,
                bar1_timestamp.isoformat(),
                trigger_timestamp.isoformat(),
            )
        )

    @classmethod
    def build_diagnostic_id(
        cls,
        *,
        ticker: str,
        setup_type_checked: str,
        candidate_direction: str,
        bar1_timestamp: object,
        bar2_timestamp: object,
        bar3_timestamp: object,
        bar4_timestamp: object,
        rejection_reason: str,
    ) -> str:
        """Build the stable identity used by the daily diagnostic ledger."""
        return "|".join(
            (
                ticker.strip().upper(),
                setup_type_checked,
                candidate_direction,
                cls._timestamp_id_value(bar1_timestamp),
                cls._timestamp_id_value(bar2_timestamp),
                cls._timestamp_id_value(bar3_timestamp),
                cls._timestamp_id_value(bar4_timestamp),
                rejection_reason,
            )
        )

    @staticmethod
    def _timestamp_id_value(value: object) -> str:
        """Return a stable timestamp component, or blank when unavailable."""
        if value is None or pd.isna(value):
            return ""
        if str(value).strip() == "":
            return ""
        return pd.Timestamp(value).isoformat()

    @staticmethod
    def _as_datetime(value: object) -> datetime:
        """Convert a pandas/IBKR bar timestamp into a Python datetime."""
        return pd.Timestamp(value).to_pydatetime()

    @staticmethod
    def _bars_for_detection_date(
        bars: pd.DataFrame,
        detection_time: datetime,
    ) -> pd.DataFrame:
        """Keep only bars from the Eastern-market date being monitored."""
        if bars.empty:
            return bars
        detection_date = pd.Timestamp(detection_time).date()
        return bars[bars["date"].dt.date == detection_date]

    @staticmethod
    def _normalize_bars(bars: pd.DataFrame) -> pd.DataFrame:
        """Validate and sort the OHLCV columns required by the detector."""
        columns = ["date", "open", "high", "low", "close", "volume"]
        if bars is None or bars.empty:
            return pd.DataFrame(columns=columns)

        required_columns = set(columns)
        if not required_columns.issubset(bars.columns):
            return pd.DataFrame(columns=columns)

        normalized = bars.copy()
        normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")
        for column in ("open", "high", "low", "close", "volume"):
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

        normalized = normalized.dropna(subset=columns)
        normalized = normalized.sort_values("date").reset_index(drop=True)
        return normalized
