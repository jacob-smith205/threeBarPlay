"""Momentum-direction analysis for futures setup monitoring.

Futures do not go through the stock gap/RVOL scanner. This analyzer uses only
current-session five-minute bars from the configured U.S. morning window to
decide whether the setup detector should look for LONG, SHORT, or no trade
candidate direction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig


@dataclass(frozen=True, slots=True)
class FuturesMomentumResult:
    """One futures momentum row for the daily CSV ledger."""

    momentum_id: str
    date: str
    timestamp: datetime
    symbol: str
    contract_local_symbol: str
    contract_month: str
    current_price: float | None
    vwap: float | None
    ema_9: float | None
    ema_20: float | None
    ema_50: float | None
    opening_range_high: float | None
    opening_range_low: float | None
    last_close_1: float | None
    last_close_2: float | None
    momentum_score: int
    momentum_direction: str
    reason: str
    bars_used: int
    source_last_completed_bar: datetime | None
    created_at: datetime

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        row["timestamp"] = self.timestamp.isoformat()
        row["source_last_completed_bar"] = (
            self.source_last_completed_bar.isoformat()
            if self.source_last_completed_bar is not None
            else None
        )
        row["created_at"] = self.created_at.isoformat()
        return row


FUTURES_MOMENTUM_CSV_COLUMNS = [
    field.name for field in fields(FuturesMomentumResult)
]


class FuturesMomentumAnalyzer:
    """Calculate futures momentum direction from intraday price action."""

    def __init__(self, scanner_config: ScannerConfig) -> None:
        """Store opening-range and market-timezone settings from config."""
        self.config = scanner_config

    def analyze(
        self,
        bars: pd.DataFrame,
        *,
        symbol: str,
        contract_local_symbol: str,
        contract_month: str,
        created_at: datetime,
    ) -> FuturesMomentumResult:
        """Return one momentum decision row for the latest completed bars."""
        normalized_symbol = str(symbol).strip().upper()
        date_text = created_at.date().isoformat()
        momentum_id = "|".join(
            (
                date_text,
                created_at.isoformat(),
                normalized_symbol,
                str(contract_month),
            )
        )
        empty_result = FuturesMomentumResult(
            momentum_id=momentum_id,
            date=date_text,
            timestamp=created_at,
            symbol=normalized_symbol,
            contract_local_symbol=contract_local_symbol,
            contract_month=str(contract_month),
            current_price=None,
            vwap=None,
            ema_9=None,
            ema_20=None,
            ema_50=None,
            opening_range_high=None,
            opening_range_low=None,
            last_close_1=None,
            last_close_2=None,
            momentum_score=0,
            momentum_direction="NEUTRAL",
            reason="not enough bars for futures momentum analysis",
            bars_used=0,
            source_last_completed_bar=None,
            created_at=created_at,
        )

        normalized_bars = self._normalize_bars(bars)
        if normalized_bars.empty:
            return empty_result

        closes = normalized_bars["close"]
        volumes = normalized_bars["volume"].clip(lower=0)
        typical_price = (
            normalized_bars["high"] + normalized_bars["low"] + normalized_bars["close"]
        ) / 3.0
        volume_total = float(volumes.sum())
        vwap = (
            float((typical_price * volumes).sum() / volume_total)
            if volume_total > 0
            else None
        )
        ema_9 = float(closes.ewm(span=9, adjust=False).mean().iloc[-1])
        ema_20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
        ema_50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
        current_price = float(closes.iloc[-1])
        last_close_1 = float(closes.iloc[-1])
        last_close_2 = float(closes.iloc[-2]) if len(closes) >= 2 else None
        opening_range = self._opening_range_bars(normalized_bars)
        opening_range_high = (
            float(opening_range["high"].max()) if not opening_range.empty else None
        )
        opening_range_low = (
            float(opening_range["low"].min()) if not opening_range.empty else None
        )

        score = 0
        reasons: list[str] = []
        if vwap is not None:
            if current_price > vwap:
                score += 1
                reasons.append("current price above VWAP")
            elif current_price < vwap:
                score -= 1
                reasons.append("current price below VWAP")
        else:
            reasons.append("VWAP unavailable because volume is zero")

        if ema_9 > ema_20:
            score += 1
            reasons.append("9 EMA above 20 EMA")
        elif ema_9 < ema_20:
            score -= 1
            reasons.append("9 EMA below 20 EMA")

        if ema_20 > ema_50:
            score += 1
            reasons.append("20 EMA above 50 EMA")
        elif ema_20 < ema_50:
            score -= 1
            reasons.append("20 EMA below 50 EMA")

        if opening_range_high is not None and current_price > opening_range_high:
            score += 1
            reasons.append("current price above opening range high")
        elif opening_range_low is not None and current_price < opening_range_low:
            score -= 1
            reasons.append("current price below opening range low")
        else:
            reasons.append("current price inside opening range")

        if vwap is not None and last_close_2 is not None:
            if last_close_1 > vwap and last_close_2 > vwap:
                score += 1
                reasons.append("last two closes above VWAP")
            elif last_close_1 < vwap and last_close_2 < vwap:
                score -= 1
                reasons.append("last two closes below VWAP")
        else:
            reasons.append("not enough closes for two-close VWAP check")

        if score >= 3:
            direction = "LONG"
        elif score <= -3:
            direction = "SHORT"
        else:
            direction = "NEUTRAL"

        return FuturesMomentumResult(
            momentum_id=momentum_id,
            date=date_text,
            timestamp=created_at,
            symbol=normalized_symbol,
            contract_local_symbol=contract_local_symbol,
            contract_month=str(contract_month),
            current_price=self._round(current_price),
            vwap=self._round(vwap),
            ema_9=self._round(ema_9),
            ema_20=self._round(ema_20),
            ema_50=self._round(ema_50),
            opening_range_high=self._round(opening_range_high),
            opening_range_low=self._round(opening_range_low),
            last_close_1=self._round(last_close_1),
            last_close_2=self._round(last_close_2),
            momentum_score=score,
            momentum_direction=direction,
            reason="; ".join(reasons),
            bars_used=len(normalized_bars),
            source_last_completed_bar=self._as_datetime(
                normalized_bars["date"].iloc[-1]
            ),
            created_at=created_at,
        )

    def analyze_as_of(
        self,
        bars: pd.DataFrame,
        *,
        symbol: str,
        contract_local_symbol: str,
        contract_month: str,
        as_of: datetime,
        timeframe_minutes: int = 5,
    ) -> FuturesMomentumResult:
        """Calculate momentum using only bars completed by ``as_of``.

        IBKR timestamps intraday bars by their start time. A five-minute bar
        stamped 09:50 is therefore unavailable until 09:55. Filtering by bar
        end prevents a later poll from applying future momentum to an earlier
        ORB confirmation.
        """
        market_zone = ZoneInfo(self.config.market_timezone)
        cutoff = pd.Timestamp(as_of)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize(market_zone)
        else:
            cutoff = cutoff.tz_convert(market_zone)

        normalized = self._normalize_bars(bars)
        if not normalized.empty:
            timestamps = normalized["date"]
            if timestamps.dt.tz is None:
                normalized["date"] = timestamps.dt.tz_localize(
                    market_zone,
                    ambiguous="NaT",
                    nonexistent="shift_forward",
                )
            else:
                normalized["date"] = timestamps.dt.tz_convert(market_zone)
            bar_ends = normalized["date"] + pd.Timedelta(minutes=timeframe_minutes)
            normalized = normalized[bar_ends <= cutoff].copy()

        return self.analyze(
            normalized,
            symbol=symbol,
            contract_local_symbol=contract_local_symbol,
            contract_month=contract_month,
            created_at=cutoff.to_pydatetime(),
        )

    def _opening_range_bars(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Return bars from 9:30 AM through the first 15 minutes."""
        start_time = time.fromisoformat(self.config.futures_monitor_start_time)
        opening_range_end = (
            datetime.combine(date.today(), start_time)
            + pd.Timedelta(minutes=15)
        ).time()
        timestamps = bars["date"]
        return bars[
            timestamps.dt.time.map(
                lambda bar_time: start_time <= bar_time < opening_range_end
            )
        ]

    @staticmethod
    def _normalize_bars(bars: pd.DataFrame) -> pd.DataFrame:
        """Validate and sort the OHLCV columns needed for momentum analysis."""
        columns = ["date", "open", "high", "low", "close", "volume"]
        if bars is None or bars.empty:
            return pd.DataFrame(columns=columns)
        if not set(columns).issubset(bars.columns):
            return pd.DataFrame(columns=columns)

        normalized = bars.copy()
        normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")
        for column in ("open", "high", "low", "close", "volume"):
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
        normalized = normalized.dropna(subset=columns)
        return normalized.sort_values("date").reset_index(drop=True)

    @staticmethod
    def _round(value: float | None) -> float | None:
        """Round numeric CSV values while preserving blanks for unavailable data."""
        if value is None or pd.isna(value):
            return None
        return round(float(value), 6)

    @staticmethod
    def _as_datetime(value: object) -> datetime:
        """Return a pandas/IBKR timestamp as a Python datetime."""
        return pd.Timestamp(value).to_pydatetime()
