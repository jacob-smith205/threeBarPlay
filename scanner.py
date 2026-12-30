"""Gap-and-volume candidate scanner for a future 3-Bar / 4-Bar Play strategy.

This module finds and ranks momentum stocks only. Pattern confirmation, option
selection, order placement, and trade logging belong in later modules that
consume the returned ``ScannerCandidate`` objects.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, fields
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig, dated_output_dir
from data_manager import IBDataManager, PreviousCloseResult
from market_filter import MarketFilter, MarketFilterContext
from models import ScannerCandidate


# Supplying explicit columns makes an empty scan produce a useful header-only CSV.
CANDIDATE_CSV_COLUMNS = [field.name for field in fields(ScannerCandidate)]


@dataclass(slots=True)
class ScannerStatistics:
    """Per-run counts used by scheduled scanner summary logging."""

    total_requested: int = 0
    rejected_gap_below_one: int = 0
    rejected_mid_gap_low_rvol: int = 0
    rejected_price_below_minimum: int = 0
    rejected_invalid_data: int = 0
    rejected_other: int = 0
    accepted_after_filters: int = 0
    output_count: int = 0


def load_tickers(tickers_file: Path) -> list[str]:
    """Load unique uppercase symbols, ignoring blank lines and comments."""
    if not tickers_file.exists():
        raise FileNotFoundError(f"Ticker file not found: {tickers_file}")

    tickers: list[str] = []
    for line in tickers_file.read_text(encoding="utf-8").splitlines():
        ticker = line.split("#", maxsplit=1)[0].strip().upper()
        if ticker:
            tickers.append(ticker)

    return list(dict.fromkeys(tickers))


class MomentumScanner:
    """Apply data-quality checks, momentum filters, scoring, and ranking."""

    def __init__(
        self,
        data_manager: IBDataManager,
        scanner_config: ScannerConfig,
        market_filter: MarketFilter | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        """Use injected data and market-filter services for easier extension."""
        self.data_manager = data_manager
        self.scanner_config = scanner_config
        self.market_filter = market_filter or MarketFilter(data_manager, scanner_config)
        self.logger = logger or logging.getLogger(__name__)
        self.statistics = ScannerStatistics()
        self._scan_date = datetime.now(
            ZoneInfo(self.scanner_config.market_timezone)
        ).date()

    async def scan(self, tickers: list[str] | None = None) -> list[ScannerCandidate]:
        """Scan a ticker list and return the highest-scoring candidates.

        When ``tickers`` is omitted, the scanner uses the full ``tickers.txt``
        universe. The scheduler passes smaller lists later in the morning so
        final-watchlist monitoring does not keep querying every stock.
        """
        if tickers is None:
            tickers = load_tickers(self.scanner_config.tickers_file)
        else:
            tickers = self._normalize_ticker_list(tickers)

        self.statistics = ScannerStatistics(total_requested=len(tickers))
        self._scan_date = datetime.now(
            ZoneInfo(self.scanner_config.market_timezone)
        ).date()
        if not tickers:
            self.logger.warning("Ticker universe is empty: %s", self.scanner_config.tickers_file)
            return []

        market_context: MarketFilterContext | None = None
        if self.scanner_config.use_market_filter:
            # SPY/QQQ are fetched once per scan instead of once per stock.
            market_context = await self.market_filter.build_context()
            if market_context is None:
                self.logger.warning(
                    "Market filter is enabled, but SPY/QQQ alignment could not be calculated."
                )

        candidates: list[ScannerCandidate] = []
        for ticker in tickers:
            try:
                candidate = await self._scan_ticker(ticker, market_context)
            except Exception as exc:
                self.logger.exception("Failed scanning %s. Continuing.", ticker)
                self._record_rejection(
                    ticker,
                    "invalid_data",
                    f"unexpected scanner error: {exc}",
                )
                candidate = None

            if candidate is not None:
                candidates.append(candidate)
                self.statistics.accepted_after_filters += 1

            if self.scanner_config.request_delay_seconds > 0:
                await asyncio.sleep(self.scanner_config.request_delay_seconds)

        # Ranking happens after every ticker is evaluated so only the strongest
        # candidates occupy the limited watchlist slots.
        ranked = sorted(candidates, key=lambda item: item.scanner_score, reverse=True)
        if self.scanner_config.enforce_score_threshold:
            ranked = [
                candidate
                for candidate in ranked
                if candidate.scanner_score >= self.scanner_config.score_threshold
            ]
        ranked = ranked[: self.scanner_config.max_candidates]

        for rank, candidate in enumerate(ranked, start=1):
            candidate.watchlist_rank = rank

        self.statistics.output_count = len(ranked)
        # Future 3-Bar / 4-Bar setup detection can consume this ranked list.
        return ranked

    @staticmethod
    def _normalize_ticker_list(tickers: list[str]) -> list[str]:
        """Return unique uppercase symbols from a scheduler-provided list."""
        normalized: list[str] = []
        for ticker in tickers:
            symbol = str(ticker).strip().upper()
            if symbol:
                normalized.append(symbol)
        return list(dict.fromkeys(normalized))

    async def _scan_ticker(
        self,
        ticker: str,
        market_context: MarketFilterContext | None,
    ) -> ScannerCandidate | None:
        """Build one candidate, or return None when any required rule fails."""
        # The default request uses useRTH=False so the current bar can represent
        # premarket momentum before the regular session opens.
        bars = await self.data_manager.get_stock_bars(ticker)
        if bars.empty:
            self._record_rejection(ticker, "invalid_data", "empty historical data")
            return None

        latest_current_timestamp = pd.Timestamp(bars.iloc[-1]["date"])
        try:
            # Previous close comes from a separate RTH-only request. Mixing in
            # extended-hours data would make the gap percentage inaccurate.
            previous_close_result = await self.data_manager.get_previous_regular_close(
                ticker,
                latest_current_timestamp,
            )
        except Exception as exc:
            self._record_rejection(
                ticker,
                "invalid_data",
                f"invalid previous close: {exc}",
                warning=True,
            )
            return None

        metrics = self._calculate_metrics(ticker, bars, previous_close_result)
        if metrics is None:
            return None

        direction = "LONG" if metrics["gap_percent"] >= 0 else "SHORT"

        if self.scanner_config.use_market_filter:
            # Market alignment is a broad context check, not a trade signal.
            market_filter_passed = self.market_filter.passes(direction, market_context)
            if not market_filter_passed:
                self.logger.info("Skipping %s: market filter did not align.", ticker)
                return None
        else:
            market_filter_passed = True

        scanner_score = self._score_candidate(
            gap_percent=metrics["gap_percent"],
            relative_volume=metrics["relative_volume"],
            current_price=metrics["current_price"],
            market_filter_passed=market_filter_passed,
        )

        if (
            self.scanner_config.enforce_score_threshold
            and scanner_score < self.scanner_config.score_threshold
        ):
            self.logger.info(
                "Skipping %s: score %.2f below threshold %.2f.",
                ticker,
                scanner_score,
                self.scanner_config.score_threshold,
            )
            return None

        # This object is watchlist data only. A future strategy layer can check
        # the actual 3-Bar / 4-Bar pattern and choose stock versus options.
        contract_metadata = self.data_manager.get_contract_metadata(ticker)
        data_quality_flag, data_quality_notes = self._data_quality_status(metrics)
        if data_quality_flag == "WARNING":
            self.logger.warning(
                "%s data quality WARNING: %s",
                ticker,
                data_quality_notes,
            )
        return ScannerCandidate(
            ticker=ticker,
            direction=direction,
            current_price=metrics["current_price"],
            previous_close=metrics["previous_close"],
            gap_percent=metrics["gap_percent"],
            latest_volume=metrics["latest_volume"],
            ten_bar_avg_volume=metrics["ten_bar_avg_volume"],
            relative_volume=metrics["relative_volume"],
            scanner_score=scanner_score,
            market_filter_passed=market_filter_passed,
            data_quality_flag=data_quality_flag,
            data_quality_notes=data_quality_notes,
            current_price_timestamp=self._as_datetime(
                metrics["current_price_timestamp"]
            ),
            previous_close_timestamp=self._as_datetime(
                metrics["previous_close_timestamp"]
            ),
            contract_conId=contract_metadata.con_id,
            contract_localSymbol=contract_metadata.local_symbol,
            contract_primaryExchange=contract_metadata.primary_exchange,
        )

    def _calculate_metrics(
        self,
        ticker: str,
        bars: pd.DataFrame,
        previous_close_result: PreviousCloseResult,
    ) -> dict[str, object] | None:
        """Calculate gap and relative volume after validating required price data."""
        latest_bar = bars.iloc[-1]
        current_price = pd.to_numeric(latest_bar.get("close"), errors="coerce")
        raw_current_timestamp = latest_bar.get("date")
        current_price_timestamp = (
            pd.Timestamp(raw_current_timestamp)
            if raw_current_timestamp is not None and not pd.isna(raw_current_timestamp)
            else pd.NaT
        )
        latest_volume = float(latest_bar["volume"])

        if pd.isna(current_price) or current_price <= 0:
            self._record_rejection(ticker, "invalid_data", "invalid current price")
            return None

        current_price = float(current_price)
        if pd.isna(current_price_timestamp):
            self._record_rejection(
                ticker,
                "invalid_data",
                "current price timestamp is missing",
            )
            return None

        if current_price < self.scanner_config.min_current_price:
            self._record_rejection(
                ticker,
                "price_below_minimum",
                (
                    f"current price {current_price:.2f} below minimum "
                    f"{self.scanner_config.min_current_price:.2f}"
                ),
            )
            return None

        previous_close = pd.to_numeric(
            previous_close_result.previous_close,
            errors="coerce",
        )
        previous_close_timestamp = pd.Timestamp(previous_close_result.timestamp)
        if pd.isna(previous_close) or previous_close <= 0:
            self._record_rejection(
                ticker,
                "invalid_data",
                "invalid previous close",
                warning=True,
            )
            return None
        previous_close = float(previous_close)
        if pd.isna(previous_close_timestamp):
            self._record_rejection(
                ticker,
                "invalid_data",
                "previous close timestamp is missing",
                warning=True,
            )
            return None

        freshness_rejection = self._price_timestamp_rejection_reason(
            current_price_timestamp,
            previous_close_timestamp,
            expected_trading_date=self._scan_date,
        )
        if freshness_rejection:
            self._record_rejection(
                ticker,
                "invalid_data",
                freshness_rejection,
                warning=True,
            )
            return None

        # Gap percent measures how far the latest extended-hours/current price
        # has moved from the prior day's official regular-session close.
        gap_percent = ((current_price - previous_close) / previous_close) * 100

        ten_bar_avg_volume, relative_volume = self._calculate_relative_volume(ticker, bars)

        self.logger.debug(
            "Gap calculation | ticker=%s | previous_close=%.4f | "
            "previous_close_timestamp=%s | current_price=%.4f | "
            "current_price_timestamp=%s | gap_percent=%.2f",
            ticker,
            previous_close,
            previous_close_timestamp,
            current_price,
            current_price_timestamp,
            gap_percent,
        )

        if (
            self.scanner_config.use_candidate_pool_qualification_rule
            and abs(gap_percent)
            < self.scanner_config.candidate_pool_secondary_gap_percent
        ):
            self._record_rejection(
                ticker,
                "gap_below_one",
                (
                    "gap below 1.0 "
                    f"(abs_gap={abs(gap_percent):.2f}%)"
                ),
            )
            return None

        if (
            self.scanner_config.use_candidate_pool_qualification_rule
            and abs(gap_percent)
            < self.scanner_config.candidate_pool_primary_gap_percent
            and relative_volume
            < self.scanner_config.candidate_pool_min_relative_volume
        ):
            self._record_rejection(
                ticker,
                "mid_gap_low_rvol",
                (
                    "gap between 1.0 and 1.99 but RVOL below 1.2 "
                    f"(abs_gap={abs(gap_percent):.2f}%, "
                    f"RVOL={relative_volume:.2f})"
                ),
            )
            return None

        if (
            self.scanner_config.enforce_gap_filter
            and abs(gap_percent) < self.scanner_config.min_abs_gap_percent
        ):
            self.logger.info("Skipping %s: gap %.2f%% below threshold.", ticker, gap_percent)
            return None

        if (
            self.scanner_config.enforce_relative_volume_filter
            and relative_volume < self.scanner_config.min_relative_volume
        ):
            self.logger.info("Skipping %s: RVOL %.2f below threshold.", ticker, relative_volume)
            return None

        return {
            "current_price": current_price,
            "previous_close": previous_close,
            "gap_percent": gap_percent,
            "latest_volume": latest_volume,
            "ten_bar_avg_volume": ten_bar_avg_volume,
            "relative_volume": relative_volume,
            "current_price_timestamp": current_price_timestamp,
            "previous_close_timestamp": previous_close_timestamp,
        }

    def _price_timestamp_rejection_reason(
        self,
        current_timestamp: object,
        previous_close_timestamp: object,
        *,
        expected_trading_date: date,
    ) -> str:
        """Return a clear rejection reason for stale stock price inputs.

        The current price must come from today's Eastern trading date. The
        previous close may legitimately be several calendar days earlier over
        a weekend or one-day exchange holiday, so it is validated as a recent
        prior session instead of assuming that it must be calendar yesterday.
        """
        current_et = self._as_market_timestamp(current_timestamp)
        previous_et = self._as_market_timestamp(previous_close_timestamp)
        if current_et is None:
            return "STALE_CURRENT_PRICE: current price timestamp is invalid"
        if current_et.date() != expected_trading_date:
            return (
                "STALE_CURRENT_PRICE: current price timestamp "
                f"{current_et.isoformat()} is not trading date "
                f"{expected_trading_date.isoformat()}"
            )
        if previous_et is None:
            return "STALE_PREVIOUS_CLOSE: previous close timestamp is invalid"
        if previous_et.date() >= expected_trading_date:
            return (
                "STALE_PREVIOUS_CLOSE: previous close is not from a prior "
                "regular session"
            )

        calendar_age = (expected_trading_date - previous_et.date()).days
        if calendar_age > 4:
            return (
                "STALE_PREVIOUS_CLOSE: most recent RTH close is "
                f"{calendar_age} calendar days old"
            )
        return ""

    def _as_market_timestamp(self, value: object) -> pd.Timestamp | None:
        """Normalize one data timestamp to America/New_York for freshness checks."""
        if value is None or pd.isna(value):
            return None
        timestamp = pd.Timestamp(value)
        market_timezone = ZoneInfo(self.scanner_config.market_timezone)
        if timestamp.tzinfo is None:
            return timestamp.tz_localize(market_timezone)
        return timestamp.tz_convert(market_timezone)

    def _record_rejection(
        self,
        ticker: str,
        category: str,
        reason: str,
        *,
        warning: bool = False,
    ) -> None:
        """Log one rejection and increment its summary category."""
        if category == "gap_below_one":
            self.statistics.rejected_gap_below_one += 1
        elif category == "mid_gap_low_rvol":
            self.statistics.rejected_mid_gap_low_rvol += 1
        elif category == "price_below_minimum":
            self.statistics.rejected_price_below_minimum += 1
        elif category == "invalid_data":
            self.statistics.rejected_invalid_data += 1
        else:
            self.statistics.rejected_other += 1

        message = f"Skipping {ticker}: {reason}."
        if warning:
            self.logger.warning(message)
        else:
            self.logger.info(message)

    @staticmethod
    def _as_datetime(value: object) -> datetime | None:
        """Convert a validated pandas timestamp for CSV-friendly storage."""
        if value is None or pd.isna(value):
            return None
        return pd.Timestamp(value).to_pydatetime()

    @staticmethod
    def _data_quality_status(metrics: dict[str, object]) -> tuple[str, str]:
        """Flag suspicious but usable prices without rejecting large gaps."""
        notes: list[str] = []
        gap_percent = metrics.get("gap_percent")
        current_price = metrics.get("current_price")
        previous_close = metrics.get("previous_close")
        current_timestamp = metrics.get("current_price_timestamp")
        previous_timestamp = metrics.get("previous_close_timestamp")

        if gap_percent is not None and abs(float(gap_percent)) >= 15.0:
            notes.append("Large gap; verify manually.")
        if current_price is None or pd.isna(current_price) or float(current_price) <= 0:
            notes.append("Invalid current price.")
        if previous_close is None or pd.isna(previous_close) or float(previous_close) <= 0:
            notes.append("Invalid previous close.")
        if current_timestamp is None or pd.isna(current_timestamp):
            notes.append("Current price timestamp missing.")
        if previous_timestamp is None or pd.isna(previous_timestamp):
            notes.append("Previous close timestamp missing.")

        return ("WARNING", " ".join(notes)) if notes else ("OK", "")

    def _calculate_relative_volume(self, ticker: str, bars: pd.DataFrame) -> tuple[float, float]:
        """Calculate RVOL when enough bars exist, otherwise return a neutral zero.

        Premarket volume can be thin or uneven. A missing/low RVOL should reduce
        the score, but it should not remove a valid gap candidate from the
        morning candidate pool or final watchlist.
        """
        needed_bars = self.scanner_config.volume_average_bars + 1
        if len(bars) < needed_bars:
            self.logger.info(
                "%s: RVOL unavailable because only %s bars were returned; keeping candidate.",
                ticker,
                len(bars),
            )
            return 0.0, 0.0

        # Exclude the latest bar from its own comparison baseline. The preceding
        # ten bars describe normal recent volume for this stock and time period.
        previous_volume_bars = bars.iloc[-needed_bars:-1]["volume"]
        if len(previous_volume_bars) < self.scanner_config.volume_average_bars:
            self.logger.info("%s: not enough previous volume bars for RVOL.", ticker)
            return 0.0, 0.0

        ten_bar_avg_volume = float(previous_volume_bars.mean())
        if pd.isna(ten_bar_avg_volume) or ten_bar_avg_volume <= 0:
            self.logger.info("%s: invalid 10-bar average volume for RVOL.", ticker)
            return 0.0, 0.0

        # Relative volume (RVOL) compares the latest five-minute volume with the
        # average of the previous ten bars. Values above 1 mean activity is higher
        # than the recent baseline; 1.5 means the latest bar has 1.5x that volume.
        latest_volume = float(bars.iloc[-1]["volume"])
        if pd.isna(latest_volume) or latest_volume < 0:
            return ten_bar_avg_volume, 0.0

        return ten_bar_avg_volume, latest_volume / ten_bar_avg_volume

    def _score_candidate(
        self,
        gap_percent: float,
        relative_volume: float,
        current_price: float,
        market_filter_passed: bool,
    ) -> float:
        """Combine gap, RVOL, price quality, and market context into 0-100."""
        # Larger gaps and stronger relative volume earn progressively more of
        # their available points, capped at the strategy's preferred levels.
        gap_score = self._scaled_score(
            value=abs(gap_percent),
            minimum=self.scanner_config.gap_score_min_percent,
            maximum=5.0,
            max_points=30.0,
            min_points=15.0,
        )
        volume_score = self._scaled_score(
            value=relative_volume,
            minimum=self.scanner_config.relative_volume_score_min,
            maximum=4.0,
            max_points=35.0,
            min_points=20.0,
        )
        price_score = self._price_liquidity_score(current_price)

        if self.scanner_config.use_market_filter:
            market_score = 20.0 if market_filter_passed else 0.0
        else:
            # Disabling an optional filter must not lower every candidate's score.
            market_score = 20.0

        # The four components are designed to total at most 100 points.
        return round(min(100.0, gap_score + volume_score + price_score + market_score), 2)

    @staticmethod
    def _scaled_score(
        value: float,
        minimum: float,
        maximum: float,
        max_points: float,
        min_points: float,
    ) -> float:
        """Linearly award points between a qualifying minimum and full-credit value."""
        if value <= minimum:
            return min_points if value >= minimum else 0.0
        if value >= maximum:
            return max_points
        scaled = (value - minimum) / (maximum - minimum)
        return min_points + scaled * (max_points - min_points)

    @staticmethod
    def _price_liquidity_score(current_price: float) -> float:
        """Prefer the $20-$150 range while retaining points for valid outliers."""
        if current_price < 10:
            return 0.0
        if 20 <= current_price <= 150:
            return 15.0
        if current_price < 20:
            return 7.5 + ((current_price - 10) / 10) * 7.5
        if current_price <= 300:
            return max(5.0, 15.0 - ((current_price - 150) / 150) * 10)
        return 5.0


def candidates_to_dataframe(candidates: list[ScannerCandidate]) -> pd.DataFrame:
    """Convert candidates to a stable CSV-shaped DataFrame, even when empty."""
    return pd.DataFrame(
        [candidate.as_dict() for candidate in candidates],
        columns=CANDIDATE_CSV_COLUMNS,
    )


def save_candidates_to_csv(
    candidates: list[ScannerCandidate],
    output_dir: Path,
    market_timezone: str,
    scan_time: datetime | None = None,
    *,
    use_daily_output_folders: bool = True,
    daily_output_folder_prefix: str = "data",
) -> Path:
    """Save one scan to a date-and-time-stamped CSV and return its path.

    Explicit columns from ``candidates_to_dataframe`` ensure that a scan with no
    matches still leaves a readable header-only audit file. Future trade logging
    should use a separate file or service because scanner output is not a fill log.
    """
    market_tz = ZoneInfo(market_timezone)
    timestamp = scan_time or datetime.now(market_tz)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=market_tz)
    else:
        timestamp = timestamp.astimezone(market_tz)

    output_dir = dated_output_dir(
        output_dir,
        timestamp,
        use_daily_output_folders=use_daily_output_folders,
        daily_output_folder_prefix=daily_output_folder_prefix,
    )
    stamp = timestamp.strftime("%Y%m%d_%H%M")
    csv_path = output_dir / f"scanner_results_{stamp}.csv"
    candidates_to_dataframe(candidates).to_csv(csv_path, index=False)
    return csv_path


def format_candidates_table(
    candidates: list[ScannerCandidate],
    market_filter_enabled: bool,
) -> str:
    """Format ranked candidates as an aligned terminal table."""
    headers = ["Rank", "Ticker", "Direction", "Price", "Gap %", "RVOL", "Score", "Market Filter"]
    rows = []

    for candidate in candidates:
        market_filter_value = (
            "PASS"
            if market_filter_enabled and candidate.market_filter_passed
            else "IGNORED"
            if not market_filter_enabled
            else "FAIL"
        )
        rows.append(
            [
                str(candidate.watchlist_rank),
                candidate.ticker,
                candidate.direction,
                f"{candidate.current_price:.2f}",
                f"{candidate.gap_percent:.2f}",
                f"{candidate.relative_volume:.2f}",
                f"{candidate.scanner_score:.0f}",
                market_filter_value,
            ]
        )

    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    def render_row(values: list[str]) -> str:
        """Pad one table row to the calculated column widths."""
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(values))

    separator = "-+-".join("-" * width for width in widths)
    return "\n".join([render_row(headers), separator, *(render_row(row) for row in rows)])
