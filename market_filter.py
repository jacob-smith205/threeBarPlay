"""Optional broad-market confirmation using SPY and QQQ versus VWAP.

SPY represents the broad S&P 500 market and QQQ emphasizes large technology and
growth stocks. Requiring both to agree with a candidate's direction avoids
favoring a long or short idea while the major indexes are moving the other way.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig
from data_manager import IBDataManager


@dataclass(frozen=True, slots=True)
class IndexVwapState:
    """Latest price and today's volume-weighted average price for one ETF."""

    ticker: str
    current_price: float
    vwap: float


@dataclass(frozen=True, slots=True)
class MarketFilterContext:
    """SPY and QQQ snapshots shared by every candidate in one scan."""

    spy: IndexVwapState
    qqq: IndexVwapState


class MarketFilter:
    """Build and evaluate optional SPY/QQQ trend confirmation."""

    def __init__(
        self,
        data_manager: IBDataManager,
        scanner_config: ScannerConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        """Receive the shared data connection and scanner configuration."""
        self.data_manager = data_manager
        self.scanner_config = scanner_config
        self.logger = logger or logging.getLogger(__name__)

    async def build_context(self) -> MarketFilterContext | None:
        """Fetch SPY and QQQ once, then reuse their VWAP state for all stocks."""
        states: dict[str, IndexVwapState] = {}

        # Both indexes must be available; partial confirmation could give a
        # misleading market signal.
        for ticker in ("SPY", "QQQ"):
            try:
                bars = await self.data_manager.get_stock_bars(ticker)
                state = self._build_index_state(ticker, bars)
            except Exception:
                self.logger.exception("Failed to build market filter state for %s.", ticker)
                return None

            if state is None:
                return None
            states[ticker] = state

        return MarketFilterContext(spy=states["SPY"], qqq=states["QQQ"])

    def passes(self, direction: str, context: MarketFilterContext | None) -> bool:
        """Return whether both indexes align with the candidate direction.

        Long candidates require both ETFs above VWAP; short candidates require
        both below VWAP. When the filter is disabled, the scanner never calls
        this method and does not penalize the candidate.
        """
        if context is None:
            return False

        direction = direction.upper()
        if direction == "LONG":
            return (
                context.spy.current_price > context.spy.vwap
                and context.qqq.current_price > context.qqq.vwap
            )
        if direction == "SHORT":
            return (
                context.spy.current_price < context.spy.vwap
                and context.qqq.current_price < context.qqq.vwap
            )

        return False

    def _build_index_state(self, ticker: str, bars: pd.DataFrame) -> IndexVwapState | None:
        """Calculate today's VWAP and latest price for SPY or QQQ."""
        if bars.empty:
            self.logger.warning("No historical data returned for market filter ticker %s.", ticker)
            return None

        today = datetime.now(ZoneInfo(self.scanner_config.market_timezone)).date()
        today_bars = bars[bars["date"].dt.date == today].copy()
        if today_bars.empty:
            self.logger.warning("No current-day intraday bars available for %s.", ticker)
            return None

        volume_sum = float(today_bars["volume"].sum())
        if volume_sum <= 0:
            self.logger.warning("Cannot calculate VWAP for %s because volume is zero.", ticker)
            return None

        # VWAP weights each bar's close by its volume, so high-volume trading
        # contributes more than quiet bars to the market's average price.
        vwap = float((today_bars["close"] * today_bars["volume"]).sum() / volume_sum)
        current_price = float(today_bars.iloc[-1]["close"])

        return IndexVwapState(
            ticker=ticker,
            current_price=current_price,
            vwap=vwap,
        )
