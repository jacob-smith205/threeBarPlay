"""Interactive Brokers connection and historical-bar data access.

This module keeps IBKR-specific details out of the scanner. It intentionally
uses extended-hours bars for the current price but an independent RTH-only
request for the prior close, because premarket or after-hours trades are not the
official close used to measure a morning gap.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, time
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import IBKRConfig, ScannerConfig


@dataclass(frozen=True, slots=True)
class PreviousCloseResult:
    """Official prior-session close and the exact IBKR bar that supplied it."""

    ticker: str
    previous_close: float
    timestamp: pd.Timestamp


@dataclass(frozen=True, slots=True)
class ContractMetadata:
    """IBKR identifiers from the qualified stock contract used for requests."""

    con_id: int | None
    local_symbol: str
    primary_exchange: str


@dataclass(frozen=True, slots=True)
class IBKRAccountSnapshot:
    """Fresh account values used for one broker-execution sizing decision."""

    account: str
    net_liquidation: float
    available_funds: float | None
    buying_power: float | None
    excess_liquidity: float | None
    init_margin_requirement: float | None
    maintenance_margin_requirement: float | None
    timestamp: pd.Timestamp


class IBDataManager:
    """Own the IBKR connection, contract lookup, and bar normalization."""

    def __init__(
        self,
        ibkr_config: IBKRConfig,
        scanner_config: ScannerConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        """Store configuration; the network connection is opened by ``connect``."""
        self.ibkr_config = ibkr_config
        self.scanner_config = scanner_config
        self.logger = logger or logging.getLogger(__name__)
        self.ib: Any | None = None
        self._ib_async: tuple[Any, Any, Any] | None = None
        self._qualified_contracts: dict[str, Any] = {}
        self.futures_contract_health: Any | None = None

    def _load_ib_async(self) -> tuple[Any, Any, Any]:
        """Import ib_async on first use and provide a clearer install error."""
        if self._ib_async is not None:
            return self._ib_async

        try:
            from ib_async import IB, Stock, util
        except ImportError as exc:
            raise RuntimeError(
                "ib_async is not installed. Install it with: pip install ib_async"
            ) from exc

        self._ib_async = (IB, Stock, util)
        return self._ib_async

    async def connect(self) -> None:
        """Open the configured TWS or IB Gateway API connection."""
        IB, _, _ = self._load_ib_async()
        self.ib = IB()

        try:
            await self.ib.connectAsync(
                host=self.ibkr_config.host,
                port=self.ibkr_config.port,
                clientId=self.ibkr_config.client_id,
                timeout=self.ibkr_config.timeout_seconds,
                readonly=self.ibkr_config.readonly,
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not connect to IBKR at "
                f"{self.ibkr_config.host}:{self.ibkr_config.port} "
                f"with client_id={self.ibkr_config.client_id}. "
                "Confirm TWS or IB Gateway is running and API access is enabled."
            ) from exc

        if not self.ib.isConnected():
            raise RuntimeError("IBKR connection attempt finished but isConnected() is false.")

        self.logger.info(
            "Connected to IBKR at %s:%s with client_id=%s",
            self.ibkr_config.host,
            self.ibkr_config.port,
            self.ibkr_config.client_id,
        )

    def disconnect(self) -> None:
        """Close the API session when a manual or scheduled scan finishes."""
        if self.ib is not None and self.ib.isConnected():
            self.ib.disconnect()
            self.logger.info("Disconnected from IBKR.")

    async def get_stock_bars(
        self,
        ticker: str,
        *,
        use_rth: bool | None = None,
        duration: str | None = None,
        bar_size: str | None = None,
    ) -> pd.DataFrame:
        """Request and normalize historical bars for one stock.

        The default ``use_rth`` comes from ``ScannerConfig`` and is False so the
        latest price and volume can reflect premarket activity. Callers that
        need an official session close explicitly pass ``use_rth=True``.
        """
        if self.ib is None or not self.ib.isConnected():
            raise RuntimeError("IBKR is not connected.")

        _, Stock, util = self._load_ib_async()
        symbol = ticker.strip().upper()

        qualified_contract = await self._qualify_stock_contract(symbol, Stock)
        if qualified_contract is None:
            return pd.DataFrame()

        resolved_use_rth = self.scanner_config.use_rth if use_rth is None else use_rth
        resolved_duration = duration or self.scanner_config.historical_duration

        # useRTH=False includes premarket/after-hours bars; useRTH=True limits the
        # response to the exchange's regular session. Both paths use trade bars.
        bars = await self.ib.reqHistoricalDataAsync(
            qualified_contract,
            endDateTime="",
            durationStr=resolved_duration,
            barSizeSetting=bar_size or self.scanner_config.bar_size,
            whatToShow=self.scanner_config.what_to_show,
            useRTH=resolved_use_rth,
            formatDate=1,
            keepUpToDate=False,
            chartOptions=[],
        )

        if not bars:
            return pd.DataFrame()

        return self._normalize_bars_dataframe(util.df(bars))

    async def get_contract_bars(
        self,
        contract: Any,
        *,
        duration: str,
        bar_size: str,
        use_rth: bool = False,
    ) -> pd.DataFrame:
        """Request normalized historical bars for a qualified IBKR contract.

        Futures monitoring uses this for already-qualified ``Future`` contracts.
        It intentionally remains generic so later modules can reuse it without
        adding execution-specific behavior.
        """
        if self.ib is None or not self.ib.isConnected():
            raise RuntimeError("IBKR is not connected.")
        if contract is None:
            raise ValueError("IBKR contract is missing")

        health = (
            self.futures_contract_health
            if getattr(contract, "secType", "") == "FUT" else None
        )
        if health is not None and not health.permits_bars(contract):
            return pd.DataFrame()
        error_event = getattr(self.ib, "errorEvent", None)

        def on_error(req_id: int, code: int, message: str, affected: Any) -> None:
            if code == 200 and affected is contract:
                health.historical_status(contract, "CONTRACT_ERROR_200")

        _, _, util = self._load_ib_async()
        if health is not None and error_event is not None:
            error_event.connect(on_error)
        try:
            bars = await self.ib.reqHistoricalDataAsync(
                contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow=self.scanner_config.what_to_show,
                useRTH=use_rth,
                formatDate=1,
                keepUpToDate=False,
                chartOptions=[],
            )
        except Exception as exc:
            if health is None or getattr(exc, "code", None) != 200:
                raise
            health.historical_status(contract, "CONTRACT_ERROR_200")
            return pd.DataFrame()
        finally:
            if health is not None and error_event is not None:
                error_event.disconnect(on_error)

        if not bars:
            if health is not None:
                health.historical_status(contract, "MARKET_DATA_UNAVAILABLE")
            return pd.DataFrame()
        if health is not None:
            health.historical_status(contract, "READY")
        return self._normalize_bars_dataframe(util.df(bars))

    async def _qualify_stock_contract(self, symbol: str, Stock: Any) -> Any | None:
        """Resolve an IBKR stock contract before requesting historical data.

        Some tickers are ambiguous or unavailable to IBKR. When qualification
        fails, returning ``None`` lets callers skip the ticker without ever
        passing an invalid contract into ``reqHistoricalDataAsync``.
        """
        cached_contract = self._qualified_contracts.get(symbol)
        if cached_contract is not None:
            return cached_contract

        contract = self._build_stock_contract(symbol, Stock)

        try:
            qualified_contracts = await self.ib.qualifyContractsAsync(contract)
        except Exception:
            self.logger.warning("Skipping %s: unable to qualify IBKR contract.", symbol)
            return None

        qualified_contract = next(
            (candidate for candidate in (qualified_contracts or []) if candidate is not None),
            None,
        )
        if qualified_contract is None:
            self.logger.warning("Skipping %s: unable to qualify IBKR contract.", symbol)
            return None

        self._qualified_contracts[symbol] = qualified_contract
        return qualified_contract

    def get_contract_metadata(self, ticker: str) -> ContractMetadata:
        """Return identifiers for a contract already qualified by a bar request."""
        symbol = ticker.strip().upper()
        contract = self._qualified_contracts.get(symbol)
        if contract is None:
            return ContractMetadata(None, symbol, "")

        raw_con_id = getattr(contract, "conId", None)
        con_id = int(raw_con_id) if raw_con_id not in (None, 0, "") else None
        local_symbol = str(getattr(contract, "localSymbol", "") or symbol)
        primary_exchange = str(getattr(contract, "primaryExchange", "") or "")
        return ContractMetadata(con_id, local_symbol, primary_exchange)

    async def get_account_summary_value(self, tag: str) -> float | None:
        """Return a numeric IBKR account-summary value such as NetLiquidation.

        Paper trade planning uses NetLiquidation for account-percent risk sizing.
        BuyingPower may be requested separately as a position-feasibility cap,
        but it is never used as the capital base for percentage risk. If IBKR
        returns no usable value, the caller can continue with other safeguards.
        """
        if self.ib is None or not self.ib.isConnected():
            raise RuntimeError("IBKR is not connected.")

        requested_tag = tag.strip()
        if not requested_tag:
            raise ValueError("account summary tag is missing")

        try:
            account_values = await self.ib.accountSummaryAsync()
        except Exception as exc:
            self.logger.warning(
                "Could not retrieve IBKR account summary for %s: %s",
                requested_tag,
                exc,
            )
            return None

        numeric_values: list[tuple[str, float]] = []
        for account_value in account_values or []:
            if str(getattr(account_value, "tag", "")).strip() != requested_tag:
                continue

            raw_value = str(getattr(account_value, "value", "")).replace(",", "")
            numeric_value = pd.to_numeric(raw_value, errors="coerce")
            if pd.isna(numeric_value):
                continue

            currency = str(getattr(account_value, "currency", "") or "")
            numeric_values.append((currency, float(numeric_value)))

        if not numeric_values:
            return None

        # NetLiquidation is often reported in USD for US equity accounts. Prefer
        # USD when present, otherwise return the first numeric value IBKR sent.
        for currency, numeric_value in numeric_values:
            if currency.upper() == "USD":
                return numeric_value
        return numeric_values[0][1]

    async def get_account_snapshot(
        self,
        expected_account: str | None = None,
    ) -> IBKRAccountSnapshot | None:
        """Fetch uncached execution account values and fail closed if ambiguous.

        Execution callers invoke this immediately before every new MES/M2K ORB
        sizing decision. Unlike research planning, this method never substitutes
        a fallback account size when NetLiquidation is unavailable.
        """
        if self.ib is None or not self.ib.isConnected():
            raise RuntimeError("IBKR is not connected.")

        expected = str(expected_account or "").strip()
        try:
            managed_accounts = [
                str(account).strip()
                for account in (self.ib.managedAccounts() or [])
                if str(account).strip()
            ]
        except Exception as exc:
            self.logger.warning("Could not retrieve IBKR managed accounts: %s", exc)
            return None

        if expected:
            if expected not in managed_accounts:
                self.logger.error("ACCOUNT_MISMATCH_ORDER_PLACEMENT_DISABLED")
                return None
            account = expected
        elif len(managed_accounts) == 1:
            account = managed_accounts[0]
        else:
            self.logger.error(
                "Account value unavailable: expected account is not configured "
                "and the connected account is ambiguous."
            )
            return None

        try:
            # ib_async caches accountSummaryAsync after its first request. Clear
            # that cache so every execution candidate uses a fresh broker value.
            wrapper = getattr(self.ib, "wrapper", None)
            cached_summary = getattr(wrapper, "acctSummary", None)
            if hasattr(cached_summary, "clear"):
                cached_summary.clear()
            try:
                account_values = await self.ib.accountSummaryAsync(account=account)
            except TypeError:
                account_values = await self.ib.accountSummaryAsync()
        except Exception as exc:
            self.logger.warning("Could not refresh IBKR account values: %s", exc)
            return None

        values: dict[str, float] = {}
        for item in account_values or []:
            item_account = str(getattr(item, "account", "") or "").strip()
            if item_account and item_account != account:
                continue
            tag = str(getattr(item, "tag", "") or "").strip()
            currency = str(getattr(item, "currency", "") or "").strip().upper()
            if currency not in {"", "USD", "BASE"}:
                continue
            raw_value = str(getattr(item, "value", "") or "").replace(",", "")
            numeric = pd.to_numeric(raw_value, errors="coerce")
            if tag and not pd.isna(numeric):
                values[tag] = float(numeric)

        net_liquidation = values.get("NetLiquidation")
        if net_liquidation is None or net_liquidation <= 0:
            self.logger.warning(
                "IBKR NetLiquidation was missing, non-numeric, or non-positive; "
                "broker execution sizing is disabled for this candidate."
            )
            return None

        timestamp = pd.Timestamp.now(
            tz=ZoneInfo(self.scanner_config.market_timezone)
        )
        return IBKRAccountSnapshot(
            account=account,
            net_liquidation=net_liquidation,
            available_funds=self._positive_or_none(values.get("AvailableFunds")),
            buying_power=self._positive_or_none(values.get("BuyingPower")),
            excess_liquidity=self._positive_or_none(values.get("ExcessLiquidity")),
            init_margin_requirement=self._positive_or_none(
                values.get("InitMarginReq")
            ),
            maintenance_margin_requirement=self._positive_or_none(
                values.get("MaintMarginReq")
            ),
            timestamp=timestamp,
        )

    @staticmethod
    def _positive_or_none(value: float | None) -> float | None:
        """Normalize unavailable or negative account-summary values to None."""
        if value is None or pd.isna(value) or value < 0:
            return None
        return float(value)

    def _build_stock_contract(self, symbol: str, Stock: Any) -> Any:
        """Create a SMART/USD stock contract, with optional primaryExchange."""
        primary_exchange = self.scanner_config.primary_exchange_by_ticker.get(symbol)
        if primary_exchange:
            self.logger.debug(
                "Using primaryExchange=%s for %s contract qualification.",
                primary_exchange,
                symbol,
            )
            contract = Stock(symbol, "SMART", "USD")
            contract.primaryExchange = primary_exchange
            return contract

        # SMART lets IBKR route the US stock contract across supported exchanges.
        return Stock(symbol, "SMART", "USD")

    async def get_previous_regular_close(
        self,
        ticker: str,
        current_timestamp: pd.Timestamp,
    ) -> PreviousCloseResult:
        """Fetch RTH-only bars and return the prior trading day's final close.

        This separate request prevents an extended-hours trade from being used
        as ``previous_close`` and distorting the gap calculation.
        """
        rth_bars = await self.get_stock_bars(
            ticker,
            use_rth=True,
            duration=self.scanner_config.previous_close_duration,
        )
        return self.find_previous_regular_close(ticker, rth_bars, current_timestamp)

    def find_previous_regular_close(
        self,
        ticker: str,
        rth_bars: pd.DataFrame,
        current_timestamp: pd.Timestamp,
    ) -> PreviousCloseResult:
        """Locate the final RTH bar before the current bar's trading date."""
        symbol = ticker.strip().upper()
        if rth_bars.empty:
            raise ValueError("no regular-hours historical bars were returned")

        if current_timestamp is None or pd.isna(current_timestamp):
            raise ValueError("current price timestamp is missing")

        market_tz = ZoneInfo(self.scanner_config.market_timezone)
        reference_timestamp = pd.Timestamp(current_timestamp)
        if reference_timestamp.tzinfo is None:
            reference_timestamp = reference_timestamp.tz_localize(market_tz)
        else:
            reference_timestamp = reference_timestamp.tz_convert(market_tz)

        regular_bars = self._isolate_regular_session_bars(rth_bars)
        if regular_bars.empty:
            raise ValueError("regular-hours request did not contain usable RTH bars")

        reference_date = reference_timestamp.date()
        # Excluding the current date is important during the regular session:
        # today's partial bars must never replace yesterday's official close.
        prior_regular_bars = regular_bars[regular_bars["date"].dt.date < reference_date]
        if prior_regular_bars.empty:
            raise ValueError(
                f"no regular-session bars found before current bar date {reference_date}"
            )

        prior_trading_date = prior_regular_bars["date"].dt.date.max()
        previous_day_bars = prior_regular_bars[
            prior_regular_bars["date"].dt.date == prior_trading_date
        ]
        if previous_day_bars.empty:
            raise ValueError(f"no RTH bars found for prior trading date {prior_trading_date}")

        # Bars are normalized in timestamp order, so the last RTH bar is the
        # final five-minute close for the prior trading day.
        close_bar = previous_day_bars.iloc[-1]
        previous_close = float(close_bar["close"])
        if pd.isna(previous_close) or previous_close <= 0:
            raise ValueError(
                f"invalid previous close {previous_close!r} on {prior_trading_date}"
            )

        return PreviousCloseResult(
            ticker=symbol,
            previous_close=previous_close,
            timestamp=pd.Timestamp(close_bar["date"]),
        )

    def _isolate_regular_session_bars(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Defensively keep only 9:30 AM-4:00 PM bars from an RTH response."""
        rth_start = time.fromisoformat(self.scanner_config.rth_start)
        rth_end = time.fromisoformat(self.scanner_config.rth_end)
        regular_session_mask = bars["date"].dt.time.map(
            lambda bar_time: rth_start <= bar_time <= rth_end
        )
        return bars[regular_session_mask].copy()

    def filter_completed_current_session_bars(
        self,
        bars: pd.DataFrame,
        as_of: datetime | pd.Timestamp,
    ) -> pd.DataFrame:
        """Return today's completed regular-session bars as of an Eastern time.

        Setup monitoring requests extended-hours data because IBKR can return a
        more complete recent window that way. This helper then removes every
        premarket, after-hours, prior-day, and still-forming five-minute candle.
        IBKR timestamps five-minute historical bars by their start time, so a
        9:40 bar is complete at 9:45.
        """
        if bars is None or bars.empty:
            return pd.DataFrame()

        normalized_bars = self._normalize_bars_dataframe(bars)
        if normalized_bars.empty:
            return normalized_bars

        market_tz = ZoneInfo(self.scanner_config.market_timezone)
        reference_timestamp = pd.Timestamp(as_of)
        if pd.isna(reference_timestamp):
            raise ValueError("setup-monitor reference time is missing")
        if reference_timestamp.tzinfo is None:
            reference_timestamp = reference_timestamp.tz_localize(market_tz)
        else:
            reference_timestamp = reference_timestamp.tz_convert(market_tz)

        session_date = reference_timestamp.date()
        rth_start = time.fromisoformat(self.scanner_config.rth_start)
        rth_end = time.fromisoformat(self.scanner_config.rth_end)
        bar_duration = pd.Timedelta(
            minutes=self.scanner_config.setup_bar_duration_minutes
        )

        timestamps = normalized_bars["date"]
        session_mask = (
            (timestamps.dt.date == session_date)
            & timestamps.dt.time.map(lambda bar_time: rth_start <= bar_time < rth_end)
            & ((timestamps + bar_duration) <= reference_timestamp)
        )
        return normalized_bars[session_mask].copy().reset_index(drop=True)

    def filter_completed_futures_morning_bars(
        self,
        bars: pd.DataFrame,
        as_of: datetime | pd.Timestamp,
    ) -> pd.DataFrame:
        """Return completed futures bars inside the U.S. morning window.

        Equity-index futures trade nearly around the clock, but this strategy
        deliberately evaluates only the regular U.S. cash-market style morning
        window from the configured start time through noon.
        """
        if bars is None or bars.empty:
            return pd.DataFrame()

        normalized_bars = self._normalize_bars_dataframe(bars)
        if normalized_bars.empty:
            return normalized_bars

        market_tz = ZoneInfo(self.scanner_config.market_timezone)
        reference_timestamp = pd.Timestamp(as_of)
        if pd.isna(reference_timestamp):
            raise ValueError("futures-monitor reference time is missing")
        if reference_timestamp.tzinfo is None:
            reference_timestamp = reference_timestamp.tz_localize(market_tz)
        else:
            reference_timestamp = reference_timestamp.tz_convert(market_tz)

        session_date = reference_timestamp.date()
        window_start = time.fromisoformat(
            self.scanner_config.futures_monitor_start_time
        )
        window_end = time.fromisoformat(self.scanner_config.futures_monitor_end_time)
        bar_duration = pd.Timedelta(
            minutes=self.scanner_config.setup_bar_duration_minutes
        )

        timestamps = normalized_bars["date"]
        session_mask = (
            (timestamps.dt.date == session_date)
            & timestamps.dt.time.map(
                lambda bar_time: window_start <= bar_time < window_end
            )
            & ((timestamps + bar_duration) <= reference_timestamp)
        )
        return normalized_bars[session_mask].copy().reset_index(drop=True)

    def _normalize_bars_dataframe(self, bars_df: pd.DataFrame) -> pd.DataFrame:
        """Return sorted, Eastern-time bars with numeric prices and volume."""
        if bars_df is None or bars_df.empty:
            return pd.DataFrame()

        required_columns = {"date", "open", "high", "low", "close", "volume"}
        missing_columns = required_columns.difference(bars_df.columns)
        if missing_columns:
            self.logger.warning("Historical data missing columns: %s", sorted(missing_columns))
            return pd.DataFrame()

        df = bars_df.copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        # Comparing sessions by date and clock time is reliable only after every
        # timestamp is represented in the same market timezone.
        market_tz = ZoneInfo(self.scanner_config.market_timezone)
        if df["date"].dt.tz is None:
            df["date"] = df["date"].dt.tz_localize(
                market_tz,
                ambiguous="NaT",
                nonexistent="shift_forward",
            )
        else:
            df["date"] = df["date"].dt.tz_convert(market_tz)

        numeric_columns = ["open", "high", "low", "close", "volume"]
        for column in numeric_columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        df = df.dropna(subset=["date", "close", "volume"])
        df = df.sort_values("date").reset_index(drop=True)
        return df
