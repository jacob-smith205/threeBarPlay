"""Select one broker-defined, dated futures contract per Eastern session."""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from datetime import date, datetime
from time import monotonic
from typing import Any
from zoneinfo import ZoneInfo

from config import ScannerConfig
from data_manager import IBDataManager

EASTERN = ZoneInfo("America/New_York")
_QUARTERLY_MONTHS = {"03", "06", "09", "12"}


@dataclass(frozen=True, slots=True)
class QualifiedFuturesContract:
    """Broker-resolved security definition, including executable metadata."""

    symbol: str
    contract: Any
    contract_local_symbol: str
    contract_month: str
    exchange: str
    minimum_tick: float
    expiration_date: date
    last_trade_date: date
    multiplier: float

    @property
    def con_id(self) -> int:
        return int(self.contract.conId)


class FuturesContractManager:
    """Share session selection and a per-symbol failure budget across callers."""

    def __init__(
        self, scanner_config: ScannerConfig, logger: logging.Logger | None = None
    ) -> None:
        self.config = scanner_config
        self.logger = logger or logging.getLogger(__name__)
        self._session: date | None = None
        self._selected: dict[str, QualifiedFuturesContract] = {}
        self._previous: dict[str, QualifiedFuturesContract] = {}
        self._pinned_ids: dict[str, int] = {}
        self._attempts: dict[str, int] = {}
        self._retry_at: dict[str, float] = {}
        self._health: dict[str, str] = {}
        self._lock = asyncio.Lock()

    def _report(self, symbol: str, status: str) -> None:
        if self._health.get(symbol) != status:
            self._health[symbol] = status
            self.logger.log(
                logging.INFO if status == "READY" else logging.WARNING,
                "FUTURES SESSION HEALTH: root_symbol=%s status=%s",
                symbol, status,
            )

    def historical_status(self, contract: Any, status: str) -> None:
        """Invalidate only the active definition that actually received Error 200."""
        symbol = str(getattr(contract, "symbol", "")).upper()
        active = self._selected.get(symbol)
        if active is None or getattr(contract, "conId", None) != active.con_id:
            return
        if status == "CONTRACT_ERROR_200":
            del self._selected[symbol]
            # A single refresh is permitted after the first successful lookup.
            self._attempts[symbol] = max(1, self._attempts.get(symbol, 0))
            self._retry_at[symbol] = monotonic() + 30
            self._report(symbol, status)
        else:
            self._report(symbol, status)

    def permits_bars(self, contract: Any) -> bool:
        active = self._selected.get(str(getattr(contract, "symbol", "")).upper())
        return active is not None and active.con_id == getattr(contract, "conId", None)

    async def qualify(
        self,
        symbol: str,
        data_manager: IBDataManager,
        *,
        as_of: datetime | None = None,
    ) -> QualifiedFuturesContract | None:
        """Use IBKR's dated quarterly chain; skip the entire last-trading day."""
        symbol = str(symbol).strip().upper()
        if symbol not in self.config.futures_exchange_by_symbol:
            self._report(symbol, "MONITORING_DISABLED")
            return None
        ib = data_manager.ib
        if ib is None or not ib.isConnected():
            raise RuntimeError("IBKR is not connected.")
        now = as_of or datetime.now(EASTERN)
        now = now.astimezone(EASTERN) if now.tzinfo else now.replace(tzinfo=EASTERN)
        session = now.date()
        data_manager.futures_contract_health = self
        async with self._lock:
            if self._session is not None and session < self._session:
                return None
            if self._session != session:
                self._previous.update(self._selected)
                self._session = session
                self._selected.clear()
                self._pinned_ids.clear()
                self._attempts.clear()
                self._retry_at.clear()
                self._health.clear()
            active = self._selected.get(symbol)
            if active and min(active.expiration_date, active.last_trade_date) > session:
                return active
            if active:
                self._report(symbol, "CONTRACT_EXPIRED")
            self._selected.pop(symbol, None)
            attempts = self._attempts.get(symbol, 0)
            if attempts >= 2:
                self._report(symbol, "MONITORING_DISABLED")
                return None
            if monotonic() < self._retry_at.get(symbol, 0):
                return None
            self._attempts[symbol] = attempts + 1
            self._retry_at[symbol] = monotonic() + 30
            exchange = self.config.futures_exchange_by_symbol[symbol]
            from ib_async import Future

            try:
                # A root-specific contract-details query resolves the chain
                # without asking IBKR to qualify a guessed or expired month.
                details = await asyncio.wait_for(
                    ib.reqContractDetailsAsync(Future(
                        symbol=symbol, exchange=exchange, currency="USD", tradingClass=symbol,
                    )),
                    timeout=10,
                )
                active = self._select(details, symbol, exchange, session)
            except Exception as exc:
                self.logger.warning("Futures contract lookup failed for %s: %s", symbol, exc)
                active = None
            if active is None or self._pinned_ids.get(symbol, active.con_id) != active.con_id:
                self._report(symbol, "CONTRACT_QUALIFICATION_FAILED")
                self.logger.warning(
                    "FUTURES CONTRACT SELECTION: root_symbol=%s attempt=%s/2 "
                    "qualification_status=FAILED monitoring_enabled=False execution_enabled=False",
                    symbol, attempts + 1,
                )
                if attempts + 1 >= 2:
                    self._report(symbol, "MONITORING_DISABLED")
                return None
            previous = self._previous.get(symbol)
            rolled = previous is not None and previous.con_id != active.con_id
            self._selected[symbol] = active
            self._pinned_ids[symbol] = active.con_id
            self._report(symbol, "READY")
            self.logger.info(
                "FUTURES CONTRACT SELECTION: root_symbol=%s previous_contract=%s "
                "selected_contract=%s conId=%s contract_month=%s expiration_date=%s "
                "minTick=%s multiplier=%s rollover_required=%s "
                "selection_reason=FIRST_QUARTERLY_AFTER_SESSION qualification_status=QUALIFIED "
                "monitoring_enabled=True execution_enabled=%s",
                symbol, previous.contract_local_symbol if previous else None,
                active.contract_local_symbol, active.con_id, active.contract_month,
                active.expiration_date, active.minimum_tick, active.multiplier, rolled,
                self.config.enable_ibkr_paper_order_placement
                and symbol in self.config.broker_execution_allowed_symbols,
            )
            if rolled:
                self.logger.info(
                    "FUTURES CONTRACT ROLLOVER: old=%s new=%s timestamp=%s "
                    "reason=SESSION_SELECTION old_position=REQUIRES_BROKER_RECONCILIATION "
                    "qualification=QUALIFIED",
                    previous.contract_local_symbol, active.contract_local_symbol, now.isoformat(),
                )
            return active

    def _select(
        self, details: list[Any], symbol: str, exchange: str, session: date
    ) -> QualifiedFuturesContract | None:
        candidates: list[tuple[date, date, Any]] = []
        for detail in details or ():
            contract = detail.contract
            expiry = str(contract.lastTradeDateOrContractMonth).split()
            last_day = self._date(expiry[0]) if expiry else None
            expiration = self._date(getattr(detail, "realExpirationDate", "")) or last_day
            last_day = last_day or expiration
            month = str(getattr(detail, "contractMonth", "") or (expiry[0][:6] if expiry else ""))
            if (
                contract.secType != "FUT" or contract.symbol != symbol
                or contract.currency != "USD" or contract.exchange != exchange
                or contract.tradingClass != symbol or not expiration or not last_day
                or min(last_day, expiration) <= session or month[4:6] not in _QUARTERLY_MONTHS
                or not self._within_rollover_horizon(month, session)
                or (self.config.use_configured_futures_contract_month
                    and month != self.config.futures_contract_month)
            ):
                continue
            candidates.append((last_day, expiration, detail))
        if not candidates:
            return None
        nearest = min(candidate[0] for candidate in candidates)
        matches = {
            int(detail.contract.conId): (expiration, detail)
            for last_day, expiration, detail in candidates if last_day == nearest
        }
        if len(matches) != 1:
            return None
        con_id, (expiration, detail) = next(iter(matches.items()))
        contract = detail.contract
        multiplier, tick = float(contract.multiplier), float(detail.minTick)
        if (con_id <= 0 or not contract.localSymbol
                or not (math.isfinite(tick) and tick > 0)
                or not (math.isfinite(multiplier) and multiplier > 0)):
            return None
        return QualifiedFuturesContract(
            symbol, contract, contract.localSymbol, nearest.strftime("%Y%m%d"),
            exchange, tick, expiration, nearest, multiplier,
        )

    @staticmethod
    def _within_rollover_horizon(month: str, session: date) -> bool:
        """Reject a jump past the next quarter if the nearer chain is missing."""
        if len(month) != 6 or not month.isdigit():
            return False
        current_quarter = session.year * 12 + ((session.month + 2) // 3) * 3
        last_allowed = current_quarter + (3 if session.month % 3 == 0 else 0)
        contract_month = int(month[:4]) * 12 + int(month[4:])
        return session.year * 12 + session.month <= contract_month <= last_allowed

    @staticmethod
    def _date(value: Any) -> date | None:
        try:
            return datetime.strptime(str(value), "%Y%m%d").date()
        except ValueError:
            return None
