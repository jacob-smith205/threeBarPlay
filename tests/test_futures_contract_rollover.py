"""Broker-free coverage of session selection and the Error 200 circuit breaker."""

from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from zoneinfo import ZoneInfo

from config import IBKRConfig, ScannerConfig
from data_manager import IBDataManager
from futures_contract_manager import FuturesContractManager
from tests.test_futures_orb_execution import _FakeEvent

ET = ZoneInfo("America/New_York")


def detail(root, con_id, expiry, month, suffix, tick=0.25, multiplier="5"):
    return SimpleNamespace(
        contract=SimpleNamespace(
            conId=con_id, secType="FUT", symbol=root, localSymbol=root + suffix,
            tradingClass=root, exchange="CBOT" if root == "MYM" else "CME",
            currency="USD", multiplier=multiplier, lastTradeDateOrContractMonth=expiry,
        ),
        realExpirationDate=expiry, contractMonth=month, minTick=tick,
    )


class _Broker:
    def __init__(self, chain):
        self.chain = chain
        self.lookups = []
        self.history = []
        self.errorEvent = _FakeEvent()

    def isConnected(self):
        return True

    async def reqContractDetailsAsync(self, contract):
        self.lookups.append(contract)
        return [item for item in self.chain if item.contract.symbol == contract.symbol]

    async def reqHistoricalDataAsync(self, contract, **kwargs):
        self.history.append(contract.conId)
        self.errorEvent.emit(42, 200, "No security definition", contract)
        return []


class FuturesContractRolloverTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = ScannerConfig()
        self.chain = [
            detail("MES", 12, "20261218", "202612", "Z6"),
            detail("MES", 13, "20270319", "202703", "H7", 0.5, "10"),
            detail("MES", 14, "20270618", "202706", "M7"),
            detail("MYM", 23, "20270319", "202703", "H7", 1, "0.5"),
        ]
        self.ib = _Broker(self.chain)
        self.data = IBDataManager(IBKRConfig(), self.config)
        self.data.ib = self.ib
        self.manager = FuturesContractManager(self.config)

    @staticmethod
    def at(month, day, year=2026):
        return datetime(year, month, day, 9, 30, tzinfo=ET)

    async def test_rolls_on_broker_last_trade_date_and_refreshes_metadata(self):
        before = await self.manager.qualify("MES", self.data, as_of=self.at(12, 17))
        self.assertEqual(before.con_id, 12)
        for now in (self.at(12, 18), self.at(12, 22), self.at(1, 4, 2027)):
            selected = await self.manager.qualify("MES", self.data, as_of=now)
            self.assertEqual((selected.con_id, selected.minimum_tick, selected.multiplier), (13, 0.5, 10))
            self.assertFalse(self.manager.permits_bars(before.contract))
        restarted = FuturesContractManager(self.config)
        same = await restarted.qualify("MES", self.data, as_of=self.at(1, 4, 2027))
        self.assertEqual(same.con_id, 13)
        self.assertTrue(all(not request.lastTradeDateOrContractMonth for request in self.ib.lookups))

    async def test_error_200_stops_next_bar_request_and_bounds_refresh(self):
        now = self.at(12, 22)
        with patch("futures_contract_manager.monotonic", return_value=100):
            selected = await self.manager.qualify("MES", self.data, as_of=now)
            self.assertEqual((await self.manager.qualify("MES", self.data, as_of=now)).con_id, 13)
            for _ in range(20):
                await self.data.get_contract_bars(selected.contract, duration="1 D", bar_size="5 mins")
                self.assertIsNone(await self.manager.qualify("MES", self.data, as_of=now))
        with patch("futures_contract_manager.monotonic", return_value=131):
            refreshed = await self.manager.qualify("MES", self.data, as_of=now)
            self.assertEqual(refreshed.con_id, 13)
            await self.data.get_contract_bars(refreshed.contract, duration="1 D", bar_size="2 mins")
            for _ in range(100):
                self.assertIsNone(await self.manager.qualify("MES", self.data, as_of=now))
            self.assertEqual((await self.manager.qualify("MYM", self.data, as_of=now)).con_id, 23)
        self.assertEqual(self.ib.history, [13, 13])
        self.assertEqual([request.symbol for request in self.ib.lookups], ["MES", "MES", "MYM"])

    async def test_unavailable_next_quarter_and_expired_manual_pin_fail_closed(self):
        self.chain.pop(1)
        with self.assertLogs("futures_contract_manager", level="WARNING") as logs:
            self.assertIsNone(await self.manager.qualify("MES", self.data, as_of=self.at(12, 18)))
        self.assertIn("CONTRACT_QUALIFICATION_FAILED", "\n".join(logs.output))
        pinned = FuturesContractManager(replace(
            self.config, use_configured_futures_contract_month=True, futures_contract_month="202612",
        ))
        self.assertIsNone(await pinned.qualify("MES", self.data, as_of=self.at(12, 22)))

    async def test_selection_is_shared_across_broker_clients(self):
        other_data = IBDataManager(IBKRConfig(), self.config)
        other_data.ib = _Broker(self.chain)
        now = self.at(12, 22)
        selected = await self.manager.qualify("MES", self.data, as_of=now)
        self.assertIs(await self.manager.qualify("MES", other_data, as_of=now), selected)
        self.assertEqual(other_data.ib.lookups, [])
