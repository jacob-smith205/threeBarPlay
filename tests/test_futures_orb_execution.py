"""Broker-free tests for controlled Futures ORB paper execution and research."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd

from config import IBKRConfig, ScannerConfig
from data_manager import IBDataManager, IBKRAccountSnapshot
from etf_orb_research import ETFORBResearchMonitor
from futures_orb_detector import FUTURES_ORB_SIGNAL_CSV_COLUMNS
from futures_orb_execution import (
    FuturesORBExecutionGate,
    FuturesORBExecutionService,
    allocate_futures_orb_management_quantity,
    calculate_dynamic_futures_risk,
    calculate_official_futures_orb_size,
    calculate_post_fill_risk_compliance,
    evaluate_orb_entry_freshness,
    normalize_futures_order_price,
    normalize_protective_stop_price,
    parse_ibkr_margin_value,
)
from futures_orb_execution_candidate import (
    PERMANENT_INVALID_CANDIDATE,
    TRANSIENT_CANDIDATE_INCOMPLETE,
    VALID_CANDIDATE,
    build_official_orb_execution_candidate,
)
from futures_orb_shadow import FuturesORBShadowPlanner
from futures_orb_research import FuturesORBResearchReporter
from futures_orb_execution_poller import FuturesORBExecutionPoller


EASTERN = ZoneInfo("America/New_York")


class _OrderFactory:
    def market(self, action, quantity, *, account, order_ref):
        return SimpleNamespace(
            action=action,
            totalQuantity=quantity,
            account=account,
            orderRef=order_ref,
            orderType="MKT",
            orderId=0,
        )

    def stop(self, action, quantity, price, *, account, order_ref):
        return SimpleNamespace(
            action=action,
            totalQuantity=quantity,
            auxPrice=price,
            account=account,
            orderRef=order_ref,
            orderType="STP",
            orderId=0,
        )


class _FakeEvent:
    def __init__(self):
        self.handlers = []

    def connect(self, handler):
        self.handlers.append(handler)

    def disconnect(self, handler):
        self.handlers.remove(handler)

    def emit(self, *args):
        for handler in list(self.handlers):
            handler(*args)


class _FakeTrade:
    def __init__(self, contract, order, status, filled=0, average=0.0):
        self.contract = contract
        self.order = order
        self.orderStatus = SimpleNamespace(
            status=status,
            filled=filled,
            remaining=max(0, int(order.totalQuantity) - int(filled)),
            avgFillPrice=average,
            permId=order.orderId + 1000,
        )
        self.fills = []
        self.statusEvent = _FakeEvent()
        self.fillEvent = _FakeEvent()
        self.commissionReportEvent = _FakeEvent()
        self.cancelledEvent = _FakeEvent()

    def isDone(self):
        return self.orderStatus.status in {"Filled", "Cancelled", "Inactive"}


class _FakeIB:
    def __init__(
        self,
        net_liquidations=(10000.0,),
        partial_entry_fill=None,
        what_if_mode="PASS",
        what_if_hook=None,
        stop_initial_status="Submitted",
        market_fill_price=5000.0,
        partial_exit_fills=None,
        emit_stop_modify_status=True,
        stop_modify_reported_price=None,
        cancel_immediately=True,
    ):
        self.wrapper = SimpleNamespace(acctSummary={"cached": object()})
        self.net_liquidations = list(net_liquidations)
        self.summary_calls = 0
        self.partial_entry_fill = partial_entry_fill
        self.orders = []
        self.open_trades = []
        self.positions = {}
        self.next_order_id = 1
        self.what_if_mode = what_if_mode
        self.what_if_hook = what_if_hook
        self.what_if_orders = []
        self.stop_initial_status = stop_initial_status
        self.market_fill_price = market_fill_price
        self.partial_exit_fills = list(partial_exit_fills or [])
        self.emit_stop_modify_status = emit_stop_modify_status
        self.stop_modify_reported_price = stop_modify_reported_price
        self.cancel_immediately = cancel_immediately
        self.cancel_requests = []

    def isConnected(self):
        return True

    def managedAccounts(self):
        return ["DU_DEMO_FIXTURE_1"]

    async def accountSummaryAsync(self, account=""):
        index = min(self.summary_calls, len(self.net_liquidations) - 1)
        value = self.net_liquidations[index]
        self.summary_calls += 1
        return [
            SimpleNamespace(account="DU_DEMO_FIXTURE_1", tag="NetLiquidation", value=str(value), currency="USD"),
            SimpleNamespace(account="DU_DEMO_FIXTURE_1", tag="AvailableFunds", value="5000", currency="USD"),
            SimpleNamespace(account="DU_DEMO_FIXTURE_1", tag="BuyingPower", value="20000", currency="USD"),
            SimpleNamespace(account="DU_DEMO_FIXTURE_1", tag="ExcessLiquidity", value="4500", currency="USD"),
            SimpleNamespace(account="DU_DEMO_FIXTURE_1", tag="InitMarginReq", value="1000", currency="USD"),
            SimpleNamespace(account="DU_DEMO_FIXTURE_1", tag="MaintMarginReq", value="800", currency="USD"),
        ]

    async def whatIfOrderAsync(self, contract, order):
        self.what_if_orders.append(order)
        if self.what_if_hook is not None:
            self.what_if_hook()
        if self.what_if_mode == "HANG":
            await asyncio.Future()
        if self.what_if_mode == "ERROR":
            raise RuntimeError("simulated What-If failure")
        if self.what_if_mode == "UNAVAILABLE":
            return SimpleNamespace(
                status="",
                initMarginChange="",
                maintMarginChange=None,
                initMarginAfter="",
                maintMarginAfter=None,
                equityWithLoanAfter="",
                commission="",
                warningText="",
            )
        initial_change = "6000" if self.what_if_mode == "FAIL" else "100"
        warning = "Insufficient margin" if self.what_if_mode == "FAIL" else ""
        return SimpleNamespace(
            status="PreSubmitted",
            initMarginChange=initial_change,
            maintMarginChange="80",
            initMarginAfter="1100",
            maintMarginAfter="880",
            equityWithLoanAfter="10000",
            commission="2.50",
            warningText=warning,
        )

    async def reqAllOpenOrdersAsync(self):
        return list(self.open_trades)

    async def reqOpenOrdersAsync(self):
        return list(self.open_trades)

    async def reqExecutionsAsync(self):
        return []

    async def reqPositionsAsync(self):
        return [
            SimpleNamespace(
                account="DU_DEMO_FIXTURE_1",
                contract=SimpleNamespace(symbol=symbol),
                position=quantity,
            )
            for symbol, quantity in self.positions.items()
            if quantity
        ]

    def placeOrder(self, contract, order):
        if not getattr(order, "orderId", 0):
            order.orderId = self.next_order_id
            self.next_order_id += 1
        symbol = contract.symbol
        if order.orderType == "STP":
            prior = next(
                (item for item in self.open_trades if item.order.orderId == order.orderId),
                None,
            )
            if prior is not None:
                prior.order = order
                if self.stop_modify_reported_price is not None:
                    prior.order.auxPrice = self.stop_modify_reported_price
                prior.orderStatus.status = "Submitted"
                prior.orderStatus.remaining = max(
                    0,
                    int(order.totalQuantity) - int(prior.orderStatus.filled),
                )
                if self.emit_stop_modify_status:
                    prior.statusEvent.emit(prior)
                trade = prior
            else:
                trade = _FakeTrade(
                    contract,
                    order,
                    self.stop_initial_status,
                )
                self.open_trades.append(trade)
        else:
            requested = int(order.totalQuantity)
            is_entry = str(order.orderRef).endswith("|ENTRY")
            filled = (
                min(requested, int(self.partial_entry_fill))
                if is_entry and self.partial_entry_fill is not None
                else (
                    min(requested, int(self.partial_exit_fills.pop(0)))
                    if not is_entry and self.partial_exit_fills
                    else requested
                )
            )
            status = "Filled" if filled == requested else "Submitted"
            trade = _FakeTrade(
                contract,
                order,
                status,
                filled,
                self.market_fill_price,
            )
            signed = filled if order.action == "BUY" else -filled
            self.positions[symbol] = self.positions.get(symbol, 0) + signed
            if status == "Submitted":
                self.open_trades.append(trade)
        self.orders.append(trade)
        return trade

    def cancelOrder(self, order):
        self.cancel_requests.append(int(order.orderId))
        if not self.cancel_immediately:
            return
        for trade in list(self.open_trades):
            if trade.order.orderId == order.orderId:
                trade.orderStatus.status = "Cancelled"
                self.open_trades.remove(trade)


class FuturesORBExecutionTests(unittest.TestCase):
    def _config(self, output_dir: Path) -> ScannerConfig:
        return replace(
            ScannerConfig(),
            output_dir=output_dir,
            expected_ibkr_paper_account="DU_DEMO_FIXTURE_1",
            enable_ibkr_paper_order_placement=True,
            enable_ibkr_live_order_placement=False,
            futures_use_delayed_data_test_mode=False,
            futures_orb_execution_fill_timeout_seconds=0.0,
            futures_orb_execution_poll_interval_seconds=0.0,
            futures_orb_require_fresh_entry=False,
            futures_orb_require_margin_check=False,
        )

    @staticmethod
    def _active_stop_row() -> dict:
        return {
            "trade_id": "20261012|MES|SHORT|15|fixture",
            "date": "2026-10-12",
            "symbol": "MES",
            "direction": "SHORT",
            "entry_average_fill_price": 7861.0,
            "entry_filled_quantity": 5,
            "original_entry_filled_quantity": 0,
            "contracts_requested": 5,
            "current_position_quantity": 5,
            "point_value": 5.0,
            "raw_strategy_stop_price": 7867.4625,
            "minimum_tick": 0.25,
            "initial_stop_price": 7867.5,
            "initial_broker_stop_price": 7867.5,
            "runner_current_stop": 7867.5,
            "protective_stop_status": "STOP_NOT_SUBMITTED",
            "protective_stop_broker_status": "",
            "broker_protection_active": False,
            "protective_stop_retry_count": 0,
            "protective_stop_attempt_count": 0,
            "protective_stop_generation": 0,
            "protective_stop_acknowledged_generation": 0,
            "submitted_exit_keys": [],
            "management_phase": "BEFORE_1_5R",
            "risk_released": False,
            "gross_realized_pnl": 0.0,
            "commission": 0.0,
            "execution_quality_status": "EXECUTION_VALID",
            "management_valid": True,
            "management_invalid_reason": "",
        }

    @staticmethod
    def _execution_fill(
        exec_id: str,
        quantity: int,
        price: float,
        order_id: int,
        *,
        side: str = "",
    ) -> SimpleNamespace:
        return SimpleNamespace(
            execution=SimpleNamespace(
                execId=exec_id,
                orderId=order_id,
                permId=order_id + 1000,
                orderRef="",
                side=side,
                shares=quantity,
                price=price,
                avgPrice=price,
            ),
            time=datetime(2026, 10, 13, 10, 0, tzinfo=EASTERN),
        )

    def _protective_stop_fixture(
        self,
        *,
        quantity: int = 5,
        symbol: str = "M2K",
        direction: str = "SHORT",
    ):
        now = datetime(2026, 10, 19, 10, 16, 19, tzinfo=EASTERN)
        config = self._config(Path("."))
        service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
        ib = _FakeIB()
        manager = SimpleNamespace(ib=ib)
        row = self._active_stop_row()
        row.update(
            {
                "trade_id": f"20261019|{symbol}|STOP_FILL_FIXTURE",
                "date": "2026-10-19",
                "symbol": symbol,
                "direction": direction,
                "status": "ACTIVE",
                "execution_status": "ACTIVE",
                "entry_submitted": True,
                "entry_filled_quantity": quantity,
                "original_entry_filled_quantity": quantity,
                "contracts_requested": quantity,
                "original_contracts_requested": quantity,
                "current_position_quantity": quantity,
                "protective_stop_order_id": 42,
                "protective_stop_quantity": quantity,
                "protective_stop_status": "STOP_ACTIVE",
                "protective_stop_broker_status": "Submitted",
                "protective_stop_original_quantity": quantity,
                "protective_stop_cumulative_filled_quantity": 0,
                "protective_stop_remaining_expected_quantity": quantity,
                "protective_stop_fill_exec_ids": [],
                "protective_stop_external_exit_quantity_baseline": 0,
                "protective_stop_reconciliation_pending": False,
                "protective_stop_reconciliation_deadline": None,
                "broker_protection_active": True,
                "protective_stop_full_coverage": True,
                "broker_stop_ref": f"ORB|20261019|{symbol}|STOP",
                "execution_fills_by_exec_id": {},
                "current_active_stop_price": 2747.4,
                "runner_current_stop": 2747.4,
            }
        )
        action = "SELL" if direction == "LONG" else "BUY"
        order = SimpleNamespace(
            action=action,
            totalQuantity=quantity,
            auxPrice=2747.4,
            account="DU_DEMO_FIXTURE_1",
            orderRef=row["broker_stop_ref"],
            orderType="STP",
            orderId=42,
            tif="DAY",
            outsideRth=False,
        )
        contract = SimpleNamespace(symbol=symbol, conId=1234)
        trade = _FakeTrade(contract, order, "Submitted")
        ib.open_trades = [trade]
        ib.positions[symbol] = -quantity if direction == "SHORT" else quantity
        service._broker_open_trades = [trade]
        state = {"trades": {row["trade_id"]: row}, "events": []}
        service._active_state = state
        service._event_bound_ib = ib
        service._attach_trade_events(trade, row, state, "PROTECTIVE_STOP")
        return service, ib, manager, state, row, trade, contract, now

    def _emit_protective_fill(
        self,
        trade,
        row,
        *,
        exec_id: str,
        quantity: int,
        price: float,
        terminal: bool = False,
    ):
        fill = self._execution_fill(
            exec_id,
            quantity,
            price,
            int(row["protective_stop_order_id"]),
            side="BOT" if row["direction"] == "SHORT" else "SLD",
        )
        fill.execution.orderRef = row["broker_stop_ref"]
        trade.fills.append(fill)
        trade.orderStatus.filled += quantity
        trade.orderStatus.remaining = max(
            0,
            int(trade.order.totalQuantity) - int(trade.orderStatus.filled),
        )
        if terminal:
            trade.orderStatus.status = "Filled"
        trade.fillEvent.emit(trade, fill)
        return fill

    def _flat_stop_cancel_fixture(self):
        """Return a target-closed position awaiting stop-cancel acknowledgement."""
        service, ib, manager, state, row, trade, contract, now = (
            self._protective_stop_fixture(
                quantity=2,
                symbol="MES",
                direction="LONG",
            )
        )
        ib.cancel_immediately = False
        ib.positions["MES"] = 0
        row.update(
            {
                "current_position_quantity": 0,
                "status": "CLOSED_BY_TARGET",
                "execution_status": "CLOSED_BY_TARGET",
                "risk_released": True,
                "active_risk_dollars": 0.0,
                "execution_fills_by_exec_id": {
                    "entry-a": {
                        "exec_id": "entry-a",
                        "order_role": "ENTRY",
                        "quantity": 2,
                        "price": 7741.75,
                    },
                    "target-a": {
                        "exec_id": "target-a",
                        "order_role": "TARGET_1_5R",
                        "quantity": 2,
                        "price": 7764.0,
                    },
                },
            }
        )
        service._cancel_protective_stop(
            manager,
            state,
            row,
            now,
            reason="POSITION_ALREADY_FLAT",
        )
        return service, ib, manager, state, row, trade, contract, now

    @classmethod
    def _m2k_post_fill_row(cls, risk_budget: float = 215.977) -> dict:
        row = cls._active_stop_row()
        row.update(
            {
                "trade_id": "20261013|M2K|SHORT|15|post-fill-risk",
                "date": "2026-10-13",
                "symbol": "M2K",
                "direction": "SHORT",
                "status": "ACTIVE",
                "execution_status": "ACTIVE",
                "entry_submitted": True,
                "entry_average_fill_price": 2803.0,
                "entry_filled_quantity": 6,
                "original_entry_filled_quantity": 6,
                "contracts_requested": 6,
                "original_contracts_requested": 6,
                "current_position_quantity": 6,
                "theoretical_signal_price": 2805.3,
                "point_value": 5.0,
                "raw_strategy_stop_price": 2812.1,
                "minimum_tick": 0.1,
                "initial_stop_price": 2812.1,
                "initial_broker_stop_price": 2812.1,
                "runner_current_stop": 2812.1,
                "risk_dollars_per_contract": 34.0,
                "planned_initial_risk": 204.0,
                "calculated_trade_risk_budget": risk_budget,
                "actual_initial_risk": 273.0,
                "initial_actual_risk": 273.0,
                "active_risk_dollars": 273.0,
                "post_fill_risk_check_completed": False,
            }
        )
        return row

    @classmethod
    def _mes_four_to_three_row(cls) -> dict:
        row = cls._active_stop_row()
        row.update(
            {
                "trade_id": "20261014|MES|LONG|15|post-fill-risk",
                "date": "2026-10-14",
                "symbol": "MES",
                "direction": "LONG",
                "status": "ACTIVE",
                "execution_status": "ACTIVE",
                "entry_submitted": True,
                "entry_average_fill_price": 7835.75,
                "entry_filled_quantity": 4,
                "original_entry_filled_quantity": 4,
                "contracts_requested": 4,
                "original_contracts_requested": 4,
                "current_position_quantity": 4,
                "theoretical_signal_price": 7836.0,
                "point_value": 5.0,
                "raw_strategy_stop_price": 7824.75,
                "minimum_tick": 0.25,
                "initial_stop_price": 7824.75,
                "initial_broker_stop_price": 7824.75,
                "runner_current_stop": 7824.75,
                "risk_dollars_per_contract": 53.75,
                "planned_initial_risk": 215.0,
                "calculated_trade_risk_budget": 217.7906,
                "actual_initial_risk": 220.0,
                "initial_actual_risk": 220.0,
                "active_risk_dollars": 220.0,
                "post_fill_risk_check_completed": False,
            }
        )
        return row

    async def _run_post_fill_risk_case(
        self,
        risk_budget: float,
        *,
        row: dict | None = None,
        partial_exit_fills=None,
        clock=None,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            config = self._config(Path(temporary))
            row = row or self._m2k_post_fill_row(risk_budget)
            row["calculated_trade_risk_budget"] = risk_budget
            ib = _FakeIB(
                market_fill_price=float(row["entry_average_fill_price"]),
                partial_exit_fills=partial_exit_fills,
            )
            signed_quantity = int(row["current_position_quantity"])
            if row["direction"] == "SHORT":
                signed_quantity *= -1
            ib.positions[row["symbol"]] = signed_quantity
            manager = SimpleNamespace(ib=ib)
            service = FuturesORBExecutionService(
                config,
                order_factory=_OrderFactory(),
                clock=clock,
            )
            state = {"trades": {row["trade_id"]: row}, "events": []}
            service._active_state = state
            service._initialize_actual_management(row)
            service._event_bound_ib = ib
            contract = SimpleNamespace(symbol=row["symbol"])
            now = datetime(2026, 10, 13, 9, 50, tzinfo=EASTERN)
            service._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "ENTRY_SUBMITTED",
                1,
                row["current_position_quantity"],
                None,
                "SUBMITTED",
                "Test entry submitted.",
                order_role="ENTRY",
            )
            protected = await service._ensure_protective_stop(
                manager,
                state,
                row,
                contract,
                "DU_DEMO_FIXTURE_1",
                int(row["current_position_quantity"]),
                float(row["initial_broker_stop_price"]),
                now,
            )
            await service._enforce_post_fill_risk_compliance(
                manager,
                state,
                row,
                contract,
                "DU_DEMO_FIXTURE_1",
                now,
            )
            return protected, row, state, ib

    def test_dynamic_two_percent_budgets_and_contract_sizing(self):
        cases = ((10000, 200), (12500, 250), (8000, 160), (10300, 206), (9900, 198))
        for account_value, expected_budget in cases:
            decision = calculate_dynamic_futures_risk(
                net_liquidation=account_value,
                risk_percent_per_trade=0.02,
                max_open_risk_percent=0.04,
                risk_dollars_per_contract=50,
                active_open_risk=0,
            )
            self.assertAlmostEqual(decision.trade_risk_budget, expected_budget)
            self.assertEqual(decision.contracts, int(expected_budget // 50))

    def test_dynamic_max_open_risk_rejects_and_releases(self):
        blocked = calculate_dynamic_futures_risk(
            net_liquidation=10000,
            risk_percent_per_trade=0.02,
            max_open_risk_percent=0.04,
            risk_dollars_per_contract=180,
            active_open_risk=250,
        )
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.rejection_reason, "MAX_DYNAMIC_OPEN_RISK_EXCEEDED")
        released = calculate_dynamic_futures_risk(
            net_liquidation=10000,
            risk_percent_per_trade=0.02,
            max_open_risk_percent=0.04,
            risk_dollars_per_contract=180,
            active_open_risk=0,
        )
        self.assertTrue(released.allowed)

    def test_completed_two_minute_bar_freshness_boundaries(self):
        signal_start = "2026-10-02T10:04:00-04:00"
        cases = (
            (datetime(2026, 10, 2, 10, 5, 59, tzinfo=EASTERN), False, "SIGNAL_BAR_NOT_COMPLETE"),
            (datetime(2026, 10, 2, 10, 6, 0, tzinfo=EASTERN), True, ""),
            (datetime(2026, 10, 2, 10, 8, 0, tzinfo=EASTERN), True, ""),
            (datetime(2026, 10, 2, 10, 8, 1, tzinfo=EASTERN), False, "STALE_ORB_ENTRY"),
            (datetime(2026, 10, 2, 10, 16, 0, tzinfo=EASTERN), False, "STALE_ORB_ENTRY"),
        )
        for evaluated_at, expected_fresh, expected_reason in cases:
            decision = evaluate_orb_entry_freshness(
                signal_bar_start=signal_start,
                evaluated_at=evaluated_at,
                bar_minutes=2,
                max_delay_seconds=120,
            )
            self.assertEqual(decision.fresh, expected_fresh)
            self.assertEqual(decision.rejection_reason, expected_reason)
        self.assertEqual(
            evaluate_orb_entry_freshness(
                signal_bar_start=signal_start,
                evaluated_at=datetime(2026, 10, 2, 10, 8, tzinfo=EASTERN),
                bar_minutes=2,
                max_delay_seconds=120,
            ).entry_delay_seconds,
            120,
        )

    def test_transient_candidate_retries_then_submits_once(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(
                    self._config(base),
                    futures_orb_require_fresh_entry=True,
                    futures_orb_require_margin_check=False,
                )
                ib = _FakeIB((10608.70,), market_fill_price=7821.0)
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                plan_path = base / "futures_orb_execution_candidates_20261007.csv"
                plan = self._october_seventh_plan(stop_price=None)
                pd.DataFrame([plan]).to_csv(plan_path, index=False)
                current = [datetime(2026, 10, 7, 9, 48, 3, tzinfo=EASTERN)]
                service = FuturesORBExecutionService(
                    config,
                    order_factory=_OrderFactory(),
                    clock=lambda: current[0],
                )
                kwargs = dict(
                    data_manager=manager,
                    plan_path=plan_path,
                    qualified_contracts={"MES": SimpleNamespace(symbol="MES")},
                    bars_by_signal_id={},
                    allow_new_entries=True,
                )
                await service.process_cycle(as_of=current[0], **kwargs)
                first_state = json.loads(
                    (base / "futures_orb_execution_state_20261007.json").read_text()
                )
                first_row = next(iter(first_state["trades"].values()))
                first_events = [event["event_type"] for event in first_state["events"]]

                plan["stop_price"] = 7829.7917
                pd.DataFrame([plan]).to_csv(plan_path, index=False)
                current[0] = datetime(2026, 10, 7, 9, 48, 33, tzinfo=EASTERN)
                await service.process_cycle(as_of=current[0], **kwargs)
                orders_after_valid = len(ib.orders)
                current[0] = datetime(2026, 10, 7, 9, 49, 3, tzinfo=EASTERN)
                await service.process_cycle(as_of=current[0], **kwargs)
                final_state = json.loads(
                    (base / "futures_orb_execution_state_20261007.json").read_text()
                )
                final_row = next(iter(final_state["trades"].values()))
                return (
                    ib,
                    first_row,
                    first_events,
                    orders_after_valid,
                    final_row,
                    final_state,
                )

        ib, first, first_events, after_valid, final, state = asyncio.run(run())
        self.assertEqual(first["status"], "PENDING_CANDIDATE_DATA")
        self.assertEqual(first["validation_reason"], "MISSING_SELECTED_STOP")
        self.assertTrue(first["retryable"])
        self.assertNotIn("ENTRY_SKIPPED", first_events)
        self.assertEqual(ib.summary_calls, 1)
        self.assertEqual(after_valid, 2)  # One entry and one protective stop.
        self.assertEqual(len(ib.orders), after_valid)
        self.assertTrue(final["entry_submitted"])
        self.assertEqual(final["retry_count"], 1)
        self.assertEqual(final["signal_to_first_seen_seconds"], 3.0)
        self.assertEqual(final["first_seen_to_valid_seconds"], 30.0)
        self.assertEqual(final["signal_to_valid_seconds"], 33.0)
        self.assertEqual(final["signal_to_order_submit_seconds"], 33.0)
        self.assertEqual(len(state["submitted_trade_ids"]), 1)

    def test_transient_candidate_becomes_terminal_only_after_stale(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(
                    self._config(base),
                    futures_orb_require_fresh_entry=True,
                )
                ib = _FakeIB()
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                plan_path = base / "futures_orb_execution_candidates_20261007.csv"
                pd.DataFrame([self._october_seventh_plan(stop_price=None)]).to_csv(
                    plan_path, index=False
                )
                current = [datetime(2026, 10, 7, 9, 48, 3, tzinfo=EASTERN)]
                service = FuturesORBExecutionService(
                    config,
                    order_factory=_OrderFactory(),
                    clock=lambda: current[0],
                )
                kwargs = dict(
                    data_manager=manager,
                    plan_path=plan_path,
                    qualified_contracts={"MES": SimpleNamespace(symbol="MES")},
                    bars_by_signal_id={},
                    allow_new_entries=True,
                )
                for second in (3, 33):
                    current[0] = datetime(2026, 10, 7, 9, 48, second, tzinfo=EASTERN)
                    await service.process_cycle(as_of=current[0], **kwargs)
                for minute, second in ((49, 3), (49, 33), (50, 1)):
                    current[0] = datetime(2026, 10, 7, 9, minute, second, tzinfo=EASTERN)
                    await service.process_cycle(as_of=current[0], **kwargs)
                event_count = len(json.loads(
                    (base / "futures_orb_execution_state_20261007.json").read_text()
                )["events"])
                current[0] = datetime(2026, 10, 7, 9, 50, 20, tzinfo=EASTERN)
                await service.process_cycle(as_of=current[0], **kwargs)
                state = json.loads(
                    (base / "futures_orb_execution_state_20261007.json").read_text()
                )
                return ib, state, event_count

        ib, state, event_count = asyncio.run(run())
        row = next(iter(state["trades"].values()))
        self.assertEqual(row["status"], "SKIPPED_STALE_ENTRY")
        self.assertEqual(row["skip_reason"], "STALE_ORB_ENTRY")
        self.assertTrue(row["candidate_previously_incomplete"])
        self.assertEqual(len(state["processed_trade_ids"]), 1)
        self.assertEqual(len(state["events"]), event_count)
        self.assertEqual(len(ib.orders), 0)
        self.assertEqual(ib.summary_calls, 0)

    def test_permanent_short_stop_direction_error_does_not_retry(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(
                    self._config(base),
                    futures_orb_require_fresh_entry=True,
                )
                ib = _FakeIB()
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                plan_path = base / "futures_orb_execution_candidates_20261007.csv"
                pd.DataFrame([self._october_seventh_plan(stop_price=7815.0)]).to_csv(
                    plan_path, index=False
                )
                now = datetime(2026, 10, 7, 9, 48, 3, tzinfo=EASTERN)
                service = FuturesORBExecutionService(
                    config,
                    order_factory=_OrderFactory(),
                    clock=lambda: now,
                )
                await service.process_cycle(
                    manager,
                    plan_path=plan_path,
                    qualified_contracts={"MES": SimpleNamespace(symbol="MES")},
                    bars_by_signal_id={},
                    as_of=now,
                )
                state = json.loads(
                    (base / "futures_orb_execution_state_20261007.json").read_text()
                )
                return ib, state

        ib, state = asyncio.run(run())
        row = next(iter(state["trades"].values()))
        self.assertEqual(row["candidate_status"], PERMANENT_INVALID_CANDIDATE)
        self.assertEqual(row["status"], "INVALID_CANDIDATE")
        self.assertEqual(row["skip_reason"], "INVALID_ENTRY_OR_STOP")
        self.assertEqual(row["validation_reason"], "SHORT_STOP_NOT_ABOVE_ENTRY")
        self.assertFalse(row["retryable"])
        self.assertEqual(len(state["processed_trade_ids"]), 1)
        self.assertEqual(len(ib.orders), 0)
        self.assertEqual(ib.summary_calls, 0)

    def test_research_only_candidate_never_reaches_account_or_margin(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = self._config(base)
                ib = _FakeIB()
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                plan = self._october_seventh_plan(stop_price=7829.7917)
                plan.update(symbol="MNQ", local_symbol="MNQZ6", point_value=2.0)
                plan_path = base / "futures_orb_execution_candidates_20261007.csv"
                pd.DataFrame([plan]).to_csv(plan_path, index=False)
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                await service.process_cycle(
                    manager,
                    plan_path=plan_path,
                    qualified_contracts={"MNQ": SimpleNamespace(symbol="MNQ")},
                    bars_by_signal_id={},
                    as_of=datetime(2026, 10, 7, 9, 48, 3, tzinfo=EASTERN),
                )
                return ib

        ib = asyncio.run(run())
        self.assertEqual(ib.summary_calls, 0)
        self.assertEqual(len(ib.orders), 0)

    def test_null_fill_cancelled_entry_reconciles_terminal_without_crash(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                config = self._config(Path(temporary))
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                manager = SimpleNamespace(ib=_FakeIB())
                state = {
                    "trades": {
                        "trade-1": {
                            "trade_id": "trade-1",
                            "symbol": "MES",
                            "entry_submitted": True,
                            "entry_status": "Cancelled",
                            "entry_filled_quantity": None,
                            "current_position_quantity": None,
                            "status": "ENTRY_NOT_FILLED",
                        }
                    },
                    "submitted_trade_ids": ["trade-1"],
                    "events": [],
                }
                service._normalize_execution_state(state)
                await service.reconcile(
                    manager,
                    state,
                    {"MES": SimpleNamespace(symbol="MES")},
                    datetime(2026, 10, 5, 10, 20, tzinfo=EASTERN),
                )
                return state

        state = asyncio.run(run())
        row = state["trades"]["trade-1"]
        self.assertEqual(row["status"], "ENTRY_TERMINAL_UNFILLED")
        self.assertEqual(row["entry_filled_quantity"], 0)
        self.assertEqual(row["current_position_quantity"], 0)
        self.assertEqual(row["execution_pnl"], 0.0)
        self.assertTrue(row["risk_released"])

    def test_stale_signal_is_persisted_and_never_submitted(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(
                    self._config(base),
                    futures_orb_require_fresh_entry=True,
                    futures_orb_require_margin_check=True,
                )
                ib = _FakeIB()
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                plan_path = base / "futures_orb_execution_candidates_20261002.csv"
                pd.DataFrame([self._plan("MES", "MESZ6", "stale")]).to_csv(
                    plan_path, index=False
                )
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                await service.process_cycle(
                    manager,
                    plan_path=plan_path,
                    qualified_contracts={"MES": SimpleNamespace(symbol="MES")},
                    bars_by_signal_id={},
                    as_of=datetime(2026, 10, 2, 10, 0, tzinfo=EASTERN),
                )
                ledger = pd.read_csv(base / "futures_orb_executed_trades_20261002.csv")
                return ib, ledger.iloc[0]

        ib, row = asyncio.run(run())
        self.assertEqual(len(ib.orders), 0)
        self.assertEqual(ib.summary_calls, 0)
        self.assertEqual(row["status"], "SKIPPED_STALE_ENTRY")
        self.assertEqual(row["skip_reason"], "STALE_ORB_ENTRY")
        self.assertEqual(float(row["entry_delay_seconds"]), 660.0)

    def test_margin_what_if_pass_fail_and_unavailable(self):
        async def run_mode(mode, quote_state=None):
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(
                    self._config(base),
                    futures_orb_require_fresh_entry=True,
                    futures_orb_require_margin_check=True,
                )
                ib = _FakeIB(what_if_mode=mode)
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                if quote_state == "VALID":
                    manager.research_quotes = {None: SimpleNamespace(snapshot=lambda direction: {
                        "quote_status": "VALID_BID_ASK", "pre_submission_price": 100000.0,
                    })}
                elif quote_state == "FAIL":
                    def unavailable(_direction):
                        raise RuntimeError("No optional quote permission")
                    manager.research_quotes = {None: SimpleNamespace(snapshot=unavailable)}
                plan_path = base / "futures_orb_execution_candidates_20261002.csv"
                pd.DataFrame([self._plan("MES", "MESZ6", f"margin-{mode}")]).to_csv(
                    plan_path, index=False
                )
                evaluation_time = datetime(2026, 10, 2, 9, 49, tzinfo=EASTERN)
                service = FuturesORBExecutionService(
                    config,
                    order_factory=_OrderFactory(),
                    clock=lambda: evaluation_time,
                )
                await service.process_cycle(
                    manager,
                    plan_path=plan_path,
                    qualified_contracts={"MES": SimpleNamespace(symbol="MES")},
                    bars_by_signal_id={},
                    as_of=evaluation_time,
                )
                ledger = pd.read_csv(base / "futures_orb_executed_trades_20261002.csv")
                return ib, ledger.iloc[0]

        pass_ib, passed = asyncio.run(run_mode("PASS"))
        fail_ib, failed = asyncio.run(run_mode("FAIL"))
        unavailable_ib, unavailable = asyncio.run(run_mode("UNAVAILABLE"))
        self.assertEqual(len(pass_ib.orders), 2)
        self.assertIs(pass_ib.what_if_orders[0], pass_ib.orders[0].order)
        self.assertEqual(pass_ib.what_if_orders[0].tif, "DAY")
        self.assertFalse(pass_ib.what_if_orders[0].outsideRth)
        self.assertEqual(passed["margin_check_status"], "PASSED")
        self.assertEqual(passed["margin_order_tif"], "DAY")
        self.assertEqual(int(passed["margin_checked_quantity"]), 5)
        for evidence, expected in (("VALID", "VALID_BID_ASK"), ("FAIL", "TELEMETRY_UNAVAILABLE")):
            with self.subTest(research_quote=evidence):
                observed_ib, observed = asyncio.run(run_mode("PASS", evidence))
                self.assertEqual(observed["quote_status"], expected)
                self.assertEqual(observed["status"], passed["status"])
                self.assertEqual(observed["margin_checked_quantity"], passed["margin_checked_quantity"])
                def order_terms(broker):
                    return [(trade.order.action, trade.order.totalQuantity, trade.order.orderType)
                            for trade in broker.orders]
                self.assertEqual(order_terms(observed_ib), order_terms(pass_ib))
        self.assertEqual(len(fail_ib.orders), 0)
        self.assertEqual(failed["status"], "SKIPPED_MARGIN_CHECK")
        self.assertEqual(failed["skip_reason"], "INSUFFICIENT_BROKER_MARGIN")
        self.assertEqual(failed["margin_check_status"], "INSUFFICIENT_MARGIN")
        self.assertEqual(len(unavailable_ib.orders), 0)
        self.assertEqual(unavailable["skip_reason"], "MARGIN_CHECK_UNAVAILABLE")
        self.assertEqual(unavailable["margin_check_status"], "UNAVAILABLE")

    def test_ibkr_margin_value_parser_accepts_only_finite_non_sentinel_values(self):
        cases = (
            ("1,234.56", 1234.56),
            (" 250.25 ", 250.25),
            (123.45, 123.45),
            (None, None),
            ("", None),
            ("nan", None),
            ("inf", None),
            (1.7976931348623157e308, None),
        )
        for raw, expected in cases:
            self.assertEqual(parse_ibkr_margin_value(raw), expected)

    def test_protective_stop_tick_normalization_is_outward(self):
        for raw in (2755.6999999999994, 2755.7000000000003, 2755.70):
            self.assertEqual(
                normalize_protective_stop_price(raw, 0.10, "LONG"),
                2755.70,
            )
            self.assertEqual(
                normalize_protective_stop_price(raw, 0.10, "SHORT"),
                2755.70,
            )
        self.assertEqual(
            normalize_protective_stop_price(2755.64, 0.10, "LONG"),
            2755.60,
        )
        self.assertEqual(
            normalize_protective_stop_price(2755.64, 0.10, "SHORT"),
            2755.70,
        )
        self.assertEqual(
            normalize_protective_stop_price(7867.4625, 0.25, "SHORT"),
            7867.50,
        )
        self.assertEqual(
            normalize_protective_stop_price(7854.5375, 0.25, "LONG"),
            7854.50,
        )
        self.assertEqual(
            normalize_protective_stop_price(7867.50, 0.25, "SHORT"),
            7867.50,
        )
        self.assertEqual(
            normalize_protective_stop_price(2000.04, 0.10, "SHORT"),
            2000.10,
        )
        self.assertEqual(
            normalize_futures_order_price(2000.04, 0.10, rounding="DOWN"),
            2000.0,
        )
        self.assertEqual(
            normalize_protective_stop_price(20000.249999999996, 0.25, "LONG"),
            20000.25,
        )

    def test_partial_protective_stop_fills_use_unique_exec_ids(self):
        service, ib, _manager, state, row, trade, _contract, _now = (
            self._protective_stop_fixture()
        )
        first = self._emit_protective_fill(
            trade,
            row,
            exec_id="stop-a",
            quantity=3,
            price=2747.5,
        )
        self.assertEqual(row["protective_stop_status"], "STOP_FILLING")
        self.assertEqual(row["protective_stop_cumulative_filled_quantity"], 3)
        self.assertEqual(row["protective_stop_remaining_expected_quantity"], 2)
        self.assertEqual(row["current_position_quantity"], 2)
        self.assertEqual(ib.cancel_requests, [])

        trade.fillEvent.emit(trade, first)
        self.assertEqual(row["protective_stop_cumulative_filled_quantity"], 3)
        self.assertEqual(
            sum(
                event["event_type"] == "PROTECTIVE_STOP_PARTIAL_FILL"
                for event in state["events"]
            ),
            1,
        )

        self._emit_protective_fill(
            trade,
            row,
            exec_id="stop-b",
            quantity=2,
            price=2750.2,
        )
        self.assertEqual(row["protective_stop_status"], "STOP_FILLED")
        self.assertEqual(row["current_position_quantity"], 0)
        self.assertEqual(row["status"], "CLOSED_STOP_FILLED")
        self.assertTrue(row["management_valid"])
        self.assertEqual(
            sum(
                event["event_type"] == "PROTECTIVE_STOP_FILLED"
                for event in state["events"]
            ),
            1,
        )

    def test_flat_position_waits_for_delayed_final_stop_execution_without_flood(self):
        service, ib, manager, state, row, trade, contract, _now = (
            self._protective_stop_fixture()
        )
        self._emit_protective_fill(
            trade,
            row,
            exec_id="stop-a",
            quantity=3,
            price=2747.5,
        )
        row["current_position_quantity"] = 0
        deadline = pd.to_datetime(
            row["protective_stop_reconciliation_deadline"]
        ).to_pydatetime()
        within_grace = deadline - timedelta(seconds=1)

        async def reconcile_repeatedly():
            for _ in range(500):
                await service._synchronize_protective_stop(
                    manager,
                    state,
                    row,
                    contract,
                    within_grace,
                    reason="BROKER_RECONCILIATION",
                    desired_quantity=0,
                )

        asyncio.run(reconcile_repeatedly())
        self.assertEqual(ib.cancel_requests, [])
        self.assertEqual(len(ib.orders), 0)
        self.assertLess(len(state["events"]), 10)
        self.assertEqual(
            sum(
                event["event_type"]
                == "PROTECTIVE_STOP_FILL_RECONCILING"
                for event in state["events"]
            ),
            1,
        )

        self._emit_protective_fill(
            trade,
            row,
            exec_id="stop-b",
            quantity=2,
            price=2750.2,
        )
        self.assertEqual(row["protective_stop_status"], "STOP_FILLED")
        self.assertTrue(row["management_valid"])
        self.assertFalse(
            any(
                event["event_type"] == "CRITICAL_POSITION_STOP_MISMATCH"
                for event in state["events"]
            )
        )

    def test_broker_filled_status_precedes_final_execution_callback(self):
        service, _ib, _manager, state, row, trade, _contract, _now = (
            self._protective_stop_fixture()
        )
        self._emit_protective_fill(
            trade,
            row,
            exec_id="stop-a",
            quantity=3,
            price=2747.5,
        )
        row["current_position_quantity"] = 0
        trade.orderStatus.status = "Filled"
        trade.orderStatus.filled = 5
        trade.orderStatus.remaining = 0
        trade.orderStatus.avgFillPrice = 2748.58
        trade.statusEvent.emit(trade)
        self.assertEqual(row["protective_stop_status"], "STOP_FILLED")

        late = self._execution_fill("stop-b", 2, 2750.2, 42, side="BOT")
        late.execution.orderRef = row["broker_stop_ref"]
        trade.fills.append(late)
        trade.fillEvent.emit(trade, late)
        self.assertEqual(row["protective_stop_cumulative_filled_quantity"], 5)
        self.assertEqual(
            set(row["protective_stop_fill_exec_ids"]), {"stop-a", "stop-b"}
        )
        self.assertEqual(
            sum(
                event["event_type"] == "PROTECTIVE_STOP_FILLED"
                for event in state["events"]
            ),
            1,
        )

    def test_filled_order_errors_are_benign_only_after_flat_stop_exit(self):
        service, _ib, _manager, state, row, trade, _contract, _now = (
            self._protective_stop_fixture()
        )
        self._emit_protective_fill(
            trade,
            row,
            exec_id="stop-a",
            quantity=5,
            price=2747.5,
        )
        service._on_ib_error(42, 10148, "Order cannot be cancelled, state: Filled")
        service._on_ib_error(42, 104, "Cannot modify a filled order")
        service._on_ib_error(42, 10148, "Order cannot be cancelled, state: Filled")
        self.assertTrue(row["management_valid"])
        self.assertEqual(row["execution_quality_status"], "EXECUTION_VALID")
        self.assertEqual(
            sum(
                event["event_type"] == "BENIGN_FILLED_ORDER_RACE"
                for event in state["events"]
            ),
            2,
        )
        self.assertFalse(
            any(event["event_type"] == "IBKR_ERROR" for event in state["events"])
        )

        serious, *_rest = self._protective_stop_fixture()
        serious_state = serious._active_state
        serious_row = next(iter(serious_state["trades"].values()))
        serious_trade = serious._broker_open_trades[0]
        self._emit_protective_fill(
            serious_trade,
            serious_row,
            exec_id="stop-open",
            quantity=3,
            price=2747.5,
        )
        serious._on_ib_error(
            42,
            10148,
            "Order cannot be cancelled, state: Filled",
        )
        self.assertFalse(serious_row["management_valid"])
        self.assertEqual(
            serious_row["management_invalid_reason"],
            "PROTECTIVE_STOP_FAILURE",
        )

    def test_stop_fill_plus_external_exit_still_corrects_overcoverage(self):
        service, ib, _manager, state, row, trade, _contract, now = (
            self._protective_stop_fixture()
        )
        self._emit_protective_fill(
            trade,
            row,
            exec_id="stop-a",
            quantity=2,
            price=2747.5,
        )
        target_fill = self._execution_fill(
            "target-a",
            1,
            2735.0,
            77,
            side="BOT",
        )
        service._record_execution_fill(
            row,
            target_fill,
            order_role="TARGET_1_5R",
        )
        service._recompute_execution_accounting(row)
        row["current_position_quantity"] = (
            service._remaining_position_from_execution_ledger(row)
        )
        ib.emit_stop_modify_status = False
        corrected = service._emergency_cap_protective_stop(
            state,
            row,
            trade,
            now,
            reason="TARGET_FILL",
        )
        self.assertTrue(corrected)
        self.assertEqual(row["current_position_quantity"], 2)
        self.assertEqual(int(trade.order.totalQuantity), 4)
        self.assertEqual(int(trade.orderStatus.remaining), 2)
        self.assertEqual(len(ib.orders), 1)
        self.assertEqual(
            sum(
                event["event_type"] == "CRITICAL_POSITION_STOP_MISMATCH"
                for event in state["events"]
            ),
            1,
        )

    def test_orphan_stop_is_cancelled_but_terminal_stop_is_never_touched(self):
        service, ib, manager, state, row, trade, _contract, now = (
            self._protective_stop_fixture()
        )
        row["current_position_quantity"] = 0
        service._cancel_protective_stop(
            manager,
            state,
            row,
            now,
            reason="NON_STOP_EXIT_POSITION_FLAT",
        )
        self.assertEqual(ib.cancel_requests, [42])

        terminal, terminal_ib, terminal_manager, terminal_state, terminal_row, terminal_trade, _contract, terminal_now = (
            self._protective_stop_fixture()
        )
        terminal_row["current_position_quantity"] = 0
        terminal_row["protective_stop_status"] = "STOP_FILLED"
        terminal_row["protective_stop_broker_status"] = "Filled"
        terminal_trade.orderStatus.status = "Filled"
        terminal._cancel_protective_stop(
            terminal_manager,
            terminal_state,
            terminal_row,
            terminal_now,
            reason="LATE_CANCEL_ATTEMPT",
        )
        terminal._emergency_cap_protective_stop(
            terminal_state,
            terminal_row,
            terminal_trade,
            terminal_now,
            reason="LATE_RESIZE_ATTEMPT",
        )
        self.assertEqual(terminal_ib.cancel_requests, [])
        self.assertEqual(len(terminal_ib.orders), 0)
        self.assertEqual(terminal_row["protective_stop_status"], "STOP_FILLED")

    def test_stop_fill_grace_expiry_cancels_true_residual_working_stop_once(self):
        service, ib, manager, state, row, trade, contract, _now = (
            self._protective_stop_fixture()
        )
        self._emit_protective_fill(
            trade,
            row,
            exec_id="stop-a",
            quantity=3,
            price=2747.5,
        )
        row["current_position_quantity"] = 0
        deadline = pd.to_datetime(
            row["protective_stop_reconciliation_deadline"]
        ).to_pydatetime()
        after_grace = deadline + timedelta(seconds=1)

        async def expire_twice():
            for _ in range(2):
                await service._synchronize_protective_stop(
                    manager,
                    state,
                    row,
                    contract,
                    after_grace,
                    reason="STOP_FILLING_FLAT_RECONCILIATION",
                    desired_quantity=0,
                )

        asyncio.run(expire_twice())
        self.assertEqual(ib.cancel_requests, [42])

    def test_stop_correction_signature_circuit_breaker_is_bounded(self):
        service, _ib, _manager, _state, row, _trade, _contract, now = (
            self._protective_stop_fixture()
        )
        claims = sum(
            service._claim_protective_stop_correction(
                row,
                "42|RESIZE|2|2747.4|BROKER_RECONCILIATION",
                now,
            )
            for _ in range(500)
        )
        self.assertEqual(claims, 1)
        self.assertTrue(
            service._claim_protective_stop_correction(
                row,
                "42|RESIZE|1|2747.4|BROKER_RECONCILIATION",
                now,
            )
        )
        self.assertTrue(
            service._claim_protective_stop_correction(
                row,
                "42|RESIZE|1|2747.4|BROKER_RECONCILIATION",
                now
                + timedelta(
                    seconds=(
                        service.config.futures_orb_protective_stop_ack_timeout_seconds
                        + 0.1
                    )
                ),
            )
        )

    def test_mes_three_execution_stop_pattern_closes_once_without_failure(self):
        service, ib, _manager, state, row, trade, _contract, _now = (
            self._protective_stop_fixture(
                quantity=4,
                symbol="MES",
                direction="SHORT",
            )
        )
        self._emit_protective_fill(
            trade,
            row,
            exec_id="mes-stop-a",
            quantity=2,
            price=7789.75,
        )
        self._emit_protective_fill(
            trade,
            row,
            exec_id="mes-stop-b",
            quantity=1,
            price=7797.50,
        )
        row["current_position_quantity"] = 0
        self._emit_protective_fill(
            trade,
            row,
            exec_id="mes-stop-c",
            quantity=1,
            price=7797.50,
        )
        self.assertEqual(row["protective_stop_status"], "STOP_FILLED")
        self.assertEqual(row["status"], "CLOSED_STOP_FILLED")
        self.assertTrue(row["management_valid"])
        self.assertEqual(ib.cancel_requests, [])
        self.assertEqual(
            sum(
                event["event_type"] == "PROTECTIVE_STOP_FILL_STARTED"
                for event in state["events"]
            ),
            1,
        )
        self.assertEqual(
            sum(
                event["event_type"] == "PROTECTIVE_STOP_FILLED"
                for event in state["events"]
            ),
            1,
        )
        self.assertFalse(
            any(
                event["event_type"] == "CRITICAL_PROTECTIVE_STOP_FAILURE"
                for event in state["events"]
            )
        )

    def test_target_close_uses_pending_then_cancelled_stop_lifecycle(self):
        service, ib, _manager, state, row, trade, _contract, _now = (
            self._flat_stop_cancel_fixture()
        )
        self.assertEqual(row["protective_stop_status"], "STOP_CANCEL_PENDING")
        self.assertEqual(ib.cancel_requests, [42])

        trade.orderStatus.status = "PendingCancel"
        trade.statusEvent.emit(trade)
        self.assertEqual(row["protective_stop_status"], "STOP_CANCEL_PENDING")
        trade.orderStatus.status = "Cancelled"
        trade.statusEvent.emit(trade)
        trade.cancelledEvent.emit(trade)

        self.assertEqual(row["protective_stop_status"], "STOP_CANCELLED")
        self.assertTrue(row["management_valid"])
        self.assertFalse(
            any(
                event["event_type"] == "CRITICAL_PROTECTIVE_STOP_FAILURE"
                for event in state["events"]
            )
        )

    def test_error_10148_pending_cancel_is_benign_and_deduplicated(self):
        service, ib, _manager, state, row, _trade, _contract, _now = (
            self._flat_stop_cancel_fixture()
        )
        for _ in range(10):
            service._on_ib_error(
                42,
                10148,
                "Order cannot be cancelled, state: PendingCancel",
            )
        self.assertEqual(row["protective_stop_status"], "STOP_CANCEL_PENDING")
        self.assertEqual(ib.cancel_requests, [42])
        self.assertTrue(row["management_valid"])
        self.assertEqual(
            sum(
                event["event_type"] == "BENIGN_STOP_CANCEL_RACE"
                for event in state["events"]
            ),
            1,
        )

    def test_error_10148_after_cancelled_is_benign(self):
        service, _ib, _manager, state, row, trade, _contract, _now = (
            self._flat_stop_cancel_fixture()
        )
        trade.orderStatus.status = "Cancelled"
        trade.statusEvent.emit(trade)
        service._on_ib_error(
            42,
            10148,
            "Order cannot be cancelled, state: Cancelled",
        )
        self.assertEqual(row["protective_stop_status"], "STOP_CANCELLED")
        self.assertTrue(row["management_valid"])
        self.assertTrue(
            any(
                event["event_type"] == "BENIGN_STOP_CANCEL_RACE"
                for event in state["events"]
            )
        )

    def test_error_202_after_intentional_flat_cancel_confirms_retirement(self):
        service, _ib, _manager, state, row, _trade, _contract, _now = (
            self._flat_stop_cancel_fixture()
        )
        service._on_ib_error(42, 202, "Order Canceled - reason:")
        self.assertEqual(row["protective_stop_status"], "STOP_CANCELLED")
        self.assertEqual(row["protective_stop_broker_status"], "Cancelled")
        self.assertTrue(row["management_valid"])
        self.assertFalse(
            any(
                event["event_type"] == "PROTECTIVE_STOP_REJECTED"
                for event in state["events"]
            )
        )

    def test_unexpected_error_202_while_position_open_is_critical(self):
        service, _ib, _manager, state, row, _trade, _contract, _now = (
            self._protective_stop_fixture(quantity=2)
        )
        service._on_ib_error(42, 202, "Order Canceled - reason:")
        self.assertFalse(row["management_valid"])
        self.assertEqual(row["management_invalid_reason"], "PROTECTIVE_STOP_FAILURE")
        self.assertTrue(
            any(
                event["event_type"] == "CRITICAL_PROTECTIVE_STOP_FAILURE"
                for event in state["events"]
            )
        )

    def test_unexpected_cancelled_status_while_position_open_is_critical(self):
        service, _ib, _manager, state, row, trade, _contract, _now = (
            self._protective_stop_fixture(quantity=3)
        )
        trade.orderStatus.status = "Cancelled"
        trade.statusEvent.emit(trade)
        self.assertFalse(row["management_valid"])
        self.assertEqual(row["protective_stop_status"], "STOP_CANCELLED")
        self.assertTrue(
            any(
                event["event_type"] == "CRITICAL_PROTECTIVE_STOP_FAILURE"
                for event in state["events"]
            )
        )

    def test_pending_cancel_is_stable_across_500_reconciliation_cycles(self):
        service, ib, manager, state, row, trade, contract, now = (
            self._flat_stop_cancel_fixture()
        )
        trade.orderStatus.status = "PendingCancel"

        async def reconcile_many_times():
            for _ in range(500):
                await service._synchronize_protective_stop(
                    manager,
                    state,
                    row,
                    contract,
                    now,
                    reason="BROKER_RECONCILIATION",
                )

        asyncio.run(reconcile_many_times())
        self.assertEqual(ib.cancel_requests, [42])
        self.assertEqual(row["protective_stop_status"], "STOP_CANCEL_PENDING")
        self.assertLessEqual(
            sum(
                event["event_type"] == "POSITION_STOP_RECONCILIATION"
                for event in state["events"]
            ),
            2,
        )
        self.assertFalse(
            any(
                event["event_type"] == "CRITICAL_POSITION_STOP_MISMATCH"
                for event in state["events"]
            )
        )

    def test_cancel_timeout_retries_are_bounded_without_event_flood(self):
        service, ib, manager, state, row, trade, contract, now = (
            self._flat_stop_cancel_fixture()
        )
        service.config = replace(
            service.config,
            futures_orb_protective_stop_cancel_ack_timeout_seconds=0.0,
            futures_orb_protective_stop_max_retries=1,
        )
        trade.orderStatus.status = "Submitted"

        async def reconcile_many_times():
            for _ in range(500):
                await service._synchronize_protective_stop(
                    manager,
                    state,
                    row,
                    contract,
                    now + timedelta(seconds=10),
                    reason="BROKER_RECONCILIATION",
                )

        asyncio.run(reconcile_many_times())
        self.assertEqual(ib.cancel_requests, [42, 42])
        self.assertEqual(row["protective_stop_status"], "STOP_CANCEL_FAILED")
        self.assertEqual(
            sum(
                event["event_type"] == "CRITICAL_ORPHAN_STOP_CANCEL_FAILURE"
                for event in state["events"]
            ),
            1,
        )

    def test_cancel_succeeds_after_one_bounded_retry(self):
        service, ib, manager, state, row, trade, contract, now = (
            self._flat_stop_cancel_fixture()
        )
        service.config = replace(
            service.config,
            futures_orb_protective_stop_cancel_ack_timeout_seconds=0.0,
            futures_orb_protective_stop_max_retries=2,
        )
        trade.orderStatus.status = "Submitted"
        asyncio.run(
            service._synchronize_protective_stop(
                manager,
                state,
                row,
                contract,
                now + timedelta(seconds=10),
                reason="BROKER_RECONCILIATION",
            )
        )
        self.assertEqual(ib.cancel_requests, [42, 42])
        trade.orderStatus.status = "Cancelled"
        trade.statusEvent.emit(trade)
        self.assertEqual(row["protective_stop_status"], "STOP_CANCELLED")
        self.assertTrue(row["management_valid"])

    def test_flat_orphan_stop_still_initiates_cancellation(self):
        _service, ib, _manager, state, row, _trade, _contract, _now = (
            self._flat_stop_cancel_fixture()
        )
        self.assertEqual(ib.cancel_requests, [42])
        self.assertEqual(row["protective_stop_status"], "STOP_CANCEL_PENDING")
        self.assertTrue(
            any(
                event["event_type"] == "PROTECTIVE_STOP_CANCEL_REQUESTED"
                for event in state["events"]
            )
        )

    def test_stale_submitted_callback_cannot_resurrect_cancelled_stop(self):
        service, _ib, _manager, state, row, trade, _contract, _now = (
            self._flat_stop_cancel_fixture()
        )
        service._on_ib_error(42, 202, "Order Canceled - reason:")
        trade.orderStatus.status = "Submitted"
        trade.statusEvent.emit(trade)
        self.assertEqual(row["protective_stop_status"], "STOP_CANCELLED")
        self.assertEqual(row["protective_stop_quantity"], 0)
        self.assertEqual(
            sum(
                event["event_type"] == "STALE_PROTECTIVE_STOP_CALLBACK_IGNORED"
                for event in state["events"]
            ),
            1,
        )

    def test_full_target_cancel_race_sequence_remains_management_valid(self):
        service, ib, _manager, state, row, trade, _contract, _now = (
            self._flat_stop_cancel_fixture()
        )
        trade.orderStatus.status = "PendingCancel"
        trade.statusEvent.emit(trade)
        service._on_ib_error(
            42,
            10148,
            "Order cannot be cancelled, state: PendingCancel",
        )
        service._on_ib_error(42, 202, "Order Canceled - reason:")
        trade.orderStatus.status = "Cancelled"
        trade.statusEvent.emit(trade)
        trade.cancelledEvent.emit(trade)
        service._on_ib_error(
            42,
            10148,
            "Order cannot be cancelled, state: Cancelled",
        )

        self.assertEqual(ib.cancel_requests, [42])
        self.assertEqual(row["protective_stop_status"], "STOP_CANCELLED")
        self.assertEqual(row["status"], "CLOSED_BY_TARGET")
        self.assertTrue(row["management_valid"])
        self.assertFalse(
            any(
                event["event_type"] in {
                    "PROTECTIVE_STOP_REJECTED",
                    "CRITICAL_PROTECTIVE_STOP_FAILURE",
                }
                for event in state["events"]
            )
        )

    def test_partial_entry_acknowledges_old_revision_then_protects_late_fills(self):
        async def scenario(first, final, budget, expected_position, expected_reduction):
            service, ib, manager, state, row, _stop, contract, now = (
                self._protective_stop_fixture(quantity=first, direction="LONG", symbol="MES")
            )
            service.config = replace(
                service.config, output_dir=Path(temporary),
                futures_orb_protective_stop_ack_timeout_seconds=0,
            )
            service._cycle_state_path = Path(temporary) / "state.json"
            ib.open_trades.clear()
            service._broker_open_trades.clear()
            row.update({
                "contracts_requested": final, "entry_order_id": 90,
                "entry_filled_quantity": 0, "original_entry_filled_quantity": 0,
                "current_position_quantity": 0, "protective_stop_order_id": None,
                "protective_stop_status": "STOP_NOT_SUBMITTED",
                "broker_protection_active": False, "initial_broker_stop_price": 100,
                "initial_stop_price": 100, "minimum_tick": 0.25, "runner_current_stop": 100,
                "calculated_trade_risk_budget": budget, "entry_status": "Submitted",
            })
            order = _OrderFactory().market("BUY", final, account="DU_DEMO_FIXTURE_1", order_ref="test|ENTRY")
            order.orderId = 90
            entry = _FakeTrade(contract, order, "Submitted", first, 110)
            fill = self._execution_fill("first", first, 110, 90, side="BOT")
            entry.fills.append(fill)
            service._attach_trade_events(entry, row, state, "ENTRY")
            place_order = ib.placeOrder
            activated = []

            def place_with_later_entry_fill(contract, order):
                placed = place_order(contract, order)
                if order.orderType == "STP" and not activated:
                    activated.append(placed)
                    late = self._execution_fill("late", final - first, 110, 90, side="BOT")
                    entry.fills.append(late)
                    ib.positions["MES"] = final
                    # Execution arrives before the aggregate Filled status.
                    entry.fillEvent.emit(entry, late)
                    entry.fillEvent.emit(entry, late)
                    entry.orderStatus.filled = final
                    entry.orderStatus.status = "Filled"
                return placed

            ib.placeOrder = place_with_later_entry_fill
            await service._wait_for_entry_fills(manager, state, row, entry, contract, "DU_DEMO_FIXTURE_1", now)
            self.assertEqual(row["original_entry_filled_quantity"], final)
            self.assertEqual(row["entry_execution_count"], 2)
            self.assertEqual(row["current_position_quantity"], expected_position)
            self.assertEqual(row["protective_stop_quantity"], expected_position)
            self.assertTrue(row["management_valid"])
            self.assertTrue(row["post_fill_risk_check_completed"])
            self.assertEqual(row["risk_reduction_quantity"], expected_reduction)
            kinds = [event["event_type"] for event in state["events"]]
            self.assertIn("PROTECTION_SYNC_REQUIRED", kinds)
            self.assertNotIn("PROTECTIVE_STOP_UNCONFIRMED", kinds)
            self.assertNotIn("UNPROTECTED_ENTRY_EXIT", kinds)

        with tempfile.TemporaryDirectory() as temporary:
            asyncio.run(scenario(4, 5, 201, 4, 1))
            asyncio.run(scenario(1, 3, 200, 3, 0))

    def test_prior_emergency_exits_do_not_reduce_original_quantity_again(self):
        for current, budget in [(1, 201), (2, 200), (3, 175), (0, 175)]:
            with self.subTest(current=current):
                service, ib, manager, state, row, _stop, contract, now = (
                    self._protective_stop_fixture(quantity=max(1, current), direction="LONG")
                )
                row.update({
                    "entry_average_fill_price": 110, "initial_broker_stop_price": 100,
                    "calculated_trade_risk_budget": budget, "current_position_quantity": current,
                    "entry_filled_quantity": 5, "original_entry_filled_quantity": 5,
                    "execution_fills_by_exec_id": {
                        "emergency": {"quantity": 5 - current, "order_role": "UNPROTECTED_ENTRY_EXIT"},
                    },
                })
                asyncio.run(service._enforce_post_fill_risk_compliance(
                    manager, state, row, contract, "DU_DEMO_FIXTURE_1", now,
                ))
                self.assertEqual(row["current_position_quantity"], current)
                self.assertEqual(ib.orders, [])
                self.assertNotEqual(row["management_invalid_reason"], "POST_FILL_NO_COMPLIANT_QUANTITY")
                if current:
                    self.assertEqual(row["actual_filled_risk_before_resize"], 250)
                    self.assertEqual(row["actual_retained_initial_risk"], 50 * current)

    def test_pending_emergency_exit_reserves_the_position(self):
        service, ib, manager, state, row, _stop, contract, now = self._protective_stop_fixture()
        row["_pending_exit_ref"] = "ORB|UNPROTECTED_ENTRY_EXIT"
        row["calculated_trade_risk_budget"] = 0
        asyncio.run(service._enforce_post_fill_risk_compliance(
            manager, state, row, contract, "DU_DEMO_FIXTURE_1", now,
        ))
        self.assertEqual(asyncio.run(service._submit_exit(
            manager, state, row, contract, 5, "TARGET_1_5R", now,
        )), 0)
        self.assertEqual(ib.orders, [])

    def test_restart_waits_for_terminal_broker_evidence_of_pending_exit(self):
        service, ib, manager, state, row, _stop, contract, now = self._protective_stop_fixture()
        order = _OrderFactory().market("BUY", 2, account="DU_DEMO_FIXTURE_1", order_ref="ORB|pending-exit")
        order.orderId = 80
        pending = _FakeTrade(contract, order, "Submitted")
        ib.open_trades.append(pending)
        row.update({
            "broker_exit_refs": {"UNPROTECTED_ENTRY_EXIT": order.orderRef},
            "_pending_exit_ref": order.orderRef, "_pending_exit_quantity": 2,
        })
        state = json.loads(json.dumps(state))
        row = state["trades"][row["trade_id"]]
        service._active_state = state
        asyncio.run(service.reconcile(manager, state, {"M2K": contract}, now))
        self.assertEqual(row["_pending_exit_ref"], order.orderRef)
        asyncio.run(service._manage_existing(manager, state, {"M2K": contract}, {}, now))
        self.assertFalse(any(trade.order.orderType == "MKT" for trade in ib.orders))
        pending.orderStatus.status = "Cancelled"
        ib.open_trades.remove(pending)

        async def completed_orders(apiOnly):
            return [pending]

        ib.reqCompletedOrdersAsync = completed_orders
        asyncio.run(service.reconcile(manager, state, {"M2K": contract}, now))
        self.assertNotIn("_pending_exit_ref", row)
        self.assertEqual(row["current_position_quantity"], 5)

    def test_signals_cannot_execute_against_another_contract(self):
        service, ib, manager, state, _row, _stop, _contract, now = (
            self._protective_stop_fixture(symbol="MES")
        )
        contract = SimpleNamespace(symbol="MES", conId=456, localSymbol="MESH7",
                                   lastTradeDateOrContractMonth="20270319", secType="FUT")
        plan = self._plan("MES", "MESZ6", "old-contract")
        plan["contract_con_id"] = 123
        state["reconciliation_ok"] = True
        asyncio.run(service._process_new_candidates(
            manager, state, pd.DataFrame([plan]), {"MES": contract}, now,
        ))
        self.assertTrue(any(
            row.get("skip_reason") == "SIGNAL_CONTRACT_MISMATCH"
            for row in state["trades"].values()
        ))
        self.assertEqual(ib.orders, [])

    def test_restart_reconciles_completed_reduction_before_sizing_the_stop(self):
        service, ib, manager, state, row, stop, contract, now = (
            self._protective_stop_fixture(quantity=5, direction="LONG")
        )
        order_ref = "ORB|lost-reduction"
        row.update({
            "broker_exit_refs": {"POST_FILL_RISK_REDUCTION": order_ref},
            "_pending_exit_ref": order_ref, "_pending_exit_quantity": 2,
            "entry_average_fill_price": 2750, "initial_broker_stop_price": 2740,
            "calculated_trade_risk_budget": 155,
        })
        exit_fill = self._execution_fill("reduced", 2, 2751, 80, side="SLD")
        exit_fill.execution.orderRef = order_ref

        async def executions():
            return [exit_fill]

        ib.reqExecutionsAsync = executions
        ib.positions["M2K"] = 3
        state = json.loads(json.dumps(state))
        service._active_state = state
        row = state["trades"][row["trade_id"]]
        asyncio.run(service.reconcile(manager, state, {"M2K": contract}, now))
        self.assertNotIn("_pending_exit_ref", row)
        self.assertEqual(row["current_position_quantity"], 3)
        self.assertEqual(stop.order.totalQuantity, 3)
        asyncio.run(service._enforce_post_fill_risk_compliance(
            manager, state, row, contract, "DU_DEMO_FIXTURE_1", now,
        ))
        self.assertEqual(row["risk_reduction_quantity"], 2)
        self.assertEqual(row["execution_retained_quantity"], 3)
        self.assertFalse(any(trade.order.orderType == "MKT" for trade in ib.orders))

    def test_old_contract_is_recovered_by_conid_and_not_replaced_by_new_month(self):
        service, ib, manager, state, row, stop, _contract, now = (
            self._protective_stop_fixture(symbol="MES", direction="LONG", quantity=2)
        )
        old = SimpleNamespace(symbol="MES", conId=123, localSymbol="MESZ6",
                              lastTradeDateOrContractMonth="20261218", secType="FUT")
        new = SimpleNamespace(symbol="MES", conId=456, localSymbol="MESH7",
                              lastTradeDateOrContractMonth="20270319", secType="FUT")
        stop.contract = old
        row.update(contract_con_id=123, local_symbol="MESZ6", contract_month="20261218")
        row["protective_stop_quantity"] = 3
        stop.order.totalQuantity = 3

        async def positions():
            return [SimpleNamespace(account="DU_DEMO_FIXTURE_1", contract=old, position=2)]

        ib.reqPositionsAsync = positions
        asyncio.run(service.reconcile(manager, state, {"MES": new}, now))
        self.assertEqual(row["contract_con_id"], 123)
        self.assertEqual(row["protective_stop_quantity"], 2)
        self.assertIs(service._management_contract(row, {"MES": new}), old)
        self.assertTrue(all(item.contract.conId == 123 for item in ib.orders))
        self.assertFalse(row["management_valid"])

    def test_working_stop_uses_unique_fills_when_status_remaining_lags(self):
        service, ib, _manager, state, row, stop, _contract, now = (
            self._protective_stop_fixture(quantity=4)
        )
        for exec_id, quantity in (("stop-a", 2), ("stop-b", 1)):
            fill = self._execution_fill(exec_id, quantity, 2747.5, 42)
            stop.fills.append(fill)
            stop.orderStatus.filled = 2
            stop.orderStatus.remaining = 2
            stop.fillEvent.emit(stop, fill)
        self.assertEqual(row["current_position_quantity"], 1)
        self.assertTrue(service._emergency_cap_protective_stop(
            state, row, stop, now, reason="STOP_PARTIAL_FILL",
        ))
        self.assertEqual(ib.orders, [])
        self.assertTrue(row["management_valid"])

    def test_late_entry_fill_after_stop_exit_reopens_only_one_contract(self):
        service, ib, _manager, state, row, stop, contract, _now = (
            self._protective_stop_fixture(quantity=2)
        )
        order = _OrderFactory().market("SELL", 4, account="DU_DEMO_FIXTURE_1", order_ref="test|ENTRY")
        order.orderId = 90
        entry = _FakeTrade(contract, order, "Submitted", 2, 2750)
        row.update(entry_order_id=90, entry_status="Submitted")
        entry.fills.append(self._execution_fill("entry-first", 2, 2750, 90, side="SLD"))
        service._attach_trade_events(entry, row, state, "ENTRY")
        service._remember_broker_trade(entry)
        ib.open_trades.append(entry)
        self._emit_protective_fill(stop, row, exec_id="stop-closed", quantity=2,
                                   price=2747.5, terminal=True)
        self.assertEqual(ib.cancel_requests, [90])
        late = self._execution_fill("entry-late", 1, 2751, 90, side="SLD")
        entry.fills.append(late)
        entry.fillEvent.emit(entry, late)
        entry.fillEvent.emit(entry, late)
        self.assertEqual(row["current_position_quantity"], 1)
        self.assertEqual(row["entry_filled_quantity"], 3)
        self.assertFalse(row["post_fill_risk_check_completed"])
        self.assertEqual(row["status"], "ACTIVE")

    def test_restart_matches_previous_session_ledger_to_working_old_stop(self):
        service, ib, manager, prior, row, stop, _contract, _now = (
            self._protective_stop_fixture(symbol="MES", direction="LONG", quantity=2)
        )
        row.update(date="2026-12-17", local_symbol="MESZ6", contract_month="20261218")
        old = SimpleNamespace(symbol="MES", conId=123, localSymbol="MESZ6",
                              lastTradeDateOrContractMonth="20261218", secType="FUT")
        new = SimpleNamespace(symbol="MES", conId=456, localSymbol="MESH7",
                              lastTradeDateOrContractMonth="20270319", secType="FUT")
        stop.contract = old
        row["contract_con_id"] = 123
        prior["date"] = "2026-12-17"

        async def positions():
            return [SimpleNamespace(account="DU_DEMO_FIXTURE_1", contract=old, position=2)]

        ib.reqPositionsAsync = positions
        now = datetime(2026, 12, 18, 10, 0, tzinfo=EASTERN)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            previous_path = root / "data_20261217" / "futures_orb_execution_state_20261217.json"
            service._save_state(previous_path, prior)
            original = previous_path.read_bytes()
            service._cycle_state_path = root / "data_20261218" / "futures_orb_execution_state_20261218.json"
            state = service._load_state(service._cycle_state_path, now)
            service._active_state = state
            asyncio.run(service.reconcile(manager, state, {"MES": new}, now))
            recovered = state["trades"][row["trade_id"]]
            self.assertEqual(recovered["carried_from_session"], "2026-12-17")
            self.assertEqual(recovered["contract_con_id"], 123)
            self.assertEqual(service._submitted_trade_count(state), 0)
            self.assertEqual(ib.orders, [])
            self.assertEqual(previous_path.read_bytes(), original)

    def test_risk_sizing_uses_tick_normalized_broker_stop(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(
                    self._config(base),
                    futures_orb_require_margin_check=False,
                )
                ib = _FakeIB((10608.70,))
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                plan = self._plan("MES", "MESZ6", "normalized-risk")
                plan.update(
                    {
                        "direction": "SHORT",
                        "entry_price": 7861.0,
                        "stop_price": 7867.4625,
                    }
                )
                plan_path = base / "futures_orb_execution_candidates_20261002.csv"
                pd.DataFrame([plan]).to_csv(plan_path, index=False)
                evaluation_time = datetime(2026, 10, 2, 9, 49, tzinfo=EASTERN)
                service = FuturesORBExecutionService(
                    config,
                    order_factory=_OrderFactory(),
                    clock=lambda: evaluation_time,
                )
                await service.process_cycle(
                    manager,
                    plan_path=plan_path,
                    qualified_contracts={
                        "MES": SimpleNamespace(
                            symbol="MES",
                            minimum_tick=0.25,
                            contract=SimpleNamespace(symbol="MES"),
                        )
                    },
                    bars_by_signal_id={},
                    as_of=evaluation_time,
                )
                ledger = pd.read_csv(
                    base / "futures_orb_executed_trades_20261002.csv"
                )
                return ledger.iloc[0]

        row = asyncio.run(run())
        self.assertEqual(float(row["raw_strategy_stop_price"]), 7867.4625)
        self.assertEqual(float(row["initial_broker_stop_price"]), 7867.50)
        self.assertEqual(float(row["minimum_tick"]), 0.25)
        self.assertEqual(float(row["risk_dollars_per_contract"]), 32.5)
        self.assertEqual(int(row["contracts_requested"]), 6)

    def test_stop_is_not_active_until_broker_acknowledges_it(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(
                    self._config(base),
                    futures_orb_protective_stop_ack_timeout_seconds=1.0,
                )
                ib = _FakeIB(stop_initial_status="PendingSubmit")
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                service = FuturesORBExecutionService(
                    config, order_factory=_OrderFactory()
                )
                state = {"trades": {}, "events": []}
                row = self._active_stop_row()
                state["trades"][row["trade_id"]] = row
                service._active_state = state
                task = asyncio.create_task(
                    service._ensure_protective_stop(
                        manager,
                        state,
                        row,
                        SimpleNamespace(symbol="MES"),
                        "DU_DEMO_FIXTURE_1",
                        5,
                        7867.4625,
                        datetime(2026, 10, 12, 9, 50, tzinfo=EASTERN),
                    )
                )
                await asyncio.sleep(0)
                before = (
                    row["protective_stop_status"],
                    row["broker_protection_active"],
                )
                trade = ib.open_trades[0]
                trade.orderStatus.status = "PreSubmitted"
                trade.statusEvent.emit(trade)
                result = await task
                return before, result, row, state

        before, result, row, state = asyncio.run(run())
        self.assertEqual(before, ("STOP_SUBMITTED", False))
        self.assertTrue(result)
        self.assertEqual(row["protective_stop_status"], "STOP_ACTIVE")
        self.assertTrue(row["broker_protection_active"])
        self.assertEqual(float(row["current_active_stop_price"]), 7867.50)
        self.assertEqual(
            sum(
                event["event_type"] == "PROTECTIVE_STOP_ACTIVE"
                for event in state["events"]
            ),
            1,
        )

    def test_stop_modification_timeout_reconciles_matching_broker_order(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                config = replace(
                    self._config(Path(temporary)),
                    futures_orb_protective_stop_ack_timeout_seconds=0.0,
                )
                ib = _FakeIB(emit_stop_modify_status=False)
                manager = SimpleNamespace(ib=ib)
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                row = self._active_stop_row()
                row.update(
                    {
                        "symbol": "M2K",
                        "direction": "LONG",
                        "minimum_tick": 0.10,
                        "current_position_quantity": 2,
                    }
                )
                state = {"trades": {row["trade_id"]: row}, "events": []}
                service._active_state = state
                contract = SimpleNamespace(symbol="M2K", conId=1234)
                now = datetime(2026, 10, 15, 10, 42, tzinfo=EASTERN)
                await service._ensure_protective_stop(
                    manager, state, row, contract, "DU_DEMO_FIXTURE_1", 2, 2748.0, now
                )
                result = await service._ensure_protective_stop(
                    manager,
                    state,
                    row,
                    contract,
                    "DU_DEMO_FIXTURE_1",
                    2,
                    2755.6999999999994,
                    now,
                    request_reason="BREAKEVEN_AFTER_1_5R",
                )
                return result, row, state

        result, row, state = asyncio.run(run())
        self.assertTrue(result)
        self.assertEqual(row["protective_stop_status"], "STOP_ACTIVE")
        self.assertEqual(row["protective_stop_ack_source"], "BROKER_RECONCILIATION")
        self.assertEqual(row["current_active_stop_price"], 2755.70)
        self.assertFalse(
            any(
                event["event_type"] in {
                    "PROTECTIVE_STOP_REJECTED",
                    "CRITICAL_PROTECTIVE_STOP_FAILURE",
                }
                for event in state["events"]
            )
        )

    def test_stop_modification_timeout_rejects_mismatched_broker_state(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                config = replace(
                    self._config(Path(temporary)),
                    futures_orb_protective_stop_ack_timeout_seconds=0.0,
                )
                ib = _FakeIB(
                    emit_stop_modify_status=False,
                    stop_modify_reported_price=2748.0,
                )
                manager = SimpleNamespace(ib=ib)
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                row = self._active_stop_row()
                row.update(
                    {
                        "symbol": "M2K",
                        "direction": "LONG",
                        "minimum_tick": 0.10,
                        "current_position_quantity": 2,
                    }
                )
                state = {"trades": {row["trade_id"]: row}, "events": []}
                service._active_state = state
                contract = SimpleNamespace(symbol="M2K", conId=1234)
                now = datetime(2026, 10, 15, 10, 42, tzinfo=EASTERN)
                await service._ensure_protective_stop(
                    manager, state, row, contract, "DU_DEMO_FIXTURE_1", 2, 2748.0, now
                )
                result = await service._ensure_protective_stop(
                    manager, state, row, contract, "DU_DEMO_FIXTURE_1", 2, 2755.70, now
                )
                return result, row, state

        result, row, state = asyncio.run(run())
        self.assertFalse(result)
        self.assertEqual(row["protective_stop_status"], "STOP_ACK_UNCONFIRMED")
        self.assertFalse(
            any(
                event["event_type"] == "PROTECTIVE_STOP_REJECTED"
                for event in state["events"]
            )
        )
        self.assertTrue(
            any(
                event["event_type"] == "PROTECTIVE_STOP_UNCONFIRMED"
                for event in state["events"]
            )
        )

    def test_old_stop_revision_cannot_confirm_newer_requested_price(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        row = self._active_stop_row()
        row.update(
            {
                "symbol": "M2K",
                "direction": "LONG",
                "minimum_tick": 0.10,
                "current_position_quantity": 1,
                "protective_stop_generation": 11,
                "_protective_stop_pending_generation": 11,
                "_protective_stop_pending_order_id": 44,
                "_protective_stop_pending_expected_quantity": 1,
                "_protective_stop_pending_expected_price": 2767.20,
                "_protective_stop_pending_allows_undercoverage": False,
            }
        )
        order = _OrderFactory().stop(
            "SELL", 1, 2755.70, account="DU_DEMO_FIXTURE_1", order_ref="stop"
        )
        order.orderId = 44
        trade = _FakeTrade(SimpleNamespace(symbol="M2K"), order, "Submitted")
        state = {"trades": {row["trade_id"]: row}, "events": []}
        now = datetime(2026, 10, 15, 10, 50, tzinfo=EASTERN)

        self.assertFalse(service._activate_protective_stop(state, row, trade, 10, now))
        self.assertFalse(service._activate_protective_stop(state, row, trade, 11, now))
        self.assertNotEqual(row.get("protective_stop_acknowledged_generation"), 11)
        trade.order.auxPrice = 2767.20
        self.assertTrue(service._activate_protective_stop(state, row, trade, 11, now))

    def test_error_110_rejection_opens_guard_against_duplicate_stop(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(
                    self._config(base),
                    futures_orb_protective_stop_max_retries=2,
                )
                ib = _FakeIB()
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                service = FuturesORBExecutionService(
                    config, order_factory=_OrderFactory()
                )
                row = self._active_stop_row()
                state = {"trades": {row["trade_id"]: row}, "events": []}
                service._active_state = state
                first = await service._ensure_protective_stop(
                    manager,
                    state,
                    row,
                    SimpleNamespace(symbol="MES"),
                    "DU_DEMO_FIXTURE_1",
                    5,
                    7867.4625,
                    datetime(2026, 10, 12, 9, 50, tzinfo=EASTERN),
                )
                stop_order_id = int(row["protective_stop_order_id"])
                service._on_ib_error(
                    stop_order_id,
                    110,
                    "The price does not conform to the minimum price variation.",
                    SimpleNamespace(symbol="MES"),
                )
                orders_after_rejection = len(ib.orders)
                second = await service._ensure_protective_stop(
                    manager,
                    state,
                    row,
                    SimpleNamespace(symbol="MES"),
                    "DU_DEMO_FIXTURE_1",
                    5,
                    7867.4625,
                    datetime(2026, 10, 12, 9, 51, tzinfo=EASTERN),
                )
                return (
                    first,
                    second,
                    orders_after_rejection,
                    len(ib.orders),
                    row,
                    state,
                )

        first, second, before, after, row, state = asyncio.run(run())
        self.assertTrue(first)
        self.assertFalse(second)
        self.assertEqual(before, after)
        self.assertEqual(row["protective_stop_status"], "STOP_REJECTED")
        self.assertFalse(row["broker_protection_active"])
        self.assertEqual(row["execution_quality_status"], "EXECUTION_VALID_BUT_MANAGEMENT_INVALID")
        self.assertEqual(
            sum(
                event["event_type"] == "CRITICAL_PROTECTIVE_STOP_FAILURE"
                for event in state["events"]
            ),
            1,
        )

    def test_error_110_allows_one_fresh_order_after_deterministic_correction(self):
        async def run():
            config = replace(
                self._config(Path(".")),
                futures_orb_protective_stop_max_retries=2,
            )
            ib = _FakeIB()
            manager = IBDataManager(IBKRConfig(), config)
            manager.ib = ib
            service = FuturesORBExecutionService(
                config, order_factory=_OrderFactory()
            )
            row = self._active_stop_row()
            row["minimum_tick"] = 0.01
            state = {"trades": {row["trade_id"]: row}, "events": []}
            service._active_state = state
            await service._ensure_protective_stop(
                manager,
                state,
                row,
                SimpleNamespace(symbol="MES"),
                "DU_DEMO_FIXTURE_1",
                5,
                7867.4625,
                datetime(2026, 10, 12, 9, 50, tzinfo=EASTERN),
            )
            rejected_order_id = int(row["protective_stop_order_id"])
            service._on_ib_error(
                rejected_order_id,
                110,
                "The price does not conform to the minimum price variation.",
                SimpleNamespace(symbol="MES"),
            )
            row["minimum_tick"] = 0.25
            corrected = await service._ensure_protective_stop(
                manager,
                state,
                row,
                SimpleNamespace(symbol="MES"),
                "DU_DEMO_FIXTURE_1",
                5,
                7867.4625,
                datetime(2026, 10, 12, 9, 51, tzinfo=EASTERN),
            )
            return corrected, rejected_order_id, row, ib

        corrected, rejected_order_id, row, ib = asyncio.run(run())
        self.assertTrue(corrected)
        self.assertEqual(len(ib.orders), 2)
        self.assertNotEqual(row["protective_stop_order_id"], rejected_order_id)
        self.assertEqual(float(row["current_active_stop_price"]), 7867.50)
        self.assertEqual(row["protective_stop_status"], "STOP_ACTIVE")

    def test_breakeven_stop_modifies_active_or_creates_fresh_after_rejection(self):
        async def run(active):
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = self._config(base)
                ib = _FakeIB()
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                service = FuturesORBExecutionService(
                    config, order_factory=_OrderFactory()
                )
                row = self._active_stop_row()
                state = {"trades": {row["trade_id"]: row}, "events": []}
                if active:
                    original = _OrderFactory().stop(
                        "BUY", 5, 7867.5, account="DU_DEMO_FIXTURE_1", order_ref="stop"
                    )
                    original.orderId = 41
                    trade = _FakeTrade(
                        SimpleNamespace(symbol="MES"), original, "Submitted"
                    )
                    ib.open_trades.append(trade)
                    ib.orders.append(trade)
                    service._broker_open_trades = [trade]
                    row.update(
                        {
                            "protective_stop_order_id": 41,
                            "broker_stop_ref": "stop",
                            "protective_stop_status": "STOP_ACTIVE",
                            "broker_protection_active": True,
                            "current_active_stop_price": 7867.5,
                        }
                    )
                    service._attach_trade_events(
                        trade, row, state, "PROTECTIVE_STOP"
                    )
                else:
                    row.update(
                        {
                            "protective_stop_order_id": 41,
                            "broker_stop_ref": "stop",
                            "protective_stop_status": "STOP_REJECTED",
                            "broker_protection_active": False,
                        }
                    )
                row["current_position_quantity"] = 2
                old_id = row["protective_stop_order_id"]
                result = await service._ensure_protective_stop(
                    manager,
                    state,
                    row,
                    SimpleNamespace(symbol="MES"),
                    "DU_DEMO_FIXTURE_1",
                    2,
                    7861.0,
                    datetime(2026, 10, 12, 10, 38, tzinfo=EASTERN),
                    request_reason="BREAKEVEN_AFTER_1_5R",
                )
                return result, old_id, row, ib, state

        modified = asyncio.run(run(True))
        created = asyncio.run(run(False))
        self.assertTrue(modified[0])
        self.assertEqual(modified[2]["protective_stop_order_id"], modified[1])
        self.assertEqual(float(modified[2]["current_active_stop_price"]), 7861.0)
        self.assertTrue(created[0])
        self.assertNotEqual(created[2]["protective_stop_order_id"], created[1])
        self.assertEqual(float(created[2]["current_active_stop_price"]), 7861.0)
        self.assertEqual(int(created[2]["protective_stop_quantity"]), 2)

    def test_original_execution_allocations_never_shrink_with_position(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        row = self._active_stop_row()
        row.update(
            {
                "contracts_requested": 5,
                "entry_filled_quantity": 5,
                "current_position_quantity": 5,
                "entry_average_fill_price": 7861.0,
                "initial_broker_stop_price": 7867.5,
                "point_value": 5.0,
            }
        )
        service._initialize_actual_management(row)
        row["current_position_quantity"] = 2
        row["entry_filled_quantity"] = 2
        row["management_phase"] = "AFTER_1_5R"
        service._initialize_actual_management(row)
        self.assertEqual(row["entry_filled_quantity"], 5)
        self.assertEqual(row["original_entry_filled_quantity"], 5)
        self.assertEqual(row["original_target_1_5R_quantity"], 3)
        self.assertEqual(row["original_target_2R_quantity"], 1)
        self.assertEqual(row["original_runner_quantity"], 1)
        self.assertEqual(row["current_position_quantity"], 2)
        self.assertEqual(row["initial_actual_risk"], 162.5)

    def test_commissions_are_aggregated_once_by_execution_id(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        row = self._active_stop_row()
        row.update({"gross_realized_pnl": 196.25, "commission": 0.0})
        state = {"trades": {row["trade_id"]: row}, "events": []}
        now = datetime(2026, 10, 12, 15, 55, tzinfo=EASTERN)
        reports = (
            ("entry-exec", 3.05),
            ("target-exec", 1.83),
            ("eod-exec", 1.22),
            ("target-exec", 1.83),
        )
        for exec_id, commission in reports:
            fill = SimpleNamespace(
                execution=SimpleNamespace(
                    execId=exec_id,
                    orderId=1,
                    permId=2,
                    shares=1,
                    price=7861.0,
                )
            )
            service._apply_commission_report(
                state,
                row,
                fill,
                SimpleNamespace(commission=commission, currency="USD"),
                now,
                order_role="ENTRY",
            )
        self.assertAlmostEqual(row["commission"], 6.10)
        self.assertAlmostEqual(row["net_realized_pnl"], 190.15)
        self.assertAlmostEqual(row["execution_pnl"], 190.15)
        self.assertEqual(row["commission_execution_count"], 3)
        self.assertEqual(
            sum(event["event_type"] == "COMMISSION_REPORT" for event in state["events"]),
            3,
        )

    def test_management_orders_have_explicit_day_tif(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        market = service._market_order(
            "BUY",
            1,
            account="DU_DEMO_FIXTURE_1",
            order_ref="exit",
            tif="DAY",
            outside_rth=False,
        )
        stop = service._stop_order(
            "SELL",
            1,
            100.0,
            account="DU_DEMO_FIXTURE_1",
            order_ref="stop",
        )
        self.assertEqual(market.tif, "DAY")
        self.assertFalse(market.outsideRth)
        self.assertEqual(stop.tif, "DAY")
        self.assertFalse(stop.outsideRth)

    def test_october_ninth_m2k_margin_fixture_uses_canonical_day_order(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(
                    self._config(base),
                    futures_orb_require_margin_check=True,
                )
                ib = _FakeIB(what_if_mode="PASS")
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                service = FuturesORBExecutionService(
                    config,
                    order_factory=_OrderFactory(),
                    clock=lambda: datetime(
                        2026, 10, 9, 10, 8, 27, tzinfo=EASTERN
                    ),
                )
                plan = {
                    "date": "2026-10-09",
                    "symbol": "M2K",
                    "local_symbol": "M2KZ6",
                    "contract_month": "20261218",
                    "orb_window_minutes": 15,
                    "direction": "LONG",
                    "signal_id": "m2k-20261009-regression",
                    "selected_signal_time_et": "2026-10-09T10:06:00-04:00",
                    "entry_price": 2822.30,
                    "stop_price": 2816.589286,
                    "point_value": 5.0,
                }
                snapshot = IBKRAccountSnapshot(
                    account="DU_DEMO_FIXTURE_1",
                    net_liquidation=10608.70,
                    available_funds=5000.0,
                    buying_power=20000.0,
                    excess_liquidity=4500.0,
                    init_margin_requirement=1000.0,
                    maintenance_margin_requirement=800.0,
                    timestamp=pd.Timestamp(
                        "2026-10-09T10:08:27-04:00"
                    ),
                )
                risk = calculate_official_futures_orb_size(
                    net_liquidation=snapshot.net_liquidation,
                    entry_price=plan["entry_price"],
                    stop_price=plan["stop_price"],
                    point_value=plan["point_value"],
                    risk_percent_per_trade=0.02,
                    max_open_risk_percent=0.04,
                    active_open_risk=0.0,
                )
                order = service._build_futures_orb_entry_order(
                    plan, snapshot, risk
                )
                margin = await service._check_margin_feasibility(
                    manager,
                    SimpleNamespace(symbol="M2K"),
                    plan,
                    snapshot,
                    risk,
                    datetime(2026, 10, 9, 10, 8, 27, tzinfo=EASTERN),
                    trade_id=service._trade_id(plan),
                    order=order,
                )
                return ib, risk, order, margin

        ib, risk, order, margin = asyncio.run(run())
        self.assertAlmostEqual(risk.trade_risk_budget, 212.174)
        self.assertAlmostEqual(risk.risk_dollars_per_contract, 28.55357)
        self.assertEqual(risk.contracts, 7)
        self.assertAlmostEqual(risk.actual_initial_risk, 199.87499)
        self.assertAlmostEqual(risk.max_open_risk_budget, 424.348)
        self.assertEqual(order.tif, "DAY")
        self.assertFalse(order.outsideRth)
        self.assertIs(ib.what_if_orders[0], order)
        self.assertEqual(margin.status, "PASSED")
        self.assertTrue(margin.passed)
        self.assertEqual(margin.checked_quantity, 7)
        self.assertEqual(len(ib.orders), 0)

    def test_10349_is_nonfatal_when_margin_capacity_is_usable(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        snapshot = IBKRAccountSnapshot(
            account="DU_DEMO_FIXTURE_1",
            net_liquidation=10608.70,
            available_funds=5000.0,
            buying_power=20000.0,
            excess_liquidity=4500.0,
            init_margin_requirement=1000.0,
            maintenance_margin_requirement=800.0,
            timestamp=pd.Timestamp("2026-10-09T10:08:27-04:00"),
        )
        order = SimpleNamespace(
            action="BUY",
            totalQuantity=7,
            orderType="MKT",
            tif="DAY",
            outsideRth=False,
        )
        result = service._evaluate_margin_order_state(
            order_state=SimpleNamespace(
                status="PreSubmitted",
                initMarginChange="100",
                maintMarginChange="80",
                initMarginAfter="1,100",
                maintMarginAfter="880",
                equityWithLoanAfter="10,000",
                commission="2.50",
                warningText="Order TIF was set to DAY based on order preset.",
            ),
            snapshot=snapshot,
            trade_id="m2k-test",
            order=order,
            started_at=datetime(2026, 10, 9, 10, 8, 27, tzinfo=EASTERN),
            completed_at=datetime(2026, 10, 9, 10, 8, 28, tzinfo=EASTERN),
            ibkr_error_codes=(10349,),
            ibkr_error_messages=(
                "Order TIF was set to DAY based on order preset.",
            ),
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.status, "PASSED")
        self.assertEqual(result.ibkr_error_codes, (10349,))

    def test_margin_timeout_fails_closed_without_entry(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(
                    self._config(base),
                    futures_orb_require_margin_check=True,
                    futures_orb_margin_check_timeout_seconds=0.01,
                )
                ib = _FakeIB(what_if_mode="HANG")
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                plan_path = base / "futures_orb_execution_candidates_20261002.csv"
                pd.DataFrame([self._plan("MES", "MESZ6", "timeout")]).to_csv(
                    plan_path, index=False
                )
                service = FuturesORBExecutionService(
                    config, order_factory=_OrderFactory()
                )
                await service.process_cycle(
                    manager,
                    plan_path=plan_path,
                    qualified_contracts={"MES": SimpleNamespace(symbol="MES")},
                    bars_by_signal_id={},
                    as_of=datetime(2026, 10, 2, 9, 49, tzinfo=EASTERN),
                )
                ledger = pd.read_csv(
                    base / "futures_orb_executed_trades_20261002.csv"
                )
                return ib, ledger.iloc[0]

        ib, row = asyncio.run(run())
        self.assertEqual(len(ib.orders), 0)
        self.assertEqual(row["margin_check_status"], "TIMEOUT")
        self.assertEqual(row["skip_reason"], "MARGIN_CHECK_TIMEOUT")

    def test_signal_that_becomes_stale_during_margin_check_is_not_submitted(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = replace(
                    self._config(base),
                    futures_orb_require_fresh_entry=True,
                    futures_orb_require_margin_check=True,
                )
                current = [
                    datetime(2026, 10, 9, 10, 8, 30, tzinfo=EASTERN)
                ]

                def complete_after_deadline():
                    current[0] = datetime(
                        2026, 10, 9, 10, 10, 1, tzinfo=EASTERN
                    )

                ib = _FakeIB(
                    what_if_mode="PASS",
                    what_if_hook=complete_after_deadline,
                )
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                plan = self._plan("M2K", "M2KZ6", "stale-after-margin")
                plan.update(
                    {
                        "date": "2026-10-09",
                        "contract_month": "20261218",
                        "selected_signal_time_et": (
                            "2026-10-09T10:06:00-04:00"
                        ),
                    }
                )
                plan_path = base / "futures_orb_execution_candidates_20261009.csv"
                pd.DataFrame([plan]).to_csv(plan_path, index=False)
                service = FuturesORBExecutionService(
                    config,
                    order_factory=_OrderFactory(),
                    clock=lambda: current[0],
                )
                await service.process_cycle(
                    manager,
                    plan_path=plan_path,
                    qualified_contracts={"M2K": SimpleNamespace(symbol="M2K")},
                    bars_by_signal_id={},
                    as_of=current[0],
                )
                ledger = pd.read_csv(
                    base / "futures_orb_executed_trades_20261009.csv"
                )
                return ib, ledger.iloc[0]

        ib, row = asyncio.run(run())
        self.assertEqual(len(ib.orders), 0)
        self.assertEqual(row["status"], "SKIPPED_STALE_ENTRY")
        self.assertEqual(row["skip_reason"], "STALE_ORB_ENTRY")
        self.assertEqual(row["margin_check_status"], "PASSED")

    def test_broker_rejection_records_error_and_terminal_zero_fill(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            config = self._config(base)
            service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
            state = {
                "date": "2026-10-02",
                "trades": {
                    "trade-1": {
                        "trade_id": "trade-1",
                        "symbol": "MES",
                        "entry_submitted": True,
                        "entry_order_id": 25,
                        "entry_filled_quantity": None,
                        "current_position_quantity": None,
                        "status": "ENTRY_SUBMITTED",
                    }
                },
                "submitted_trade_ids": ["trade-1"],
                "events": [],
            }
            service._active_state = state
            service._cycle_state_path = base / "futures_orb_execution_state_20261002.json"
            service._active_output_dir = base
            service._on_ib_error(25, 201, "Order rejected by simulated broker")
            events = pd.read_csv(base / "futures_orb_execution_events_20261002.csv")
            row = state["trades"]["trade-1"]

        self.assertEqual(row["status"], "ENTRY_TERMINAL_UNFILLED")
        self.assertEqual(row["entry_filled_quantity"], 0)
        error = events[events["event_type"] == "IBKR_ERROR"].iloc[0]
        self.assertEqual(int(error["error_code"]), 201)
        self.assertIn("rejected", error["error_message"].lower())

    def test_fast_poller_advances_only_on_completed_two_minute_slots(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = self._config(Path(temporary))
            poller = FuturesORBExecutionPoller(IBKRConfig(), config)
            self.assertIsNone(
                poller._latest_completed_bar_start(
                    datetime(2026, 10, 2, 9, 31, 59, tzinfo=EASTERN), 2
                )
            )
            self.assertEqual(
                poller._latest_completed_bar_start(
                    datetime(2026, 10, 2, 9, 32, 0, tzinfo=EASTERN), 2
                ),
                datetime(2026, 10, 2, 9, 30, 0, tzinfo=EASTERN),
            )

    def test_lowest_layer_whitelist_and_paper_account_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            gate = FuturesORBExecutionGate(self._config(Path(temporary)))
            common = dict(
                connected_account="DU_DEMO_FIXTURE_1",
                trade_id="trade-1",
                submitted_trade_ids=set(),
                new_entry=True,
            )
            self.assertTrue(gate.validate(strategy="FUTURES_ORB", symbol="MES", **common)[0])
            self.assertTrue(gate.validate(strategy="FUTURES_ORB", symbol="M2K", **common)[0])
            for symbol in ("MNQ", "MYM", "SPY", "QQQ"):
                self.assertFalse(gate.validate(strategy="FUTURES_ORB", symbol=symbol, **common)[0])
            for strategy in ("STOCK_3_BAR", "STOCK_FLAG", "FUTURES_3_BAR"):
                self.assertFalse(gate.validate(strategy=strategy, symbol="MES", **common)[0])
            wrong = dict(common, connected_account="DU_DEMO_FIXTURE_2")
            self.assertEqual(
                gate.validate(strategy="FUTURES_ORB", symbol="MES", **wrong)[1],
                "ACCOUNT_MISMATCH_ORDER_PLACEMENT_DISABLED",
            )
            missing = dict(common, connected_account=None)
            self.assertFalse(gate.validate(strategy="FUTURES_ORB", symbol="MES", **missing)[0])
            live_config = replace(
                self._config(Path(temporary)),
                expected_ibkr_paper_account="U_DEMO_FIXTURE_1",
            )
            live_gate = FuturesORBExecutionGate(live_config)
            possible_live = dict(common, connected_account="U_DEMO_FIXTURE_1")
            self.assertEqual(
                live_gate.validate(strategy="FUTURES_ORB", symbol="MES", **possible_live)[1],
                "ACCOUNT_NOT_CONFIRMED_AS_PAPER",
            )
            killed_gate = FuturesORBExecutionGate(
                replace(self._config(Path(temporary)), futures_orb_execution_kill_switch=True)
            )
            self.assertEqual(
                killed_gate.validate(strategy="FUTURES_ORB", symbol="MES", **common)[1],
                "EXECUTION_KILL_SWITCH_ACTIVE",
            )

    def test_account_snapshot_is_refreshed_each_time(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                config = self._config(Path(temporary))
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = _FakeIB((10000, 10300, 9900))
                values = []
                for _ in range(3):
                    snapshot = await manager.get_account_snapshot("DU_DEMO_FIXTURE_1")
                    values.append(snapshot.net_liquidation)
                return values, manager.ib.summary_calls

        values, calls = asyncio.run(run())
        self.assertEqual(values, [10000, 10300, 9900])
        self.assertEqual(calls, 3)

    def test_partial_fill_is_protected_only_for_actual_quantity(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                config = self._config(Path(temporary))
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                ib = _FakeIB(partial_entry_fill=3)
                manager = SimpleNamespace(ib=ib)
                state = {"trades": {}, "submitted_trade_ids": [], "events": []}
                plan = self._plan("MES", "MESZ6", "mes-signal")
                risk = calculate_dynamic_futures_risk(
                    net_liquidation=10000,
                    risk_percent_per_trade=0.02,
                    max_open_risk_percent=0.04,
                    risk_dollars_per_contract=40,
                    active_open_risk=0,
                )
                snapshot = IBKRAccountSnapshot(
                    account="DU_DEMO_FIXTURE_1",
                    net_liquidation=10000,
                    available_funds=5000,
                    buying_power=20000,
                    excess_liquidity=4500,
                    init_margin_requirement=1000,
                    maintenance_margin_requirement=800,
                    timestamp=pd.Timestamp("2026-10-02T09:50:00-04:00"),
                )
                await service._submit_entry(
                    manager, state, plan, service._trade_id(plan),
                    SimpleNamespace(symbol="MES"), snapshot, risk,
                    datetime(2026, 10, 2, 9, 50, tzinfo=EASTERN),
                )
                return ib, next(iter(state["trades"].values()))

        ib, row = asyncio.run(run())
        stop_orders = [trade.order for trade in ib.orders if trade.order.orderType == "STP"]
        self.assertEqual(len(stop_orders), 1)
        self.assertEqual(int(stop_orders[0].totalQuantity), 3)
        self.assertEqual(int(row["current_position_quantity"]), 3)
        self.assertAlmostEqual(float(row["actual_initial_risk"]), 120.0)

    def test_persistent_trade_id_prevents_restart_duplicate(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = self._config(base)
                ib = _FakeIB()
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                plan_path = base / "futures_orb_paper_trade_plans_20261002_all.csv"
                pd.DataFrame([self._plan("MES", "MESZ6", "mes-signal")]).to_csv(
                    plan_path, index=False
                )
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                kwargs = dict(
                    plan_path=plan_path,
                    qualified_contracts={"MES": SimpleNamespace(symbol="MES")},
                    bars_by_signal_id={},
                    as_of=datetime(2026, 10, 2, 10, 0, tzinfo=EASTERN),
                )
                await service.process_cycle(manager, **kwargs)
                first_count = len(ib.orders)
                restarted = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                await restarted.process_cycle(manager, **kwargs)
                await restarted.process_cycle(manager, **kwargs)
                return first_count, len(ib.orders)

        first_count, restart_count = asyncio.run(run())
        self.assertEqual(first_count, 2)
        self.assertEqual(restart_count, first_count)

    def test_each_candidate_uses_a_fresh_net_liquidation_snapshot(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                config = self._config(base)
                ib = _FakeIB((10000, 10300))
                manager = IBDataManager(IBKRConfig(), config)
                manager.ib = ib
                plan_path = base / "futures_orb_paper_trade_plans_20261002_all.csv"
                pd.DataFrame(
                    [
                        self._plan("MES", "MESZ6", "mes-signal"),
                        dict(
                            self._plan("M2K", "M2KZ6", "m2k-signal"),
                            selected_signal_time_et="2026-10-02T09:49:00-04:00",
                        ),
                    ]
                ).to_csv(plan_path, index=False)
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                await service.process_cycle(
                    manager,
                    plan_path=plan_path,
                    qualified_contracts={
                        "MES": SimpleNamespace(symbol="MES"),
                        "M2K": SimpleNamespace(symbol="M2K"),
                    },
                    bars_by_signal_id={},
                    as_of=datetime(2026, 10, 2, 10, 0, tzinfo=EASTERN),
                )
                ledger = pd.read_csv(
                    base / "futures_orb_executed_trades_20261002.csv"
                )
                return ib.summary_calls, ledger

        calls, ledger = asyncio.run(run())
        self.assertEqual(calls, 2)
        budgets = dict(
            zip(ledger["symbol"], ledger["calculated_trade_risk_budget"])
        )
        self.assertAlmostEqual(float(budgets["MES"]), 200.0)
        self.assertAlmostEqual(float(budgets["M2K"]), 206.0)

    def test_broker_stop_ratchets_after_actual_scale_outs(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                config = self._config(Path(temporary))
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                ib = _FakeIB()
                ib.positions["MES"] = 3
                manager = SimpleNamespace(ib=ib)
                state = {"trades": {}, "submitted_trade_ids": ["trade"], "events": []}
                row = {
                    "trade_id": "trade",
                    "symbol": "MES",
                    "direction": "LONG",
                    "status": "ACTIVE",
                    "signal_id": "signal",
                    "orb_window": 15,
                    "signal_time": "2026-10-02T09:47:00-04:00",
                    "entry_submit_time": "2026-10-02T09:48:00-04:00",
                    "entry_last_fill_time": "2026-10-02T09:49:00-04:00",
                    "entry_average_fill_price": 100.0,
                    "entry_filled_quantity": 3,
                    "current_position_quantity": 3,
                    "initial_stop_price": 99.0,
                    "actual_risk_points": 1.0,
                    "point_value": 5.0,
                    "target_1_5R_price": 101.5,
                    "target_1_5R_quantity": 1,
                    "target_2R_price": 102.0,
                    "target_2R_quantity": 1,
                    "runner_quantity": 1,
                    "runner_current_stop": 99.0,
                    "runner_stop_updates": 0,
                    "management_phase": "BEFORE_1_5R",
                    "submitted_exit_keys": [],
                    "entry_submitted": True,
                    "risk_released": False,
                    "active_risk_dollars": 15.0,
                    "gross_realized_pnl": 0.0,
                    "commission": 0.0,
                }
                state["trades"]["trade"] = row
                contract = SimpleNamespace(symbol="MES")
                await service._ensure_protective_stop(
                    manager, state, row, contract, "DU_DEMO_FIXTURE_1", 3, 99.0,
                    datetime(2026, 10, 2, 9, 50, tzinfo=EASTERN),
                )
                bars = pd.DataFrame(
                    [
                        ("2026-10-02T09:52:00-04:00", 101.0, 101.6, 100.8, 101.5, 1000),
                        ("2026-10-02T09:54:00-04:00", 101.6, 102.1, 101.4, 102.0, 1000),
                        ("2026-10-02T09:56:00-04:00", 102.1, 105.1, 102.0, 105.0, 1000),
                    ],
                    columns=["date", "open", "high", "low", "close", "volume"],
                )
                await service._manage_trade_bars(
                    manager, state, row, contract, bars,
                    datetime(2026, 10, 2, 10, 0, tzinfo=EASTERN),
                )
                active_stops = [
                    trade for trade in ib.open_trades
                    if trade.order.orderType == "STP"
                ]
                return row, active_stops

        row, active_stops = asyncio.run(run())
        self.assertEqual(row["management_phase"], "AFTER_2R")
        self.assertEqual(int(row["current_position_quantity"]), 1)
        self.assertGreaterEqual(int(row["runner_stop_updates"]), 1)
        self.assertEqual(len(active_stops), 1)
        self.assertEqual(int(active_stops[0].order.totalQuantity), 1)
        self.assertGreater(float(active_stops[0].order.auxPrice), 101.5)

    def test_post_fill_risk_compliance_matches_october_thirteenth_case(self):
        decision = calculate_post_fill_risk_compliance(
            actual_entry_fill=2803.0,
            broker_stop_price=2812.1,
            point_value=5.0,
            filled_quantity=6,
            risk_budget=215.977,
        )
        self.assertAlmostEqual(decision.risk_per_contract, 45.5)
        self.assertAlmostEqual(decision.actual_filled_risk, 273.0)
        self.assertEqual(decision.max_compliant_quantity, 4)
        self.assertEqual(decision.retained_quantity, 4)
        self.assertEqual(decision.reduction_quantity, 2)
        self.assertEqual(decision.action, "REDUCE_TO_COMPLIANT_QUANTITY")

    def test_post_fill_resize_reallocates_and_resizes_active_stop(self):
        protected, row, state, ib = asyncio.run(
            self._run_post_fill_risk_case(215.977)
        )
        self.assertTrue(protected)
        self.assertEqual(row["original_entry_filled_quantity"], 6)
        self.assertEqual(row["risk_compliant_retained_quantity"], 4)
        self.assertEqual(row["risk_reduction_quantity"], 2)
        self.assertEqual(row["current_position_quantity"], 4)
        self.assertAlmostEqual(row["actual_filled_risk_before_resize"], 273.0)
        self.assertAlmostEqual(row["actual_retained_initial_risk"], 182.0)
        self.assertEqual(
            (
                row["original_target_1_5R_quantity"],
                row["original_target_2R_quantity"],
                row["original_runner_quantity"],
            ),
            allocate_futures_orb_management_quantity(6, 3),
        )
        self.assertEqual(
            (
                row["target_1_5R_quantity"],
                row["target_2R_quantity"],
                row["runner_quantity"],
            ),
            allocate_futures_orb_management_quantity(4, 3),
        )
        active_stops = [
            trade for trade in ib.open_trades if trade.order.orderType == "STP"
        ]
        self.assertEqual(len(active_stops), 1)
        self.assertEqual(int(active_stops[0].order.totalQuantity), 4)
        self.assertEqual(int(row["protective_stop_quantity"]), 4)
        self.assertTrue(row["broker_protection_active"])
        protection_quantities = [
            int(event["quantity"])
            for event in state["events"]
            if event["event_type"] == "PROTECTIVE_STOP_ACTIVE"
        ]
        self.assertEqual(protection_quantities, [6, 4])

    def test_post_fill_risk_keeps_full_position_when_within_budget(self):
        protected, row, _state, ib = asyncio.run(
            self._run_post_fill_risk_case(300.0)
        )
        self.assertTrue(protected)
        self.assertEqual(row["post_fill_risk_action"], "KEEP_FULL_POSITION")
        self.assertEqual(row["risk_compliant_retained_quantity"], 6)
        self.assertEqual(row["risk_reduction_quantity"], 0)
        self.assertEqual(row["current_position_quantity"], 6)
        self.assertEqual(
            sum(trade.order.orderType == "MKT" for trade in ib.orders),
            0,
        )
        self.assertEqual(int(row["protective_stop_quantity"]), 6)

    def test_post_fill_risk_flattens_when_one_contract_cannot_fit(self):
        protected, row, _state, ib = asyncio.run(
            self._run_post_fill_risk_case(40.0)
        )
        self.assertTrue(protected)
        self.assertEqual(
            row["post_fill_risk_action"],
            "FLATTEN_NO_COMPLIANT_QUANTITY",
        )
        self.assertEqual(row["risk_compliant_retained_quantity"], 0)
        self.assertEqual(row["risk_reduction_quantity"], 6)
        self.assertEqual(row["current_position_quantity"], 0)
        self.assertEqual(
            row["execution_quality_status"],
            "EXECUTION_INVALID_RISK_COMPLIANCE",
        )
        self.assertEqual(
            row["management_invalid_reason"],
            "POST_FILL_NO_COMPLIANT_QUANTITY",
        )
        self.assertFalse(
            any(trade.order.orderType == "STP" for trade in ib.open_trades)
        )

    def test_multifill_stop_exit_uses_each_execution_price(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        row = self._m2k_post_fill_row()
        row.update(
            {
                "entry_filled_quantity": 0,
                "original_entry_filled_quantity": 0,
                "execution_fills_by_exec_id": {},
            }
        )
        service._record_execution_fill(
            row,
            self._execution_fill("entry", 4, 2803.0, 1, side="SLD"),
            order_role="ENTRY",
        )
        service._record_execution_fill(
            row,
            self._execution_fill("stop-1", 1, 2802.8, 3, side="BOT"),
            order_role="PROTECTIVE_STOP",
        )
        service._record_execution_fill(
            row,
            self._execution_fill("stop-2", 3, 2805.6, 3, side="BOT"),
            order_role="PROTECTIVE_STOP",
        )
        service._recompute_execution_accounting(row)
        self.assertAlmostEqual(row["entry_average_fill_price"], 2803.0)
        self.assertAlmostEqual(row["weighted_average_exit_price"], 2804.9)
        self.assertAlmostEqual(row["gross_realized_pnl"], -38.0)

    def test_complete_multifill_trade_reconciles_to_ninety_eight_gross(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        row = self._m2k_post_fill_row()
        row.update(
            {
                "entry_filled_quantity": 0,
                "original_entry_filled_quantity": 0,
                "execution_fills_by_exec_id": {},
            }
        )
        fills = (
            ("entry", 6, 2803.0, 1, "ENTRY"),
            ("target", 2, 2789.4, 2, "TARGET_1_5R"),
            ("stop-1", 1, 2802.8, 3, "PROTECTIVE_STOP"),
            ("stop-2", 3, 2805.6, 3, "PROTECTIVE_STOP"),
        )
        for exec_id, quantity, price, order_id, role in fills:
            service._record_execution_fill(
                row,
                self._execution_fill(exec_id, quantity, price, order_id),
                order_role=role,
            )
        service._recompute_execution_accounting(row)
        self.assertEqual(row["entry_execution_count"], 1)
        self.assertEqual(row["exit_execution_count"], 3)
        self.assertAlmostEqual(row["gross_realized_pnl"], 98.0)

    def test_multifill_entry_weighted_average_drives_exit_pnl(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        row = self._m2k_post_fill_row()
        row.update(
            {
                "entry_filled_quantity": 0,
                "original_entry_filled_quantity": 0,
                "execution_fills_by_exec_id": {},
            }
        )
        entry_fills = (
            ("entry-1", 3, 2804.4),
            ("entry-2", 1, 2801.6),
            ("entry-3", 1, 2801.6),
            ("entry-4", 1, 2801.6),
        )
        for exec_id, quantity, price in entry_fills:
            service._record_execution_fill(
                row,
                self._execution_fill(exec_id, quantity, price, 1),
                order_role="ENTRY",
            )
        service._record_execution_fill(
            row,
            self._execution_fill("target", 2, 2789.4, 2),
            order_role="TARGET_1_5R",
        )
        service._recompute_execution_accounting(row)
        self.assertEqual(row["entry_execution_count"], 4)
        self.assertAlmostEqual(row["entry_average_fill_price"], 2803.0)
        self.assertAlmostEqual(row["gross_realized_pnl"], 136.0)

    def test_commission_merge_ignores_zero_and_duplicate_callbacks(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        row = self._active_stop_row()
        state = {"trades": {row["trade_id"]: row}, "events": []}
        now = datetime(2026, 10, 13, 15, 55, tzinfo=EASTERN)
        fill = self._execution_fill("exec-x", 3, 2803.0, 1)
        first = SimpleNamespace(commission=1.50, currency="USD")
        for _ in range(100):
            service._apply_commission_report(
                state, row, fill, first, now, order_role="ENTRY"
            )
        service._apply_commission_report(
            state,
            row,
            fill,
            SimpleNamespace(commission=0.0, currency="USD"),
            now,
            order_role="ENTRY",
        )
        service._apply_commission_report(
            state,
            row,
            fill,
            SimpleNamespace(commission=1.83, currency="USD"),
            now,
            order_role="ENTRY",
        )
        for _ in range(100):
            service._apply_commission_report(
                state,
                row,
                fill,
                SimpleNamespace(commission=1.83, currency="USD"),
                now,
                order_role="ENTRY",
            )
        self.assertEqual(row["commission_reports_by_exec_id"], {"exec-x": 1.83})
        self.assertAlmostEqual(row["commission"], 1.83)
        self.assertEqual(row["commission_execution_count"], 1)
        self.assertEqual(
            sum(
                event["event_type"] == "COMMISSION_REPORT"
                for event in state["events"]
            ),
            2,
        )

    def test_seven_execution_commissions_and_net_pnl_reconcile(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        row = self._m2k_post_fill_row()
        row.update(
            {
                "gross_realized_pnl": 98.0,
                "commission": 0.0,
                "actual_retained_initial_risk": 273.0,
            }
        )
        state = {"trades": {row["trade_id"]: row}, "events": []}
        now = datetime(2026, 10, 13, 15, 55, tzinfo=EASTERN)
        commissions = (1.83, 0.61, 0.61, 0.61, 1.22, 0.61, 1.83)
        for index, commission in enumerate(commissions, start=1):
            service._apply_commission_report(
                state,
                row,
                self._execution_fill(f"exec-{index}", 1, 2803.0, index),
                SimpleNamespace(commission=commission, currency="USD"),
                now,
                order_role="ENTRY",
            )
        self.assertAlmostEqual(row["commission"], 7.32)
        self.assertAlmostEqual(row["gross_realized_pnl"], 98.0)
        self.assertAlmostEqual(row["net_realized_pnl"], 90.68)
        self.assertAlmostEqual(row["execution_pnl"], 90.68)
        self.assertAlmostEqual(row["execution_r"], 90.68 / 273.0)

    def test_official_simulation_links_exactly_and_research_does_not(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        row = self._m2k_post_fill_row()
        row.update(
            {
                "signal_id": "official-m2k-15-short",
                "orb_window": 15,
                "gross_realized_pnl": 98.0,
                "commission": 7.32,
                "actual_retained_initial_risk": 273.0,
            }
        )
        service._refresh_net_execution_pnl(row)
        state = {"trades": {row["trade_id"]: row}, "events": []}
        official = pd.DataFrame(
            [
                {
                    "signal_id": "official-m2k-15-short",
                    "strategy_name": "FUTURES_ORB",
                    "official_execution_comparable": True,
                    "symbol": "M2K",
                    "direction": "SHORT",
                    "orb_window_minutes": 15,
                    "final_total_pnl_simulated": 365.72726,
                    "simulation_initial_risk": 273.0,
                    "trade_R": 1.33966,
                }
            ]
        )
        service._refresh_simulation_comparison(
            state,
            official,
            now=datetime(2026, 10, 13, 15, 56, tzinfo=EASTERN),
        )
        self.assertAlmostEqual(row["simulation_net_pnl"], 365.72726)
        expected_simulation_r = 365.72726 / 273.0
        self.assertAlmostEqual(row["simulation_r"], expected_simulation_r)
        self.assertAlmostEqual(
            row["execution_minus_simulation_pnl"],
            90.68 - 365.72726,
        )
        self.assertAlmostEqual(
            row["execution_minus_simulation_r"],
            (90.68 / 273.0) - expected_simulation_r,
        )
        expected_simulation = row["simulation_net_pnl"]
        for strategy_name, comparable in (
            ("FUTURES_ORB_SHADOW", True),
            ("FUTURES_ORB", False),
        ):
            non_official = official.copy()
            non_official.loc[0, "strategy_name"] = strategy_name
            non_official.loc[0, "official_execution_comparable"] = comparable
            non_official.loc[0, "final_total_pnl_simulated"] = 9999.0
            service._refresh_simulation_comparison(state, non_official)
        self.assertEqual(row["simulation_net_pnl"], expected_simulation)

    def test_simulation_and_execution_risk_are_isolated(self):
        service = FuturesORBExecutionService(self._config(Path(".")))
        row = self._m2k_post_fill_row()
        row.update(
            symbol="M2K", direction="LONG", orb_window=15, signal_id="synthetic-risk",
            planned_initial_risk=100.0, simulation_initial_risk=100.0,
            actual_filled_risk_before_resize=140.0, execution_filled_risk_before_resize=140.0,
            actual_retained_initial_risk=70.0, execution_actual_retained_initial_risk=70.0,
            gross_realized_pnl=38.0, commission=3.0,
        )
        service._refresh_net_execution_pnl(row)
        state = {"trades": {row["trade_id"]: row}, "events": []}
        official = pd.DataFrame([{
            "signal_id": row["signal_id"], "strategy_name": "FUTURES_ORB",
            "official_execution_comparable": True, "symbol": "M2K", "direction": "LONG",
            "orb_window_minutes": 15, "entry_price": 1000.0, "stop_price": 990.0,
            "contracts": 2, "risk_dollars_per_contract": 50.0,
            "simulation_initial_risk": 100.0, "actual_risk_dollars": 70.0,
            "final_total_pnl_simulated": 150.0, "trade_R": 1.5,
        }])
        service._refresh_simulation_comparison(state, official)
        self.assertEqual(row["simulation_initial_risk"], 100.0)
        self.assertEqual(row["actual_filled_risk_before_resize"], 140.0)
        self.assertEqual(row["actual_retained_initial_risk"], 70.0)
        self.assertAlmostEqual(row["simulation_r"], 1.5)
        self.assertAlmostEqual(row["execution_r"], 0.5)
        self.assertAlmostEqual(row["execution_minus_simulation_r"], -1.0)
        self.assertAlmostEqual(row["execution_minus_simulation_pnl"], -115.0)

    def test_research_and_shadow_r_use_their_own_simulation_risk(self):
        config = self._config(Path("."))
        reporter = FuturesORBResearchReporter(config)
        runner_row = reporter._runner_empty_row(
            "20261015",
            {
                "paper_plan_id": "runner-plan",
                "symbol": "M2K",
                "direction": "LONG",
                "simulation_initial_risk": 100.0,
                "actual_risk_dollars": 999.0,
            },
            "OFFICIAL_1_0_ATR",
            150.0,
            "test",
            {},
        )
        shadow = FuturesORBShadowPlanner(config)._performance_rows(
            pd.DataFrame(
                [
                    {
                        "symbol": "MNQ",
                        "date": "2026-10-15",
                        "orb_window_minutes": 15,
                        "selected_stop_model": "1.5_ATR",
                        "simulation_initial_risk": 50.0,
                        "actual_risk_dollars": 888.0,
                        "final_total_pnl_simulated": 100.0,
                    }
                ]
            )
        )
        self.assertEqual(runner_row["total_trade_R_with_method"], 1.5)
        self.assertEqual(float(shadow.iloc[0]["total_R"]), 2.0)

    def test_historical_commission_recovery_deduplicates_without_new_events(self):
        service = FuturesORBExecutionService(
            self._config(Path(".")), order_factory=_OrderFactory()
        )
        row = self._m2k_post_fill_row()
        events = []
        for index in range(200):
            events.append(
                {
                    "trade_id": row["trade_id"],
                    "event_type": "COMMISSION_REPORT",
                    "order_role": "ENTRY",
                    "order_id": 1,
                    "perm_id": 1001,
                    "quantity": 3,
                    "price": 2803.0,
                    "timestamp": "2026-10-13T10:00:00-04:00",
                    "commission": 1.83 if index % 2 == 0 else 0.0,
                    "message": "Commission callback for execution historical-x.",
                }
            )
        state = {"trades": {row["trade_id"]: row}, "events": events}
        service._normalize_execution_state(state)
        service._normalize_execution_state(state)
        self.assertEqual(len(state["events"]), 200)
        self.assertEqual(
            row["commission_reports_by_exec_id"],
            {"historical-x": 1.83},
        )
        self.assertEqual(len(row["execution_fills_by_exec_id"]), 1)
        self.assertTrue(state["execution_history_recovered_from_events"])

    def test_mes_risk_reduction_presizes_stop_and_logs_retained_allocation(self):
        current = [datetime(2026, 10, 14, 9, 48, 17, tzinfo=EASTERN)]

        def clock():
            current[0] += timedelta(milliseconds=1)
            return current[0]

        protected, row, state, _ib = asyncio.run(
            self._run_post_fill_risk_case(
                217.7906,
                row=self._mes_four_to_three_row(),
                clock=clock,
            )
        )
        self.assertTrue(protected)
        self.assertEqual(row["current_position_quantity"], 3)
        self.assertEqual(row["protective_stop_quantity"], 3)
        self.assertEqual(
            (
                row["target_1_5R_quantity"],
                row["target_2R_quantity"],
                row["runner_quantity"],
            ),
            (1, 1, 1),
        )
        active_stop_events = [
            event
            for event in state["events"]
            if event["event_type"] == "PROTECTIVE_STOP_ACTIVE"
        ]
        self.assertEqual([int(event["quantity"]) for event in active_stop_events], [4, 3])
        risk_check_index = next(
            index
            for index, event in enumerate(state["events"])
            if event["event_type"] == "POST_FILL_RISK_CHECK"
        )
        resized_stop_index = next(
            index
            for index, event in enumerate(state["events"])
            if event["event_type"] == "PROTECTIVE_STOP_ACTIVE"
            and int(event["quantity"]) == 3
        )
        risk_fill_index = next(
            index
            for index, event in enumerate(state["events"])
            if event["event_type"] == "POST_FILL_RISK_REDUCTION"
            and event["status"] == "FILLED"
        )
        self.assertLess(risk_check_index, resized_stop_index)
        self.assertLess(resized_stop_index, risk_fill_index)
        event_times = [pd.Timestamp(event["event_timestamp"]) for event in state["events"]]
        self.assertEqual(event_times, sorted(event_times))
        summary = [
            event
            for event in state["events"]
            if event["event_type"] == "POST_FILL_RISK_REDUCTION"
            and event["status"] == "COMPLETED"
        ][-1]
        self.assertIn("new_target_allocations=(1, 1, 1)", summary["message"])

    def test_partial_risk_reduction_reconciles_stop_to_each_actual_fill(self):
        protected, row, state, _ib = asyncio.run(
            self._run_post_fill_risk_case(
                215.977,
                partial_exit_fills=[1],
            )
        )
        self.assertTrue(protected)
        self.assertEqual(row["current_position_quantity"], 4)
        self.assertEqual(row["protective_stop_quantity"], 4)
        stop_quantities = [
            int(event["quantity"])
            for event in state["events"]
            if event["event_type"] == "PROTECTIVE_STOP_ACTIVE"
        ]
        self.assertEqual(stop_quantities, [6, 4, 5, 4])
        reduction_fills = [
            int(event["quantity"])
            for event in state["events"]
            if event["event_type"].startswith("POST_FILL_RISK_REDUCTION")
            and event["status"] == "FILLED"
        ]
        self.assertEqual(reduction_fills, [1, 1])

    def test_zero_fill_reduction_restores_full_stop_coverage(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                config = self._config(Path(temporary))
                ib = _FakeIB(partial_exit_fills=[0])
                manager = SimpleNamespace(ib=ib)
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                service._event_bound_ib = ib
                row = self._mes_four_to_three_row()
                state = {"trades": {row["trade_id"]: row}, "events": []}
                service._active_state = state
                contract = SimpleNamespace(symbol="MES")
                now = datetime(2026, 10, 14, 10, 0, tzinfo=EASTERN)
                await service._ensure_protective_stop(
                    manager, state, row, contract, "DU_DEMO_FIXTURE_1", 4, 7824.75, now
                )
                filled = await service._submit_exit(
                    manager,
                    state,
                    row,
                    contract,
                    1,
                    "POST_FILL_RISK_REDUCTION",
                    now,
                )
                return filled, row

        filled, row = asyncio.run(run())
        self.assertEqual(filled, 0)
        self.assertEqual(row["current_position_quantity"], 4)
        self.assertEqual(row["protective_stop_quantity"], 4)
        self.assertTrue(row["broker_protection_active"])

    def test_target_fill_during_reduced_stop_transition_never_overcovers(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                config = self._config(Path(temporary))
                ib = _FakeIB(market_fill_price=2789.4)
                manager = SimpleNamespace(ib=ib)
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                service._event_bound_ib = ib
                row = self._m2k_post_fill_row()
                state = {"trades": {row["trade_id"]: row}, "events": []}
                service._active_state = state
                service._initialize_actual_management(row)
                contract = SimpleNamespace(symbol="M2K")
                now = datetime(2026, 10, 14, 10, 0, tzinfo=EASTERN)
                await service._ensure_protective_stop(
                    manager, state, row, contract, "DU_DEMO_FIXTURE_1", 6, 2812.1, now
                )
                await service._ensure_protective_stop(
                    manager,
                    state,
                    row,
                    contract,
                    "DU_DEMO_FIXTURE_1",
                    4,
                    2812.1,
                    now,
                    request_reason="POST_FILL_RISK_REDUCTION_PRE_EXIT",
                    allow_temporary_undercoverage=True,
                )
                await service._submit_exit(
                    manager, state, row, contract, 1, "TARGET_1_5R", now
                )
                return row, state

        row, state = asyncio.run(run())
        self.assertEqual(row["current_position_quantity"], 5)
        self.assertEqual(row["protective_stop_quantity"], 5)
        self.assertFalse(
            any(
                event["event_type"] == "CRITICAL_POSITION_STOP_MISMATCH"
                for event in state["events"]
            )
        )

    def test_partially_filled_stop_reconciles_by_working_remainder(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                config = self._config(Path(temporary))
                ib = _FakeIB()
                manager = SimpleNamespace(ib=ib)
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                service._event_bound_ib = ib
                row = self._m2k_post_fill_row()
                state = {"trades": {row["trade_id"]: row}, "events": []}
                service._active_state = state
                contract = SimpleNamespace(symbol="M2K")
                now = datetime(2026, 10, 14, 10, 0, tzinfo=EASTERN)
                await service._ensure_protective_stop(
                    manager, state, row, contract, "DU_DEMO_FIXTURE_1", 6, 2812.1, now
                )
                stop_trade = ib.open_trades[0]
                stop_trade.orderStatus.filled = 1
                stop_trade.orderStatus.remaining = 5
                row["current_position_quantity"] = 5

                await service._synchronize_protective_stop(
                    manager,
                    state,
                    row,
                    contract,
                    now,
                    reason="STOP_PARTIAL_FILL",
                )
                unchanged_total = int(stop_trade.order.totalQuantity)
                unchanged_remaining = int(stop_trade.orderStatus.remaining)

                row["current_position_quantity"] = 4
                await service._synchronize_protective_stop(
                    manager,
                    state,
                    row,
                    contract,
                    now,
                    reason="TARGET_FILL",
                )
                return row, stop_trade, unchanged_total, unchanged_remaining

        row, stop_trade, unchanged_total, unchanged_remaining = asyncio.run(run())
        self.assertEqual((unchanged_total, unchanged_remaining), (6, 5))
        self.assertEqual(int(stop_trade.order.totalQuantity), 5)
        self.assertEqual(int(stop_trade.orderStatus.remaining), 4)
        self.assertEqual(row["protective_stop_quantity"], 4)

    def test_stale_protective_callback_cannot_restore_old_quantity(self):
        config = self._config(Path("."))
        ib = _FakeIB()
        service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
        service._event_bound_ib = ib
        row = self._mes_four_to_three_row()
        row.update(
            {
                "current_position_quantity": 3,
                "protective_stop_order_id": 10,
                "protective_stop_quantity": 3,
                "protective_stop_status": "STOP_ACTIVE",
                "broker_protection_active": True,
            }
        )
        current_order = _OrderFactory().stop(
            "SELL", 3, 7824.75, account="DU_DEMO_FIXTURE_1", order_ref="current"
        )
        current_order.orderId = 10
        current_trade = _FakeTrade(SimpleNamespace(symbol="MES"), current_order, "Submitted")
        stale_order = _OrderFactory().stop(
            "SELL", 4, 7824.75, account="DU_DEMO_FIXTURE_1", order_ref="stale"
        )
        stale_order.orderId = 9
        stale_trade = _FakeTrade(SimpleNamespace(symbol="MES"), stale_order, "Submitted")
        ib.open_trades.extend([current_trade, stale_trade])
        service._broker_open_trades = [current_trade, stale_trade]
        state = {"trades": {row["trade_id"]: row}, "events": []}
        service._active_state = state
        service._attach_trade_events(stale_trade, row, state, "PROTECTIVE_STOP")
        stale_trade.statusEvent.emit(stale_trade)
        self.assertEqual(row["protective_stop_order_id"], 10)
        self.assertEqual(row["protective_stop_quantity"], 3)
        self.assertNotIn(stale_trade, ib.open_trades)
        self.assertTrue(
            any(
                event["event_type"] == "STALE_PROTECTIVE_STOP_CALLBACK_IGNORED"
                for event in state["events"]
            )
        )

    def test_position_stop_invariant_corrects_over_and_undercoverage(self):
        async def run(start_quantity, changed_position):
            with tempfile.TemporaryDirectory() as temporary:
                config = self._config(Path(temporary))
                ib = _FakeIB()
                manager = SimpleNamespace(ib=ib)
                service = FuturesORBExecutionService(config, order_factory=_OrderFactory())
                service._event_bound_ib = ib
                row = self._mes_four_to_three_row()
                row["current_position_quantity"] = start_quantity
                state = {"trades": {row["trade_id"]: row}, "events": []}
                service._active_state = state
                contract = SimpleNamespace(symbol="MES")
                now = datetime(2026, 10, 14, 10, 0, tzinfo=EASTERN)
                await service._ensure_protective_stop(
                    manager,
                    state,
                    row,
                    contract,
                    "DU_DEMO_FIXTURE_1",
                    start_quantity,
                    7824.75,
                    now,
                )
                row["current_position_quantity"] = changed_position
                await service._synchronize_protective_stop(
                    manager,
                    state,
                    row,
                    contract,
                    now,
                    reason="BROKER_RECONCILIATION",
                )
                return row, state

        over_row, over_state = asyncio.run(run(4, 3))
        under_row, _under_state = asyncio.run(run(3, 4))
        self.assertEqual(over_row["protective_stop_quantity"], 3)
        self.assertTrue(
            any(
                event["event_type"] == "CRITICAL_POSITION_STOP_MISMATCH"
                for event in over_state["events"]
            )
        )
        self.assertEqual(under_row["protective_stop_quantity"], 4)
        self.assertTrue(under_row["broker_protection_active"])

    def test_broker_timestamp_is_preserved_separately_from_event_time(self):
        event_time = datetime(2026, 10, 14, 10, 0, 1, tzinfo=EASTERN)
        broker_time = datetime(2026, 10, 14, 10, 0, 0, tzinfo=EASTERN)
        service = FuturesORBExecutionService(
            self._config(Path(".")),
            order_factory=_OrderFactory(),
            clock=lambda: event_time,
        )
        state = {"events": []}
        service._event(
            state,
            broker_time,
            "trade",
            "MES",
            "FILL_UPDATE",
            1,
            1,
            100.0,
            "FILLED",
            "Broker fill.",
            broker_timestamp=broker_time,
        )
        event = state["events"][0]
        self.assertEqual(pd.Timestamp(event["event_timestamp"]), pd.Timestamp(event_time))
        self.assertEqual(pd.Timestamp(event["broker_timestamp"]), pd.Timestamp(broker_time))
        self.assertNotEqual(event["event_timestamp"], event["broker_timestamp"])

    @staticmethod
    def _plan(symbol, local_symbol, signal_id):
        return {
            "date": "2026-10-02",
            "symbol": symbol,
            "local_symbol": local_symbol,
            "contract_month": "202612",
            "orb_window_minutes": 15,
            "direction": "LONG",
            "signal_id": signal_id,
            "selected_signal_time_et": "2026-10-02T09:47:00-04:00",
            "entry_price": 5000.0,
            "stop_price": 4992.0,
            "point_value": 5.0,
            "final_total_pnl_simulated": 100.0,
        }

    @staticmethod
    def _october_seventh_plan(stop_price):
        return {
            "date": "2026-10-07",
            "symbol": "MES",
            "local_symbol": "MESZ6",
            "contract_month": "20261218",
            "strategy_name": "FUTURES_ORB",
            "orb_window_minutes": 15,
            "direction": "SHORT",
            "signal_id": (
                "MES|MESZ6|20261218|15|2026-10-07T09:30:00-04:00|"
                "2026-10-07T09:45:00-04:00|SHORT|2026-10-07T09:46:00-04:00"
            ),
            "selected_signal_time_et": "2026-10-07T09:46:00-04:00",
            "signal_detected_time": "2026-10-07T09:48:03-04:00",
            "entry_price": 7821.0,
            "selected_stop_model": "1.5_ATR",
            "stop_price": stop_price,
            # point_value is deliberately absent; the canonical builder must
            # resolve MES from ScannerConfig.futures_point_values.
            "candidate_source": "TEST_FAST_EXECUTION_POLLER",
            "final_total_pnl_simulated": -175.83334,
        }


class ORBResearchIsolationTests(unittest.TestCase):
    def test_etf_detector_requires_close_not_wick(self):
        config = replace(ScannerConfig(), etf_orb_windows_minutes=(15,))
        monitor = ETFORBResearchMonitor(config)
        now = datetime(2026, 10, 2, 10, 0, tzinfo=EASTERN)
        bars_5 = self._bars("2026-10-02 09:30", 3, 5, 100.0)
        bars_2 = self._bars("2026-10-02 09:30", 15, 2, 100.0)
        bars_2.loc[bars_2["date"] == pd.Timestamp("2026-10-02 09:46", tz=EASTERN), "high"] = 102.0
        signals, _ = monitor.analyze_symbol_bars(
            symbol="SPY", bars_2min=bars_2, bars_5min=bars_5, detection_time=now
        )
        self.assertEqual(signals, [])
        bars_2.loc[bars_2["date"] == pd.Timestamp("2026-10-02 09:46", tz=EASTERN), "close"] = 101.5
        signals, _ = monitor.analyze_symbol_bars(
            symbol="SPY", bars_2min=bars_2, bars_5min=bars_5, detection_time=now
        )
        self.assertEqual(len(signals), 1)
        self.assertFalse(signals[0]["broker_order_allowed"])

    def test_mnq_shadow_plan_is_separate_and_never_broker_enabled(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            config = replace(ScannerConfig(), output_dir=base, futures_orb_shadow_symbols=("MNQ", "MYM"))
            signal = self._futures_signal("MNQ", "mnq-15")
            signal_path = base / "futures_orb_signals_20261002_all.csv"
            pd.DataFrame([signal], columns=FUTURES_ORB_SIGNAL_CSV_COLUMNS).to_csv(signal_path, index=False)
            outcome_path = base / "futures_orb_outcomes_20261002_all.csv"
            pd.DataFrame(columns=["signal_id"]).to_csv(outcome_path, index=False)
            bars = self._bars("2026-10-02 09:48", 190, 2, 1000.0)
            path = FuturesORBShadowPlanner(config).create_daily_files(
                signal_path=signal_path,
                outcome_path=outcome_path,
                output_dir=base,
                detection_time=datetime(2026, 10, 2, 15, 56, tzinfo=EASTERN),
                bars_by_signal_id={"mnq-15": bars},
                account_net_liquidation=10000,
            )
            plans = pd.read_csv(path)
            self.assertEqual(set(plans["symbol"]), {"MNQ"})
            self.assertEqual(set(plans["mode"]), {"SHADOW_ONLY"})
            self.assertFalse(plans["broker_order_allowed"].astype(bool).any())
            self.assertFalse(plans["consumes_official_risk"].astype(bool).any())
            row = plans.iloc[0]
            self.assertEqual(float(row["account_net_liquidation_for_sizing"]), 10000.0)
            self.assertTrue(pd.isna(row["account_value_timestamp"]))
            self.assertEqual(row["official_sizing_source"], "RESEARCH_FALLBACK")
            self.assertEqual(row["sizing_source"], "RESEARCH_FALLBACK")
            self.assertAlmostEqual(float(row["max_open_risk_percent"]), 0.04)
            self.assertAlmostEqual(float(row["max_total_open_risk_dollars"]), 400.0)
            self.assertFalse(bool(row["official_execution_comparable"]))

    @staticmethod
    def _bars(start, count, frequency_minutes, close):
        timestamps = pd.date_range(start, periods=count, freq=f"{frequency_minutes}min", tz=EASTERN)
        return pd.DataFrame(
            {
                "date": timestamps,
                "open": close,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 1000.0,
            }
        )

    @staticmethod
    def _futures_signal(symbol, signal_id):
        row = {column: None for column in FUTURES_ORB_SIGNAL_CSV_COLUMNS}
        row.update(
            {
                "date": "2026-10-02",
                "symbol": symbol,
                "local_symbol": f"{symbol}Z6",
                "contract_month": "202612",
                "strategy_name": "FUTURES_ORB",
                "orb_window_minutes": 15,
                "direction": "LONG",
                "opening_range_start": "2026-10-02T09:30:00-04:00",
                "opening_range_end": "2026-10-02T09:45:00-04:00",
                "breakout_candle_time": "2026-10-02T09:47:00-04:00",
                "entry_price": 1000.0,
                "stop_1_5_atr": 990.0,
                "stop_2_0_atr": 990.0,
                "risk_1_5_atr_points": 10.0,
                "risk_2_0_atr_points": 10.0,
                "risk_1_5_atr_dollars": 20.0,
                "risk_2_0_atr_dollars": 20.0,
                "target_1_5R_1_5_atr": 1015.0,
                "target_2R_1_5_atr": 1020.0,
                "target_1_5R_2_0_atr": 1015.0,
                "target_2R_2_0_atr": 1020.0,
                "signal_id": signal_id,
            }
        )
        return row


if __name__ == "__main__":
    unittest.main()
