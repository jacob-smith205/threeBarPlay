"""Lightweight persistent MES/M2K broker PAPER execution poller.

This service is intentionally separate from the scheduled research pipeline. It
reconciles broker state every 30 seconds, requests historical data only when a
new two-minute candle can have completed, and delegates all order decisions to
the fail-closed ``FuturesORBExecutionService``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from research_quotes import QuoteCache
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import IBKRConfig, ScannerConfig, dated_output_dir
from data_manager import IBDataManager
from futures_contract_manager import FuturesContractManager, QualifiedFuturesContract
from futures_momentum import FuturesMomentumAnalyzer
from futures_orb_detector import FuturesORBDetector
from futures_orb_execution import FuturesORBExecutionService
from futures_orb_execution_candidate import build_official_orb_execution_candidate
from futures_orb_monitor import FuturesORBMonitor
from futures_orb_paper_planner import (
    select_priority_orb_signal,
)


EXECUTION_CANDIDATE_COLUMNS = [
    "date",
    "symbol",
    "local_symbol",
    "contract_month",
    "contract_con_id",
    "strategy_name",
    "orb_window_minutes",
    "direction",
    "signal_id",
    "trade_id",
    "selected_signal_time_et",
    "signal_bar_start_time",
    "signal_confirmed_time",
    "signal_detected_time",
    "selected_stop_model",
    "entry_price",
    "stop_price",
    "point_value",
    "risk_distance",
    "risk_per_contract",
    "candidate_status",
    "validation_result",
    "validation_reason",
    "retryable",
    "candidate_source",
    "signal_row_identifier",
    "entry_raw",
    "stop_raw",
    "quality_score",
    "final_total_pnl_simulated",
]


class FuturesORBExecutionPoller:
    """Poll only official MES/M2K execution and position state."""

    def __init__(
        self,
        ibkr_config: IBKRConfig,
        scanner_config: ScannerConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = scanner_config
        self.ibkr_config = replace(
            ibkr_config,
            client_id=scanner_config.futures_orb_execution_client_id,
            readonly=False,
        )
        self.logger = logger or logging.getLogger(__name__)
        self.contract_manager = FuturesContractManager(scanner_config, self.logger)
        self.momentum_analyzer = FuturesMomentumAnalyzer(scanner_config)
        self.detector = FuturesORBDetector(scanner_config, self.logger)
        self.execution_service = FuturesORBExecutionService(scanner_config, self.logger)
        # Reuse the monitor's completed-bar filters only. Its research and broker
        # pipelines are never invoked by this poller.
        self.bar_filter = FuturesORBMonitor(scanner_config, self.logger)
        self.data_manager: IBDataManager | None = None
        self.qualified_contracts: dict[str, QualifiedFuturesContract] = {}
        self.last_completed_two_minute_slot: datetime | None = None
        self._research_streams = {}

    async def run_forever(self) -> None:
        """Maintain one connection and poll at the configured lightweight cadence."""
        interval = max(1, int(self.config.futures_orb_execution_poll_seconds))
        print(
            "Official Futures ORB PAPER execution poller started: MES/M2K only, "
            f"{interval}-second broker polling, completed 2-minute candles only."
        )
        print("Heavy ORB and other strategy research remains on the scheduler cadence.")
        while True:
            now = datetime.now(ZoneInfo(self.config.market_timezone))
            try:
                if not self._inside_service_window(now):
                    self._disconnect()
                    await asyncio.sleep(min(60, interval))
                    continue
                manager = await self._ensure_connection()
                if manager is None:
                    await asyncio.sleep(interval)
                    continue
                await self.poll_once(manager, now)
            except asyncio.CancelledError:
                self._disconnect()
                raise
            except Exception as exc:
                self.logger.exception(
                    "Official Futures ORB fast poll failed closed: %s", exc
                )
                print(f"Official Futures ORB fast poll failed closed: {exc}")
                self._disconnect()
            await asyncio.sleep(interval)

    async def poll_once(
        self,
        data_manager: IBDataManager,
        as_of: datetime,
    ) -> None:
        """Run one broker reconciliation and, at most, one new-bar data check."""
        now = self._as_market_time(as_of)
        contracts = await self._qualified_execution_contracts(data_manager, now)
        if self.config.enable_research_quote_streaming:
            asyncio.get_running_loop().call_soon(
                self._refresh_research_streams, data_manager, tuple(contracts.values())
            )
        output_dir = dated_output_dir(self.config.output_dir, now)
        output_dir.mkdir(parents=True, exist_ok=True)
        candidate_path = (
            output_dir
            / f"futures_orb_execution_candidates_{now:%Y%m%d}.csv"
        )
        completed_slot = self._latest_completed_bar_start(now, 2)
        new_completed_bar = (
            completed_slot is not None
            and completed_slot != self.last_completed_two_minute_slot
        )
        plans: list[dict[str, Any]] = []
        bars_by_symbol: dict[str, pd.DataFrame] = {}

        if new_completed_bar:
            for symbol, qualified in contracts.items():
                try:
                    plan, management_bars = await self._detect_symbol_candidate(
                        data_manager,
                        qualified,
                        now,
                    )
                    bars_by_symbol[symbol] = management_bars
                    if plan is not None:
                        plans.append(plan)
                except Exception as exc:
                    self.logger.warning(
                        "Fast official ORB check failed for %s: %s", symbol, exc
                    )
            self.last_completed_two_minute_slot = completed_slot
            self._merge_execution_candidates(candidate_path, plans)
        elif not candidate_path.exists():
            pd.DataFrame(columns=EXECUTION_CANDIDATE_COLUMNS).to_csv(
                candidate_path,
                index=False,
            )

        health = getattr(data_manager, "futures_contract_health", None)
        if health is not None:
            contracts = {
                symbol: qualified for symbol, qualified in contracts.items()
                if health.permits_bars(qualified.contract)
            }
        bars_by_signal_id = self._management_bars_by_signal_id(
            output_dir,
            now,
            plans,
            bars_by_symbol,
            contracts,
        )
        entry_end = time.fromisoformat(self.config.futures_monitor_end_time)
        # Existing pending candidates are reevaluated on every lightweight
        # execution poll. Market-data detection still runs only on newly
        # completed two-minute slots.
        allow_new_entries = bool(now.time() <= entry_end)
        await self.execution_service.process_cycle(
            data_manager,
            plan_path=candidate_path,
            qualified_contracts=contracts,
            bars_by_signal_id=bars_by_signal_id,
            as_of=now,
            allow_new_entries=allow_new_entries,
        )

    async def _detect_symbol_candidate(
        self,
        data_manager: IBDataManager,
        qualified: QualifiedFuturesContract,
        now: datetime,
    ) -> tuple[dict[str, Any] | None, pd.DataFrame]:
        bars_2min = await data_manager.get_contract_bars(
            qualified.contract,
            duration=self.config.futures_monitor_duration,
            bar_size=self.config.futures_orb_entry_timeframe,
            use_rth=False,
        )
        bars_5min = await data_manager.get_contract_bars(
            qualified.contract,
            duration=self.config.futures_monitor_duration,
            bar_size=self.config.futures_monitor_bar_size,
            use_rth=False,
        )
        health = getattr(data_manager, "futures_contract_health", None)
        if health is not None and not health.permits_bars(qualified.contract):
            return None, pd.DataFrame()
        session_2min = self.bar_filter._filter_completed_orb_bars(
            bars_2min,
            now,
            timeframe_minutes=2,
        )
        management_2min = self.bar_filter._filter_completed_management_bars(
            bars_2min,
            now,
            timeframe_minutes=2,
        )
        session_5min = self.bar_filter._filter_completed_orb_bars(
            bars_5min,
            now,
            timeframe_minutes=5,
        )
        momentum = self.momentum_analyzer.analyze(
            session_5min,
            symbol=qualified.symbol,
            contract_local_symbol=qualified.contract_local_symbol,
            contract_month=qualified.contract_month,
            created_at=now,
        )
        result = self.detector.detect(
            symbol=qualified.symbol,
            local_symbol=qualified.contract_local_symbol,
            contract_month=qualified.contract_month,
            bars_2min=session_2min,
            bars_5min=session_5min,
            futures_momentum_direction=momentum.momentum_direction,
            detection_time=now,
        )
        signal_rows = pd.DataFrame([signal.as_dict() for signal in result.signals])
        selected = select_priority_orb_signal(
            signal_rows,
            use_priority_ladder=self.config.futures_orb_paper_use_priority_ladder,
        )
        if selected is None:
            return None, management_2min
        candidate = build_official_orb_execution_candidate(
            selected,
            point_values=self.config.futures_point_values,
            contract=qualified.contract,
            candidate_source="FAST_EXECUTION_POLLER",
            detected_at=now,
            bar_minutes=2,
        )
        plan = candidate.as_plan_dict()
        plan["contract_con_id"] = qualified.con_id
        return plan, management_2min

    @staticmethod
    def _merge_execution_candidates(
        candidate_path: Path,
        plans: list[dict[str, Any]],
    ) -> None:
        """Persist selected candidates without discarding pending trade IDs."""
        incoming = pd.DataFrame(plans, columns=EXECUTION_CANDIDATE_COLUMNS)
        existing = pd.DataFrame(columns=EXECUTION_CANDIDATE_COLUMNS)
        if candidate_path.exists() and candidate_path.stat().st_size:
            try:
                existing = pd.read_csv(candidate_path)
            except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
                existing = pd.DataFrame(columns=EXECUTION_CANDIDATE_COLUMNS)
        combined = pd.concat([existing, incoming], ignore_index=True)
        combined = combined.reindex(columns=EXECUTION_CANDIDATE_COLUMNS)
        if not combined.empty:
            combined = combined.drop_duplicates(subset=["trade_id"], keep="last")
        combined.to_csv(candidate_path, index=False)

    def _management_bars_by_signal_id(
        self,
        output_dir: Path,
        now: datetime,
        plans: list[dict[str, Any]],
        bars_by_symbol: dict[str, pd.DataFrame],
        contracts: dict[str, QualifiedFuturesContract],
    ) -> dict[str, pd.DataFrame]:
        result = {
            str(plan.get("signal_id", "")): bars_by_symbol.get(
                str(plan.get("symbol", "")), pd.DataFrame()
            )
            for plan in plans
            if str(plan.get("signal_id", ""))
        }
        state_path = output_dir / f"futures_orb_execution_state_{now:%Y%m%d}.json"
        if not state_path.exists():
            return result
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return result
        for row in (state.get("trades", {}) or {}).values():
            signal_id = str(row.get("signal_id", "") or "")
            symbol = str(row.get("symbol", "") or "").upper()
            qualified = contracts.get(symbol)
            if (
                signal_id and symbol in bars_by_symbol and qualified is not None
                and row.get("local_symbol") == qualified.contract_local_symbol
                and str(row.get("contract_month")) == qualified.contract_month
            ):
                result[signal_id] = bars_by_symbol[symbol]
        return result

    async def _qualified_execution_contracts(
        self,
        data_manager: IBDataManager,
        now: datetime,
    ) -> dict[str, QualifiedFuturesContract]:
        self.qualified_contracts.clear()
        for symbol in self.config.broker_execution_allowed_symbols:
            normalized = symbol.upper()
            qualified = await self.contract_manager.qualify(normalized, data_manager, as_of=now)
            if qualified is not None:
                self.qualified_contracts[normalized] = qualified
        return self.qualified_contracts.copy()

    async def _ensure_connection(self) -> IBDataManager | None:
        if (
            self.data_manager is not None
            and self.data_manager.ib is not None
            and self.data_manager.ib.isConnected()
        ):
            return self.data_manager
        self._disconnect()
        manager = IBDataManager(self.ibkr_config, self.config, self.logger)
        try:
            await manager.connect()
        except Exception as exc:
            self.logger.warning("Fast execution IBKR connection failed: %s", exc)
            return None
        self.data_manager = manager
        self.qualified_contracts.clear()
        print(
            "Official Futures ORB execution connection ready "
            f"(client_id={self.ibkr_config.client_id}, PAPER whitelist MES/M2K)."
        )
        return manager

    def _refresh_research_streams(self, manager, contracts) -> None:
        """Best effort and never awaited by order submission."""
        ib = manager.ib
        if manager is not self.data_manager or ib is None or not ib.isConnected():
            return
        if not hasattr(manager, "research_quotes"):
            manager.research_quotes = {}
        active = {item.con_id: item.contract for item in contracts}
        for con_id in self._research_streams.keys() - active.keys():
            old = self._research_streams.pop(con_id)
            manager.research_quotes.pop(con_id, None)
            if old is not None:
                try:
                    ib.cancelMktData(old)
                except Exception:
                    self.logger.debug("Could not release research quote stream", exc_info=True)
        for con_id, contract in active.items():
            if con_id in self._research_streams:
                continue
            self._research_streams[con_id] = None  # one attempt until reconnect/reselection
            try:
                cache = QuoteCache()
                ticker = ib.reqMktData(contract)
                ticker.updateEvent.connect(cache.update)
                manager.research_quotes[con_id] = cache
                self._research_streams[con_id] = contract
            except Exception:
                self.logger.debug("Research quote stream unavailable for %s", con_id, exc_info=True)

    def _disconnect(self) -> None:
        self._research_streams.clear()
        if self.data_manager is not None:
            self.data_manager.disconnect()
        self.data_manager = None
        self.qualified_contracts.clear()

    def _inside_service_window(self, now: datetime) -> bool:
        if now.weekday() >= 5:
            return False
        start = time.fromisoformat(self.config.futures_orb_session_start)
        force_close = time.fromisoformat(self.config.futures_orb_force_close_time_et)
        service_end = (
            datetime.combine(now.date(), force_close, tzinfo=now.tzinfo)
            + timedelta(minutes=1)
        ).time()
        return start <= now.time() <= service_end

    def _latest_completed_bar_start(
        self,
        now: datetime,
        bar_minutes: int,
    ) -> datetime | None:
        session_start = time.fromisoformat(self.config.futures_orb_session_start)
        minute = now.minute - (now.minute % bar_minutes)
        current_bucket = now.replace(minute=minute, second=0, microsecond=0)
        completed_start = current_bucket - timedelta(minutes=bar_minutes)
        if completed_start.date() != now.date() or completed_start.time() < session_start:
            return None
        return completed_start

    def _as_market_time(self, value: datetime) -> datetime:
        timestamp = pd.Timestamp(value)
        market_zone = ZoneInfo(self.config.market_timezone)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(market_zone)
        else:
            timestamp = timestamp.tz_convert(market_zone)
        return timestamp.to_pydatetime()
