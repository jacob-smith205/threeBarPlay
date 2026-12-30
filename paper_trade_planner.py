"""Risk-based paper trade planning for detected setup signals.

This module creates evaluation-only equity trade plans after valid setup
signals. It never places live orders, never places paper orders, and does not
contain execution logic. The output is a daily CSV ledger that can be reviewed
before order placement is added in a later phase.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig, dated_output_dir
from data_manager import IBDataManager
from setup_detector import SetupSignal


@dataclass(frozen=True, slots=True)
class AccountSizeResult:
    """Resolved account size and where that value came from."""

    account_size: float
    account_size_source: str
    buying_power: float | None = None


@dataclass(frozen=True, slots=True)
class PaperTradePlan:
    """One signal-only paper trade plan row for the daily CSV ledger."""

    trade_plan_id: str
    signal_id: str
    date: str
    ticker: str
    asset_type: str
    direction: str
    setup_type: str
    entry_price: float
    stop_price: float
    target_price: float
    target_r_multiple: float
    risk_per_share: float
    account_size: float
    account_size_source: str
    risk_percent_per_trade: float
    calculated_risk_dollars: float
    use_max_dollar_risk_cap: bool
    max_dollar_risk_per_trade: float
    allowed_risk_dollars: float
    raw_quantity: int
    risk_based_quantity: int
    use_max_share_size_cap: bool
    max_equity_shares_per_trade: int
    share_cap_quantity: int | None
    enable_stock_notional_cap: bool
    stock_max_notional_multiple_of_net_liq: float
    net_liq_quantity: int | None
    buying_power: float | None
    stock_buying_power_utilization: float
    buying_power_quantity: int | None
    final_quantity: int
    quantity_was_capped: bool
    planned_risk_dollars: float
    unused_risk_dollars: float
    position_notional_value: float
    planned_notional: float
    max_allowed_notional: float | None
    buying_power_used: float
    quantity_cap_reason: str
    trade_allowed: bool
    skip_reason: str
    trigger_timestamp: datetime
    status: str
    rejection_reason: str
    paper_order_placement_enabled: bool
    created_at: datetime

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for timestamp_field in ("trigger_timestamp", "created_at"):
            row[timestamp_field] = row[timestamp_field].isoformat()
        return row


PAPER_TRADE_PLAN_CSV_COLUMNS = [field.name for field in fields(PaperTradePlan)]


@dataclass(frozen=True, slots=True)
class PaperTradePlanSaveResult:
    """Counts and path produced by one paper trade plan save."""

    daily_path: Path
    valid_signal_count: int
    plans_created_count: int
    duplicate_plan_count: int
    rejected_plan_count: int
    capped_plan_count: int
    daily_plan_count: int
    planning_enabled: bool
    paper_order_placement_enabled: bool
    account_size: float | None = None
    account_size_source: str = ""


class PaperTradePlanner:
    """Create risk-sized paper trade plans from valid setup signals."""

    def __init__(
        self,
        scanner_config: ScannerConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        """Store sizing configuration while keeping execution disabled."""
        self.config = scanner_config
        self.logger = logger or logging.getLogger(__name__)

    async def create_and_save_trade_plans(
        self,
        *,
        signals: Iterable[SetupSignal],
        data_manager: IBDataManager,
        detection_time: datetime,
        output_dir: Path,
    ) -> PaperTradePlanSaveResult:
        """Create one non-duplicate paper trade plan per detected signal."""
        signal_list = list(signals)
        daily_path = self._daily_path(output_dir, detection_time)

        if not self.config.enable_paper_trade_planning:
            self.logger.info("Paper trade planning is disabled.")
            return PaperTradePlanSaveResult(
                daily_path=daily_path,
                valid_signal_count=len(signal_list),
                plans_created_count=0,
                duplicate_plan_count=0,
                rejected_plan_count=0,
                capped_plan_count=0,
                daily_plan_count=self._existing_plan_count(daily_path),
                planning_enabled=False,
                paper_order_placement_enabled=bool(
                    self.config.enable_paper_order_placement
                ),
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        daily_dataframe = self._read_plan_csv(daily_path)
        outcome_dataframe = self._read_outcome_csv(
            daily_path.parent
            / f"setup_outcomes_{detection_time.strftime('%Y%m%d')}_all.csv"
        )
        outcome_close_times = self._outcome_close_times(outcome_dataframe)
        existing_signal_ids = set(
            daily_dataframe["signal_id"].dropna().astype(str)
        )

        duplicate_count = 0
        signals_to_plan: list[SetupSignal] = []
        seen_signal_ids = set(existing_signal_ids)
        for signal in signal_list:
            signal_id = str(signal.signal_id).strip()
            if signal_id in seen_signal_ids:
                duplicate_count += 1
                self.logger.info(
                    "Paper trade plan already exists for signal %s; skipping duplicate.",
                    signal_id,
                )
                continue

            seen_signal_ids.add(signal_id)
            signals_to_plan.append(signal)

        signals_to_plan.sort(
            key=lambda signal: self._as_market_timestamp(
                getattr(signal, "trigger_timestamp", detection_time)
            )
        )

        if signals_to_plan:
            account_size_result = await self.resolve_account_size(data_manager)
        else:
            account_size_result = AccountSizeResult(0.0, "NOT_USED")

        new_plans: list[PaperTradePlan] = []
        created_count = 0
        rejected_count = 0
        capped_count = 0
        active_positions = self._existing_active_positions(
            daily_dataframe,
            outcome_close_times,
        )

        for signal in signals_to_plan:
            signal_time = self._as_market_timestamp(signal.trigger_timestamp)
            ticker = str(signal.ticker).strip().upper()
            active_positions[ticker] = [
                position
                for position in active_positions.get(ticker, [])
                if position[1] is None or position[1] > signal_time
            ]
            overlap_skip_reason = (
                "ACTIVE_POSITION_SAME_SYMBOL"
                if active_positions.get(ticker)
                else ""
            )
            plan = self._build_trade_plan(
                signal,
                account_size_result=account_size_result,
                created_at=detection_time,
                forced_skip_reason=overlap_skip_reason,
            )
            new_plans.append(plan)
            self.print_trade_plan_summary(plan)

            if plan.status == "PLANNED":
                created_count += 1
                active_positions.setdefault(ticker, []).append(
                    (
                        plan.signal_id,
                        outcome_close_times.get(plan.signal_id),
                    )
                )
                if plan.quantity_was_capped:
                    capped_count += 1
            else:
                rejected_count += 1

        new_dataframe = pd.DataFrame(
            [plan.as_dict() for plan in new_plans],
            columns=PAPER_TRADE_PLAN_CSV_COLUMNS,
        )
        daily_dataframe = self._combine_unique_plan_rows(daily_dataframe, new_dataframe)
        daily_dataframe.to_csv(daily_path, index=False)

        self.logger.info(
            "Paper trade plans saved to %s: created=%s rejected=%s "
            "duplicates=%s capped=%s.",
            daily_path,
            created_count,
            rejected_count,
            duplicate_count,
            capped_count,
        )
        return PaperTradePlanSaveResult(
            daily_path=daily_path,
            valid_signal_count=len(signal_list),
            plans_created_count=created_count,
            duplicate_plan_count=duplicate_count,
            rejected_plan_count=rejected_count,
            capped_plan_count=capped_count,
            daily_plan_count=len(daily_dataframe),
            planning_enabled=True,
            paper_order_placement_enabled=bool(
                self.config.enable_paper_order_placement
            ),
            account_size=(
                account_size_result.account_size if signals_to_plan else None
            ),
            account_size_source=(
                account_size_result.account_size_source if signals_to_plan else ""
            ),
        )

    async def resolve_account_size(self, data_manager: IBDataManager) -> AccountSizeResult:
        """Resolve the account size used for risk sizing.

        NetLiquidation is preferred when enabled because it lets the risk budget
        grow with the paper account. BuyingPower is intentionally ignored.
        """
        buying_power: float | None = None
        try:
            buying_power_value = await data_manager.get_account_summary_value(
                self.config.stock_buying_power_tag
            )
        except Exception as exc:
            self.logger.warning(
                "IBKR BuyingPower lookup failed; continuing with other stock "
                "quantity limits: %s",
                exc,
            )
        else:
            if buying_power_value is not None and buying_power_value > 0:
                buying_power = float(buying_power_value)
            else:
                self.logger.warning(
                    "IBKR BuyingPower was unavailable or invalid; continuing "
                    "with share and NetLiquidation notional limits."
                )

        if self.config.use_ibkr_account_size:
            try:
                account_size = await data_manager.get_account_summary_value(
                    self.config.account_size_tag
                )
            except Exception as exc:
                self.logger.warning(
                    "IBKR account size lookup failed; using fallback account size: %s",
                    exc,
                )
            else:
                if account_size is not None and account_size > 0:
                    return AccountSizeResult(
                        account_size=float(account_size),
                        account_size_source="IBKR_NET_LIQUIDATION",
                        buying_power=buying_power,
                    )
                self.logger.warning(
                    "IBKR %s was unavailable, missing, non-numeric, or <= 0; "
                    "using fallback account size.",
                    self.config.account_size_tag,
                )

            return AccountSizeResult(
                account_size=float(self.config.account_size_fallback),
                account_size_source="FALLBACK",
                buying_power=buying_power,
            )

        configured_account_size = float(self.config.account_size)
        if configured_account_size <= 0:
            self.logger.warning(
                "Configured ACCOUNT_SIZE is <= 0; using fallback account size."
            )
            return AccountSizeResult(
                account_size=float(self.config.account_size_fallback),
                account_size_source="FALLBACK",
                buying_power=buying_power,
            )
        return AccountSizeResult(
            account_size=configured_account_size,
            account_size_source="CONFIG_ACCOUNT_SIZE",
            buying_power=buying_power,
        )

    def create_trade_plan(
        self,
        signal: SetupSignal,
        *,
        account_size_result: AccountSizeResult,
        created_at: datetime,
    ) -> dict:
        """Return a trade plan dictionary for one valid setup signal."""
        return self._build_trade_plan(
            signal,
            account_size_result=account_size_result,
            created_at=created_at,
        ).as_dict()

    def _build_trade_plan(
        self,
        signal: SetupSignal,
        *,
        account_size_result: AccountSizeResult,
        created_at: datetime,
        forced_skip_reason: str = "",
    ) -> PaperTradePlan:
        """Build the dataclass row used for CSV persistence and summaries."""
        ticker = str(signal.ticker).strip().upper()
        direction = str(signal.direction).strip().upper()
        setup_type = str(signal.setup_type).strip().upper()
        signal_id = str(signal.signal_id).strip()
        date_text = created_at.date().isoformat()
        trade_plan_id = "|".join(
            (date_text, ticker, direction, setup_type, signal_id)
        )

        entry_price = self._as_float(getattr(signal, "entry_trigger", None))
        stop_price = self._as_float(getattr(signal, "stop_price", None))
        account_size = float(account_size_result.account_size)
        risk_percent = float(self.config.risk_percent_per_trade)
        target_r_multiple = float(self.config.target_r_multiple)
        calculated_risk_dollars = account_size * risk_percent
        max_dollar_risk = float(self.config.max_dollar_risk_per_trade)
        allowed_risk_dollars = (
            min(calculated_risk_dollars, max_dollar_risk)
            if self.config.use_max_dollar_risk_cap
            else calculated_risk_dollars
        )

        rejection_reason = ""
        risk_per_share = 0.0
        target_price = 0.0
        raw_quantity = 0
        share_cap_quantity: int | None = None
        net_liq_quantity: int | None = None
        buying_power_quantity: int | None = None
        final_quantity = 0
        quantity_was_capped = False
        planned_risk_dollars = 0.0
        unused_risk_dollars = allowed_risk_dollars
        position_notional_value = 0.0
        max_allowed_notional: float | None = None
        buying_power_used = 0.0
        quantity_cap_reason = ""
        buying_power = account_size_result.buying_power

        if entry_price is None or entry_price <= 0:
            rejection_reason = "Missing or invalid entry price"
        elif stop_price is None or stop_price <= 0:
            rejection_reason = "Missing or invalid stop price"
        elif direction == "LONG":
            risk_per_share = entry_price - stop_price
        elif direction == "SHORT":
            risk_per_share = stop_price - entry_price
        else:
            rejection_reason = "Invalid direction"

        if not rejection_reason:
            risk_per_share = self._round(risk_per_share)
            if risk_per_share <= 0:
                rejection_reason = "Invalid risk per share"
            elif target_r_multiple <= 0:
                rejection_reason = "Target price cannot be calculated"
            else:
                target_price = (
                    entry_price + (risk_per_share * target_r_multiple)
                    if direction == "LONG"
                    else entry_price - (risk_per_share * target_r_multiple)
                )
                if target_price <= 0:
                    rejection_reason = "Target price cannot be calculated"
                    raw_quantity = 0
                    final_quantity = 0
                else:
                    raw_quantity = math.floor(allowed_risk_dollars / risk_per_share)
                    if raw_quantity < 1:
                        rejection_reason = "Position size less than 1 share"
                    else:
                        max_shares = int(self.config.max_equity_shares_per_trade)
                        quantity_limits = {"RISK_BASED": raw_quantity}
                        if self.config.use_max_share_size_cap:
                            share_cap_quantity = max_shares
                            quantity_limits["MAX_SHARE_SIZE"] = share_cap_quantity
                        if self.config.enable_stock_notional_cap:
                            max_allowed_notional = account_size * float(
                                self.config.stock_max_notional_multiple_of_net_liq
                            )
                            net_liq_quantity = math.floor(
                                max_allowed_notional / entry_price
                            )
                            quantity_limits["NET_LIQ_NOTIONAL_CAP"] = net_liq_quantity
                        if buying_power is not None and buying_power > 0:
                            buying_power_quantity = math.floor(
                                buying_power
                                * float(self.config.stock_buying_power_utilization)
                                / entry_price
                            )
                            quantity_limits["BUYING_POWER"] = buying_power_quantity

                        final_quantity = min(quantity_limits.values())
                        quantity_was_capped = final_quantity < raw_quantity
                        binding_limits = [
                            name
                            for name, quantity in quantity_limits.items()
                            if name != "RISK_BASED"
                            and quantity == final_quantity
                            and quantity < raw_quantity
                        ]
                        quantity_cap_reason = ",".join(binding_limits)
                        if final_quantity < 1:
                            rejection_reason = (
                                "INSUFFICIENT_BUYING_POWER_OR_NOTIONAL_CAP"
                            )
                        else:
                            planned_risk_dollars = final_quantity * risk_per_share
                            unused_risk_dollars = (
                                allowed_risk_dollars - planned_risk_dollars
                            )
                            position_notional_value = final_quantity * entry_price
                            buying_power_used = position_notional_value

        if not rejection_reason and forced_skip_reason:
            rejection_reason = forced_skip_reason
            final_quantity = 0
            quantity_was_capped = False
            quantity_cap_reason = ""
            planned_risk_dollars = 0.0
            unused_risk_dollars = allowed_risk_dollars
            position_notional_value = 0.0
            buying_power_used = 0.0

        status = "REJECTED" if rejection_reason else "PLANNED"
        skip_reason = rejection_reason
        return PaperTradePlan(
            trade_plan_id=trade_plan_id,
            signal_id=signal_id,
            date=date_text,
            ticker=ticker,
            asset_type="EQUITY",
            direction=direction,
            setup_type=setup_type,
            entry_price=self._round(entry_price),
            stop_price=self._round(stop_price),
            target_price=self._round(target_price),
            target_r_multiple=self._round(target_r_multiple),
            risk_per_share=self._round(risk_per_share),
            account_size=self._round(account_size),
            account_size_source=account_size_result.account_size_source,
            risk_percent_per_trade=self._round(risk_percent),
            calculated_risk_dollars=self._round(calculated_risk_dollars),
            use_max_dollar_risk_cap=bool(self.config.use_max_dollar_risk_cap),
            max_dollar_risk_per_trade=self._round(max_dollar_risk),
            allowed_risk_dollars=self._round(allowed_risk_dollars),
            raw_quantity=raw_quantity,
            risk_based_quantity=raw_quantity,
            use_max_share_size_cap=bool(self.config.use_max_share_size_cap),
            max_equity_shares_per_trade=int(self.config.max_equity_shares_per_trade),
            share_cap_quantity=share_cap_quantity,
            enable_stock_notional_cap=bool(self.config.enable_stock_notional_cap),
            stock_max_notional_multiple_of_net_liq=self._round(
                self.config.stock_max_notional_multiple_of_net_liq
            ),
            net_liq_quantity=net_liq_quantity,
            buying_power=self._round_optional(buying_power),
            stock_buying_power_utilization=self._round(
                self.config.stock_buying_power_utilization
            ),
            buying_power_quantity=buying_power_quantity,
            final_quantity=final_quantity,
            quantity_was_capped=quantity_was_capped,
            planned_risk_dollars=self._round(planned_risk_dollars),
            unused_risk_dollars=self._round(unused_risk_dollars),
            position_notional_value=self._round(position_notional_value),
            planned_notional=self._round(position_notional_value),
            max_allowed_notional=self._round_optional(max_allowed_notional),
            buying_power_used=self._round(buying_power_used),
            quantity_cap_reason=quantity_cap_reason,
            trade_allowed=status == "PLANNED",
            skip_reason=skip_reason,
            trigger_timestamp=signal.trigger_timestamp,
            status=status,
            rejection_reason=rejection_reason,
            paper_order_placement_enabled=bool(
                self.config.enable_paper_order_placement
            ),
            created_at=created_at,
        )

    def print_trade_plan_summary(self, plan: PaperTradePlan) -> None:
        """Print a concise console summary for one newly saved plan."""
        if plan.status == "PLANNED":
            header = (
                "PAPER TRADE PLAN CREATED WITH QUANTITY CAP"
                if plan.quantity_was_capped
                else "PAPER TRADE PLAN CREATED"
            )
        else:
            header = "PAPER TRADE PLAN REJECTED"

        print(header)
        print(f"Ticker: {plan.ticker}")
        print(f"Direction: {plan.direction}")
        print(f"Setup: {plan.setup_type}")
        print(f"Entry: {plan.entry_price}")
        print(f"Stop: {plan.stop_price}")
        print(f"Risk/share: {plan.risk_per_share}")
        print(f"Target R: {plan.target_r_multiple}")
        print(f"Target: {plan.target_price}")
        print(f"Account size: {plan.account_size}")
        print(f"Account size source: {plan.account_size_source}")
        print(f"Risk percent: {plan.risk_percent_per_trade}")
        print(f"Calculated risk: {plan.calculated_risk_dollars}")
        print(f"Allowed risk: {plan.allowed_risk_dollars}")
        print(f"Raw quantity: {plan.raw_quantity}")
        print(f"Max shares: {plan.max_equity_shares_per_trade}")
        print(f"Net liquidation quantity cap: {plan.net_liq_quantity}")
        print(f"Buying power quantity cap: {plan.buying_power_quantity}")
        print(f"Final quantity: {plan.final_quantity}")
        print(f"Quantity capped: {plan.quantity_was_capped}")
        print(f"Quantity cap reason: {plan.quantity_cap_reason or 'None'}")
        print(f"Planned risk: {plan.planned_risk_dollars}")
        print(f"Unused risk: {plan.unused_risk_dollars}")
        print(f"Position notional value: {plan.position_notional_value}")
        if plan.status == "REJECTED":
            print(f"Rejection reason: {plan.rejection_reason}")
        print(f"Order placement enabled: {plan.paper_order_placement_enabled}")

    @staticmethod
    def _daily_path(output_dir: Path, detection_time: datetime) -> Path:
        """Return the daily paper trade plan filename."""
        return dated_output_dir(output_dir, detection_time) / (
            f"paper_trade_plans_{detection_time.strftime('%Y%m%d')}_all.csv"
        )

    def _existing_plan_count(self, daily_path: Path) -> int:
        """Return existing row count while tolerating absent or empty files."""
        return len(self._read_plan_csv(daily_path))

    @staticmethod
    def _read_plan_csv(csv_path: Path) -> pd.DataFrame:
        """Load the existing paper trade plan ledger with stable columns."""
        if not csv_path.exists():
            return pd.DataFrame(columns=PAPER_TRADE_PLAN_CSV_COLUMNS)
        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=PAPER_TRADE_PLAN_CSV_COLUMNS)

        if "signal_id" not in dataframe.columns:
            raise ValueError(f"Paper trade plan CSV is missing signal_id: {csv_path}")
        return dataframe.reindex(columns=PAPER_TRADE_PLAN_CSV_COLUMNS)

    @staticmethod
    def _combine_unique_plan_rows(
        existing: pd.DataFrame,
        new_rows: pd.DataFrame,
    ) -> pd.DataFrame:
        """Append rows and retain the first occurrence of each signal ID."""
        combined = pd.concat((existing, new_rows), ignore_index=True)
        if combined.empty:
            return pd.DataFrame(columns=PAPER_TRADE_PLAN_CSV_COLUMNS)
        combined = combined.dropna(subset=["signal_id"])
        combined = combined.drop_duplicates(subset=["signal_id"], keep="first")
        return combined.reindex(columns=PAPER_TRADE_PLAN_CSV_COLUMNS)

    @staticmethod
    def _read_outcome_csv(csv_path: Path) -> pd.DataFrame:
        """Load the daily stock outcome ledger used by the overlap guard."""
        if not csv_path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(csv_path)
        except (OSError, pd.errors.EmptyDataError):
            return pd.DataFrame()

    def _outcome_close_times(
        self,
        outcomes: pd.DataFrame,
    ) -> dict[str, pd.Timestamp]:
        """Map final stock outcomes to their known Eastern close timestamps."""
        if outcomes.empty:
            return {}
        close_times: dict[str, pd.Timestamp] = {}
        for row in outcomes.to_dict("records"):
            outcome = str(row.get("outcome", "") or "").strip().upper()
            signal_id = str(row.get("signal_id", "") or "").strip()
            timestamp = row.get("outcome_timestamp")
            if outcome not in {"TARGET_HIT", "STOP_HIT", "AMBIGUOUS"}:
                continue
            if not signal_id or timestamp is None or pd.isna(timestamp):
                continue
            close_times[signal_id] = self._as_market_timestamp(timestamp)
        return close_times

    def _existing_active_positions(
        self,
        plans: pd.DataFrame,
        outcome_close_times: dict[str, pd.Timestamp],
    ) -> dict[str, list[tuple[str, pd.Timestamp | None]]]:
        """Return accepted stock plans that may still be active by symbol."""
        active: dict[str, list[tuple[str, pd.Timestamp | None]]] = {}
        if plans.empty:
            return active
        for row in plans.to_dict("records"):
            status = str(row.get("status", "") or "").strip().upper()
            trade_allowed = row.get("trade_allowed")
            allowed = status == "PLANNED"
            if trade_allowed is not None and not pd.isna(trade_allowed):
                allowed = str(trade_allowed).strip().lower() in {
                    "true",
                    "1",
                    "yes",
                }
            if not allowed:
                continue
            ticker = str(row.get("ticker", "") or "").strip().upper()
            signal_id = str(row.get("signal_id", "") or "").strip()
            if ticker and signal_id:
                active.setdefault(ticker, []).append(
                    (signal_id, outcome_close_times.get(signal_id))
                )
        return active

    def _as_market_timestamp(self, value: object) -> pd.Timestamp:
        """Normalize planner timestamps to the configured Eastern market zone."""
        timestamp = pd.Timestamp(value)
        market_zone = ZoneInfo(self.config.market_timezone)
        if timestamp.tzinfo is None:
            return timestamp.tz_localize(market_zone)
        return timestamp.tz_convert(market_zone)

    @staticmethod
    def _as_float(value: Any) -> float | None:
        """Convert a signal value into a float, preserving missing values."""
        numeric_value = pd.to_numeric(value, errors="coerce")
        if pd.isna(numeric_value):
            return None
        return float(numeric_value)

    @staticmethod
    def _round(value: float | None) -> float:
        """Round numeric CSV values without hiding zero/None safeguards."""
        if value is None or pd.isna(value):
            return 0.0
        return round(float(value), 6)

    @staticmethod
    def _round_optional(value: float | None) -> float | None:
        """Round an optional numeric value while preserving unavailable caps."""
        if value is None or pd.isna(value):
            return None
        return round(float(value), 6)
