"""Fail-closed IBKR PAPER execution for official MES/M2K Futures ORB trades.

The theoretical ORB detector and paper simulator remain separate. This module
is the only project component allowed to call ``IB.placeOrder``. It maintains a
persistent execution ledger, reconciles broker state after reconnects, sizes
each new candidate from a fresh NetLiquidation snapshot, and always protects
the actually filled quantity rather than the requested quantity.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
from copy import copy
from dataclasses import asdict, dataclass
from decimal import (
    Decimal,
    InvalidOperation,
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_UP,
)
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig, dated_output_dir
from research_quotes import QUOTE_FIELDS
from data_manager import IBDataManager, IBKRAccountSnapshot
from futures_indicators import add_average_true_range, ratchet_atr_trailing_stop
from futures_orb_execution_candidate import (
    PERMANENT_INVALID_CANDIDATE,
    TRANSIENT_CANDIDATE_INCOMPLETE,
    VALID_CANDIDATE,
    OfficialORBExecutionCandidate,
    build_official_orb_execution_candidate,
    make_official_orb_trade_id,
)


EASTERN = ZoneInfo("America/New_York")
STRATEGY_NAME = "FUTURES_ORB"


EXECUTED_TRADE_COLUMNS = [
    "trade_id",
    "date",
    "symbol",
    "local_symbol",
    "contract_month",
    "contract_con_id",
    "orb_quality_score",
    "orb_quality_bucket",
    *QUOTE_FIELDS,
    "contract_exchange",
    "carried_from_session",
    "orb_window",
    "direction",
    "signal_id",
    "signal_time",
    "signal_bar_start_time",
    "signal_confirmed_time",
    "signal_detected_time",
    "execution_evaluated_time",
    "entry_delay_seconds",
    "max_allowed_entry_delay_seconds",
    "signal_detection_latency_seconds",
    "candidate_first_seen_time",
    "candidate_first_valid_time",
    "entry_submission_time",
    "signal_to_first_seen_seconds",
    "first_seen_to_valid_seconds",
    "signal_to_valid_seconds",
    "signal_to_order_submit_seconds",
    "candidate_status",
    "candidate_source",
    "signal_row_identifier",
    "selected_stop_model",
    "entry_raw",
    "entry_normalized",
    "stop_raw",
    "stop_normalized",
    "risk_distance",
    "validation_result",
    "validation_reason",
    "retryable",
    "retry_count",
    "candidate_previously_incomplete",
    "theoretical_signal_price",
    "point_value",
    "account_net_liquidation_at_sizing",
    "risk_percent_per_trade",
    "calculated_trade_risk_budget",
    "max_open_risk_percent",
    "calculated_max_open_risk_budget",
    "available_funds_at_sizing",
    "buying_power_at_sizing",
    "init_margin_requirement_at_sizing",
    "maintenance_margin_requirement_at_sizing",
    "account_value_timestamp",
    "account_refresh_time",
    "excess_liquidity_at_sizing",
    "risk_dollars_per_contract",
    "contracts_requested",
    "original_contracts_requested",
    "actual_initial_risk",
    "initial_actual_risk",
    "planned_initial_risk",
    "simulation_planned_entry",
    "simulation_stop",
    "simulation_quantity",
    "simulation_risk_per_contract",
    "simulation_initial_risk",
    "actual_risk_per_contract",
    "actual_filled_risk_before_resize",
    "actual_retained_initial_risk",
    "execution_planned_entry",
    "execution_requested_quantity",
    "execution_actual_weighted_entry",
    "execution_actual_filled_quantity",
    "execution_filled_risk_before_resize",
    "execution_retained_quantity",
    "execution_actual_retained_initial_risk",
    "risk_compliant_retained_quantity",
    "risk_reduction_quantity",
    "risk_reduction_order_id",
    "risk_reduction_exit_price",
    "risk_reduction_reason",
    "post_fill_risk_action",
    "post_fill_risk_check_time",
    "margin_check_start_time",
    "margin_check_end_time",
    "margin_check_status",
    "margin_check_message",
    "margin_failure_reason",
    "margin_checked_trade_id",
    "margin_checked_quantity",
    "margin_order_action",
    "margin_order_type",
    "margin_order_tif",
    "margin_order_outside_rth",
    "margin_check_latency_seconds",
    "init_margin_before",
    "initial_margin_change",
    "init_margin_after",
    "maint_margin_before",
    "maintenance_margin_change",
    "maint_margin_after",
    "equity_with_loan_before",
    "equity_with_loan_change",
    "equity_with_loan_after",
    "available_funds_before",
    "available_funds_after_estimate",
    "excess_liquidity_before",
    "excess_liquidity_after_estimate",
    "commission_estimate",
    "min_commission_estimate",
    "max_commission_estimate",
    "commission_currency",
    "margin_warning_text",
    "margin_ibkr_error_codes",
    "margin_ibkr_error_messages",
    "margin_raw_order_state_json",
    "entry_order_id",
    "entry_perm_id",
    "entry_order_type",
    "entry_submit_time",
    "order_submit_time",
    "entry_status",
    "entry_filled_quantity",
    "original_entry_filled_quantity",
    "entry_average_fill_price",
    "original_entry_fill_price",
    "entry_last_fill_time",
    "first_fill_time",
    "final_fill_time",
    "entry_execution_count",
    "exit_execution_count",
    "execution_fill_count",
    "execution_fills_json",
    "weighted_average_exit_price",
    "pre_order_processing_seconds",
    "entry_submission_delay_seconds",
    "time_to_first_fill_seconds",
    "time_to_final_fill_seconds",
    "entry_slippage_points",
    "entry_slippage_dollars",
    "initial_stop_order_id",
    "initial_stop_price",
    "raw_strategy_stop_price",
    "minimum_tick",
    "initial_broker_stop_price",
    "current_active_stop_price",
    "protective_stop_quantity",
    "protective_stop_status",
    "protective_stop_broker_status",
    "protective_stop_original_quantity",
    "protective_stop_cumulative_filled_quantity",
    "protective_stop_remaining_expected_quantity",
    "protective_stop_fill_exec_ids",
    "protective_stop_fill_started_at",
    "protective_stop_reconciliation_pending",
    "protective_stop_reconciliation_deadline",
    "protective_stop_correction_pending",
    "protective_stop_correction_signature",
    "broker_protection_active",
    "protective_stop_retry_count",
    "protective_stop_attempt_count",
    "protective_stop_last_error_code",
    "protective_stop_last_error_message",
    "protective_stop_ack_source",
    "protective_stop_cancel_order_id",
    "protective_stop_cancel_reason",
    "protective_stop_cancel_source",
    "protective_stop_cancel_requested_at",
    "protective_stop_cancel_deadline",
    "protective_stop_cancel_retry_count",
    "protective_stop_cancelled_at",
    "protective_stop_cancel_ack_source",
    "target_1_5R_price",
    "target_1_5R_quantity",
    "original_target_1_5R_quantity",
    "remaining_target_1_5R_quantity",
    "target_1_5R_order_id",
    "target_1_5R_fill_price",
    "target_1_5R_fill_time",
    "target_2R_price",
    "target_2R_quantity",
    "original_target_2R_quantity",
    "remaining_target_2R_quantity",
    "target_2R_order_id",
    "target_2R_fill_price",
    "target_2R_fill_time",
    "runner_quantity",
    "original_runner_quantity",
    "remaining_runner_quantity",
    "runner_trail_method",
    "runner_atr_multiplier",
    "runner_current_stop",
    "runner_stop_updates",
    "runner_exit_price",
    "runner_exit_time",
    "forced_eod_exit",
    "gross_realized_pnl",
    "commission",
    "commission_execution_count",
    "net_realized_pnl",
    "simulation_pnl",
    "simulation_gross_pnl",
    "simulation_net_pnl",
    "simulation_r",
    "execution_pnl",
    "execution_minus_simulation",
    "execution_gross_pnl",
    "execution_net_pnl",
    "execution_r",
    "execution_r_comparable",
    "execution_minus_simulation_pnl",
    "execution_minus_simulation_r",
    "current_position_quantity",
    "active_risk_dollars",
    "risk_released",
    "trade_allowed",
    "execution_status",
    "execution_quality_status",
    "management_valid",
    "management_invalid_reason",
    "execution_anomaly_reasons",
    "status",
    "skip_reason",
    "last_updated",
]

EXECUTION_EVENT_COLUMNS = [
    "event_id",
    "timestamp",
    "event_timestamp",
    "broker_timestamp",
    "trade_id",
    "symbol",
    "event_type",
    "order_role",
    "order_id",
    "perm_id",
    "quantity",
    "price",
    "status",
    "filled",
    "remaining",
    "average_fill_price",
    "last_fill_price",
    "why_held",
    "error_code",
    "error_message",
    "advanced_reject_message",
    "cancel_source",
    "cancel_reason",
    "window_minutes",
    "direction",
    "signal_bar_start_time",
    "signal_confirmed_time",
    "evaluation_time",
    "entry_raw",
    "entry_normalized",
    "selected_stop_model",
    "stop_raw",
    "stop_normalized",
    "risk_distance",
    "point_value",
    "candidate_source",
    "signal_row_identifier",
    "validation_result",
    "validation_reason",
    "retryable",
    "retry_count",
    "freshness_remaining_seconds",
    "order_action",
    "order_type",
    "time_in_force",
    "outside_rth",
    "margin_check_start_time",
    "margin_check_end_time",
    "margin_check_latency_seconds",
    "margin_checked_quantity",
    "margin_result",
    "margin_failure_reason",
    "init_margin_before",
    "initial_margin_change",
    "init_margin_after",
    "maint_margin_before",
    "maintenance_margin_change",
    "maint_margin_after",
    "equity_with_loan_before",
    "equity_with_loan_change",
    "equity_with_loan_after",
    "available_funds_before",
    "available_funds_after_estimate",
    "excess_liquidity_before",
    "excess_liquidity_after_estimate",
    "commission_estimate",
    "min_commission_estimate",
    "max_commission_estimate",
    "commission_currency",
    "margin_warning_text",
    "margin_ibkr_error_codes",
    "margin_ibkr_error_messages",
    "margin_raw_order_state_json",
    "raw_strategy_stop_price",
    "minimum_tick",
    "normalized_broker_stop_price",
    "normalization_mode",
    "broker_protection_active",
    "protective_stop_retry_count",
    "acknowledgement_source",
    "exec_id",
    "commission",
    "message",
]

EXECUTION_SUMMARY_COLUMNS = [
    "date",
    "submitted_trades",
    "active_trades",
    "closed_trades",
    "skipped_candidates",
    "gross_realized_pnl",
    "commission",
    "net_realized_pnl",
    "management_invalid_trades",
    "strategy_valid_net_realized_pnl",
    "simulation_pnl",
    "execution_minus_simulation",
    "unreconciled_symbols",
]


@dataclass(frozen=True, slots=True)
class DynamicRiskDecision:
    """Position-size and max-open-risk result for one fresh account snapshot."""

    trade_risk_budget: float
    max_open_risk_budget: float
    risk_dollars_per_contract: float
    contracts: int
    actual_initial_risk: float
    allowed: bool
    rejection_reason: str


@dataclass(frozen=True, slots=True)
class PostFillRiskDecision:
    """Risk-compliance result based on the actual aggregate entry fill."""

    risk_budget: float
    risk_per_contract: float
    filled_quantity: int
    actual_filled_risk: float
    max_compliant_quantity: int
    retained_quantity: int
    reduction_quantity: int
    action: str


def calculate_post_fill_risk_compliance(
    *,
    actual_entry_fill: float,
    broker_stop_price: float,
    point_value: float,
    filled_quantity: int,
    risk_budget: float,
) -> PostFillRiskDecision:
    """Calculate the position quantity that remains within the original budget."""
    quantity = max(0, int(filled_quantity))
    budget = max(0.0, float(risk_budget))
    risk_per_contract = (
        abs(float(actual_entry_fill) - float(broker_stop_price))
        * float(point_value)
    )
    if quantity <= 0 or risk_per_contract <= 0:
        max_quantity = quantity
    else:
        max_quantity = max(0, math.floor((budget + 1e-9) / risk_per_contract))
    retained = min(quantity, max_quantity)
    reduction = quantity - retained
    action = (
        "KEEP_FULL_POSITION"
        if reduction <= 0
        else (
            "FLATTEN_NO_COMPLIANT_QUANTITY"
            if retained <= 0
            else "REDUCE_TO_COMPLIANT_QUANTITY"
        )
    )
    return PostFillRiskDecision(
        risk_budget=budget,
        risk_per_contract=risk_per_contract,
        filled_quantity=quantity,
        actual_filled_risk=risk_per_contract * quantity,
        max_compliant_quantity=max_quantity,
        retained_quantity=retained,
        reduction_quantity=reduction,
        action=action,
    )


def allocate_futures_orb_management_quantity(
    quantity: int,
    small_size_threshold: int,
) -> tuple[int, int, int]:
    """Apply the existing deterministic 1.5R, 2R, and runner allocation rule."""
    total = max(0, int(quantity))
    if total <= 0:
        return 0, 0, 0
    if total < int(small_size_threshold):
        return total, 0, 0
    runner = max(1, math.floor(total / 3))
    second = max(1, math.floor(total / 3))
    first = total - second - runner
    return first, second, runner


@dataclass(frozen=True, slots=True)
class EntryFreshnessDecision:
    """Completed-bar timing decision for one possible new ORB entry."""

    signal_bar_start: datetime | None
    signal_confirmed_at: datetime | None
    evaluated_at: datetime
    entry_delay_seconds: float | None
    fresh: bool
    rejection_reason: str


@dataclass(frozen=True, slots=True)
class MarginCheckResult:
    """IBKR What-If feasibility result for the exact proposed entry order."""

    passed: bool
    status: str
    message: str
    started_at: datetime
    completed_at: datetime
    failure_reason: str = ""
    trade_id: str = ""
    checked_quantity: int = 0
    order_action: str = ""
    order_type: str = ""
    time_in_force: str = ""
    outside_rth: bool = False
    init_margin_before: float | None = None
    initial_margin_change: float | None = None
    init_margin_after: float | None = None
    maint_margin_before: float | None = None
    maintenance_margin_change: float | None = None
    maint_margin_after: float | None = None
    equity_with_loan_before: float | None = None
    equity_with_loan_change: float | None = None
    equity_with_loan_after: float | None = None
    available_funds_before: float | None = None
    available_funds_after_estimate: float | None = None
    excess_liquidity_before: float | None = None
    excess_liquidity_after_estimate: float | None = None
    commission_estimate: float | None = None
    min_commission_estimate: float | None = None
    max_commission_estimate: float | None = None
    commission_currency: str = ""
    warning_text: str = ""
    completed_time: str = ""
    completed_status: str = ""
    ibkr_error_codes: tuple[int, ...] = ()
    ibkr_error_messages: tuple[str, ...] = ()
    raw_order_state_json: str = "{}"

    @property
    def latency_seconds(self) -> float:
        """Elapsed wall-clock time spent waiting for the broker preflight."""
        return max(0.0, (self.completed_at - self.started_at).total_seconds())


TERMINAL_ORDER_STATUSES = {
    "CANCELLED",
    "APICANCELLED",
    "INACTIVE",
    "REJECTED",
    "VALIDATIONERROR",
}

PROTECTIVE_STOP_ACTIVE_BROKER_STATUSES = {
    "PRESUBMITTED",
    "SUBMITTED",
    "APIUPDATE",
}

PROTECTIVE_STOP_FILLED_BROKER_STATUS = "FILLED"
PROTECTIVE_STOP_CANCEL_PENDING_BROKER_STATUSES = {"PENDINGCANCEL"}
PROTECTIVE_STOP_CANCELLED_BROKER_STATUSES = {"CANCELLED", "APICANCELLED"}


def normalize_futures_order_price(
    price: Any,
    minimum_tick: Any,
    *,
    rounding: str,
) -> float:
    """Normalize a futures price to an exact tick using deterministic rounding."""
    try:
        decimal_price = Decimal(str(price))
        decimal_tick = Decimal(str(minimum_tick))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("Price and minimum tick must be finite numbers.") from exc
    if not decimal_price.is_finite() or not decimal_tick.is_finite() or decimal_tick <= 0:
        raise ValueError("Price and minimum tick must be finite and tick must be positive.")
    mode = str(rounding).strip().upper()
    if mode not in {"UP", "DOWN"}:
        raise ValueError("rounding must be 'UP' or 'DOWN'.")
    tick_units = decimal_price / decimal_tick
    nearest_tick = tick_units.to_integral_value(rounding=ROUND_HALF_UP)
    # Float-derived values that are effectively on a valid tick must not move
    # one extra tick outward (for example 2755.6999999999994 at a 0.10 tick).
    if abs(tick_units - nearest_tick) <= Decimal("1e-9"):
        integral_ticks = nearest_tick
    else:
        if mode == "UP":
            integral_ticks = tick_units.to_integral_value(
                rounding=ROUND_CEILING
            )
        elif mode == "DOWN":
            integral_ticks = tick_units.to_integral_value(
                rounding=ROUND_FLOOR
            )
    return float(integral_ticks * decimal_tick)


def futures_tick_normalization_mode(price: Any, minimum_tick: Any) -> str:
    """Describe whether a price snapped to a near tick or needed outward rounding."""
    try:
        decimal_price = Decimal(str(price))
        decimal_tick = Decimal(str(minimum_tick))
        tick_units = decimal_price / decimal_tick
        nearest_tick = tick_units.to_integral_value(rounding=ROUND_HALF_UP)
    except (InvalidOperation, TypeError, ValueError, ZeroDivisionError):
        return "OUTWARD_ROUND"
    return (
        "SNAP_TO_TICK"
        if abs(tick_units - nearest_tick) <= Decimal("1e-9")
        else "OUTWARD_ROUND"
    )


def normalize_protective_stop_price(
    raw_stop_price: Any,
    minimum_tick: Any,
    position_direction: str,
) -> float:
    """Round a stop outward so normalization never understates trade risk."""
    direction = str(position_direction).strip().upper()
    if direction == "SHORT":
        return normalize_futures_order_price(
            raw_stop_price, minimum_tick, rounding="UP"
        )
    if direction == "LONG":
        return normalize_futures_order_price(
            raw_stop_price, minimum_tick, rounding="DOWN"
        )
    raise ValueError(f"Unsupported protective-stop direction: {position_direction!r}")


def safe_float(value: Any, default: float | None = 0.0) -> float | None:
    """Normalize persisted numeric state without allowing NaN to propagate."""
    if value is None or value is pd.NA:
        return default
    if isinstance(value, str):
        value = value.strip().replace(",", "")
        if not value:
            return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def parse_ibkr_margin_value(value: Any) -> float | None:
    """Normalize finite IBKR margin values and reject unset sentinels."""
    number = safe_float(value, None)
    if number is None or abs(number) > 1e100:
        return None
    return number


def safe_int(value: Any, default: int = 0) -> int:
    """Normalize whole-contract/order identifiers and reject fractional data."""
    number = safe_float(value, None)
    if number is None:
        return default
    rounded = round(number)
    if abs(number - rounded) > 1e-9:
        return default
    return int(rounded)


def evaluate_orb_entry_freshness(
    *,
    signal_bar_start: Any,
    evaluated_at: datetime,
    bar_minutes: int,
    max_delay_seconds: float,
) -> EntryFreshnessDecision:
    """Measure latency from the completed two-minute signal candle close."""
    evaluation = FuturesORBExecutionService._as_et(evaluated_at)
    timestamp = pd.to_datetime(signal_bar_start, errors="coerce")
    if pd.isna(timestamp):
        return EntryFreshnessDecision(
            None, None, evaluation, None, False, "INVALID_SIGNAL_TIMESTAMP"
        )
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(EASTERN)
    else:
        timestamp = timestamp.tz_convert(EASTERN)
    confirmed = timestamp + pd.Timedelta(minutes=max(1, int(bar_minutes)))
    delay = (pd.Timestamp(evaluation) - confirmed).total_seconds()
    if delay < 0:
        reason = "SIGNAL_BAR_NOT_COMPLETE"
        fresh = False
    elif delay > float(max_delay_seconds):
        reason = "STALE_ORB_ENTRY"
        fresh = False
    else:
        reason = ""
        fresh = True
    return EntryFreshnessDecision(
        timestamp.to_pydatetime(),
        confirmed.to_pydatetime(),
        evaluation,
        delay,
        fresh,
        reason,
    )


def calculate_dynamic_futures_risk(
    *,
    net_liquidation: float,
    risk_percent_per_trade: float,
    max_open_risk_percent: float,
    risk_dollars_per_contract: float,
    active_open_risk: float,
) -> DynamicRiskDecision:
    """Size whole contracts from current NetLiquidation and enforce active risk."""
    trade_budget = max(0.0, float(net_liquidation) * risk_percent_per_trade)
    max_open_budget = max(0.0, float(net_liquidation) * max_open_risk_percent)
    if risk_dollars_per_contract <= 0 or trade_budget <= 0:
        return DynamicRiskDecision(
            trade_budget,
            max_open_budget,
            risk_dollars_per_contract,
            0,
            0.0,
            False,
            "INVALID_RISK_PER_CONTRACT",
        )

    contracts = math.floor((trade_budget + 1e-9) / risk_dollars_per_contract)
    if contracts < 1:
        return DynamicRiskDecision(
            trade_budget,
            max_open_budget,
            risk_dollars_per_contract,
            0,
            0.0,
            False,
            "RISK_TOO_HIGH_FOR_ONE_CONTRACT",
        )

    actual_risk = contracts * risk_dollars_per_contract
    if actual_risk > trade_budget + 1e-6:
        return DynamicRiskDecision(
            trade_budget,
            max_open_budget,
            risk_dollars_per_contract,
            contracts,
            actual_risk,
            False,
            "TRADE_RISK_BUDGET_EXCEEDED",
        )
    if active_open_risk + actual_risk > max_open_budget + 1e-6:
        return DynamicRiskDecision(
            trade_budget,
            max_open_budget,
            risk_dollars_per_contract,
            contracts,
            actual_risk,
            False,
            "MAX_DYNAMIC_OPEN_RISK_EXCEEDED",
        )
    return DynamicRiskDecision(
        trade_budget,
        max_open_budget,
        risk_dollars_per_contract,
        contracts,
        actual_risk,
        True,
        "",
    )


def calculate_official_futures_orb_size(
    *,
    net_liquidation: float,
    entry_price: float | None,
    stop_price: float | None,
    point_value: float | None,
    risk_percent_per_trade: float,
    max_open_risk_percent: float,
    active_open_risk: float,
) -> DynamicRiskDecision:
    """Canonical official ORB sizing for simulation and broker execution."""
    entry = safe_float(entry_price, None)
    stop = safe_float(stop_price, None)
    multiplier = safe_float(point_value, None)
    risk_per_contract = (
        abs(entry - stop) * multiplier
        if entry is not None and stop is not None and multiplier is not None
        else 0.0
    )
    return calculate_dynamic_futures_risk(
        net_liquidation=net_liquidation,
        risk_percent_per_trade=risk_percent_per_trade,
        max_open_risk_percent=max_open_risk_percent,
        risk_dollars_per_contract=risk_per_contract,
        active_open_risk=active_open_risk,
    )


class FuturesORBExecutionGate:
    """Lowest-layer whitelist and paper-account lock for every broker order."""

    def __init__(self, config: ScannerConfig) -> None:
        self.config = config

    def validate(
        self,
        *,
        strategy: str,
        symbol: str,
        connected_account: str | None,
        trade_id: str,
        submitted_trade_ids: set[str],
        new_entry: bool,
    ) -> tuple[bool, str]:
        """Return a local rejection before IBKR can see an unsafe order."""
        strategy_name = str(strategy).strip().upper()
        normalized_symbol = str(symbol).strip().upper()
        account = str(connected_account or "").strip()
        expected = str(self.config.expected_ibkr_paper_account or "").strip()

        if strategy_name not in {
            value.upper() for value in self.config.broker_execution_allowed_strategies
        }:
            return False, "STRATEGY_NOT_EXECUTION_WHITELISTED"
        if normalized_symbol not in {
            value.upper() for value in self.config.broker_execution_allowed_symbols
        }:
            return False, "SYMBOL_NOT_EXECUTION_WHITELISTED"
        if self.config.enable_ibkr_live_order_placement:
            return False, "LIVE_ORDER_PLACEMENT_MUST_REMAIN_DISABLED"
        if not self.config.enable_ibkr_paper_order_placement:
            return False, "IBKR_PAPER_ORDER_PLACEMENT_DISABLED"
        if new_entry and self.config.futures_use_delayed_data_test_mode:
            return False, "DELAYED_DATA_EXECUTION_BLOCKED"
        if self.config.require_expected_ibkr_account and not expected:
            return False, "EXPECTED_PAPER_ACCOUNT_NOT_CONFIGURED"
        if not account or (expected and account != expected):
            return False, "ACCOUNT_MISMATCH_ORDER_PLACEMENT_DISABLED"
        if not any(
            account.upper().startswith(prefix.upper())
            for prefix in self.config.ibkr_paper_account_prefixes
        ):
            return False, "ACCOUNT_NOT_CONFIRMED_AS_PAPER"
        if new_entry and self.config.futures_orb_execution_kill_switch:
            return False, "EXECUTION_KILL_SWITCH_ACTIVE"
        if new_entry and trade_id in submitted_trade_ids:
            return False, "DUPLICATE_TRADE_ID"
        return True, ""


class FuturesORBExecutionService:
    """Submit and manage only whitelisted MES/M2K IBKR PAPER orders."""

    def __init__(
        self,
        config: ScannerConfig,
        logger: logging.Logger | None = None,
        order_factory: Any | None = None,
        clock: Any | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.gate = FuturesORBExecutionGate(config)
        self.order_factory = order_factory
        self._clock = clock or (lambda: datetime.now(EASTERN))
        self._broker_open_trades: list[Any] = []
        self._position_contracts: dict[int, Any] = {}
        self._cycle_state_path: Path | None = None
        self._active_state: dict[str, Any] | None = None
        self._active_output_dir: Path | None = None
        self._event_bound_ib: Any | None = None
        self._attached_trade_events: set[tuple[int, str]] = set()
        self._active_margin_context: dict[str, Any] | None = None
        self._last_event_timestamp: datetime | None = None

    async def process_cycle(
        self,
        data_manager: IBDataManager,
        *,
        plan_path: Path,
        qualified_contracts: dict[str, Any],
        bars_by_signal_id: dict[str, pd.DataFrame],
        as_of: datetime,
        allow_new_entries: bool = True,
    ) -> None:
        """Reconcile, manage existing positions, and optionally submit entries."""
        now = self._as_et(as_of)
        output_dir = plan_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        state_path = output_dir / f"futures_orb_execution_state_{now:%Y%m%d}.json"
        self._cycle_state_path = state_path
        state = self._load_state(state_path, now)
        self._normalize_execution_state(state)
        self._active_state = state
        self._active_output_dir = output_dir
        self._ensure_ib_event_handlers(data_manager.ib)

        try:
            await self.reconcile(data_manager, state, qualified_contracts, now)
            if not state.get("reconciliation_ok"):
                return
            await self._manage_existing(
                data_manager,
                state,
                qualified_contracts,
                bars_by_signal_id,
                now,
            )
            plans = pd.DataFrame()
            if plan_path.exists():
                plans = pd.read_csv(plan_path)
                self._refresh_simulation_comparison(state, plans, now=now)
            official_simulation_path = (
                output_dir
                / f"futures_orb_paper_trade_plans_{now:%Y%m%d}_all.csv"
            )
            if official_simulation_path.exists():
                official_plans = pd.read_csv(official_simulation_path)
                self._refresh_simulation_comparison(
                    state,
                    official_plans,
                    now=now,
                )
            if allow_new_entries and not plans.empty:
                await self._process_new_candidates(
                    data_manager,
                    state,
                    plans,
                    qualified_contracts,
                    now,
                )
        except Exception as exc:
            self.logger.exception("Official Futures ORB execution cycle failed closed.")
            self._event(
                state,
                now,
                "",
                "",
                "EXECUTION_CYCLE_ERROR",
                None,
                None,
                None,
                "ERROR",
                str(exc),
                error_message=str(exc),
            )
        finally:
            self._normalize_execution_state(state)
            self._save_state(state_path, state)
            self._write_outputs(output_dir, now, state)

    def refresh_official_simulation_outputs(
        self,
        output_dir: Path,
        as_of: datetime,
    ) -> bool:
        """Attach a completed official simulation without contacting the broker."""
        now = self._as_et(as_of)
        state_path = output_dir / f"futures_orb_execution_state_{now:%Y%m%d}.json"
        plan_path = (
            output_dir
            / f"futures_orb_paper_trade_plans_{now:%Y%m%d}_all.csv"
        )
        if not state_path.exists() or not plan_path.exists():
            return False
        state = self._load_state(state_path, now)
        self._normalize_execution_state(state)
        plans = pd.read_csv(plan_path)
        self._refresh_simulation_comparison(state, plans, now=now)
        self._save_state(state_path, state)
        self._write_outputs(output_dir, now, state)
        return True

    async def reconcile(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        qualified_contracts: dict[str, Any],
        now: datetime,
    ) -> None:
        """Merge IBKR open orders, executions, and positions into local state."""
        ib = data_manager.ib
        if ib is None or not ib.isConnected():
            raise RuntimeError("IBKR is not connected for execution reconciliation.")
        accounts = getattr(ib, "managedAccounts", None)
        if accounts is not None and self.config.expected_ibkr_paper_account not in accounts():
            state["reconciliation_ok"] = False
            state["reconciliation_error"] = "EXPECTED_PAPER_ACCOUNT_NOT_CONNECTED"
            return
        try:
            try:
                open_trades = list(await asyncio.wait_for(ib.reqAllOpenOrdersAsync(), timeout=10))
            except (AttributeError, TypeError):
                open_trades = list(await asyncio.wait_for(ib.reqOpenOrdersAsync(), timeout=10))
            fills = list(await asyncio.wait_for(ib.reqExecutionsAsync(), timeout=10))
            fill_versions = {
                trade_id: dict(row.get("execution_fills_by_exec_id") or {})
                for trade_id, row in state.get("trades", {}).items()
            }
            positions = list(await asyncio.wait_for(ib.reqPositionsAsync(), timeout=10))
            pending_refs = {
                row.get("_pending_exit_ref") for row in state.get("trades", {}).values()
                if row.get("_pending_exit_ref")
            }
            completed_trades = []
            if pending_refs and hasattr(ib, "reqCompletedOrdersAsync"):
                try:
                    completed_trades = list(await asyncio.wait_for(
                        ib.reqCompletedOrdersAsync(apiOnly=True), timeout=5
                    ))
                except Exception as exc:
                    self.logger.warning("Pending exit completion lookup failed: %s", exc)
        except Exception as exc:
            self.logger.error("Execution reconciliation failed closed: %s", exc)
            state["reconciliation_ok"] = False
            state["reconciliation_error"] = str(exc)
            return

        self._broker_open_trades = open_trades
        state["reconciliation_ok"] = True
        state["reconciliation_error"] = ""
        trades = state.setdefault("trades", {})
        self._restore_prior_session_positions(state, open_trades, positions, now)
        submitted = set(state.setdefault("submitted_trade_ids", []))

        known_refs: dict[str, str] = {}
        for trade_id, local_trade in trades.items():
            for ref_key in ("broker_entry_ref", "broker_stop_ref"):
                order_ref = str(local_trade.get(ref_key, "") or "")
                if order_ref:
                    known_refs[order_ref] = trade_id
            for order_ref in (local_trade.get("broker_exit_refs", {}) or {}).values():
                if str(order_ref or ""):
                    known_refs[str(order_ref)] = trade_id
        for broker_trade in open_trades:
            order = getattr(broker_trade, "order", None)
            order_account = str(getattr(order, "account", "") or "").strip()
            expected = str(self.config.expected_ibkr_paper_account or "").strip()
            if expected and order_account and order_account != expected:
                continue
            order_ref = str(getattr(order, "orderRef", "") or "")
            matched_trade_id = known_refs.get(order_ref)
            if matched_trade_id:
                local_trade = trades.get(matched_trade_id, {})
                role = self._order_role_for_ref(local_trade, order_ref)
                broker_contract = getattr(broker_trade, "contract", None)
                if broker_contract is not None and not self._matches_contract(local_trade, broker_contract):
                    if local_trade.get("symbol") not in state.setdefault("blocked_symbols", []):
                        state["blocked_symbols"].append(local_trade.get("symbol"))
                    self._flag_execution_anomaly(
                        state, local_trade, now, "BROKER_ORDER_CONTRACT_MISMATCH",
                        f"Broker order {self._order_id(broker_trade)} does not match recorded contract.",
                    )
                    continue
                self._attach_trade_events(
                    broker_trade,
                    local_trade,
                    state,
                    role,
                )
                if role == "ENTRY":
                    local_trade["entry_order_id"] = self._order_id(broker_trade)
                    local_trade["entry_status"] = self._trade_status(broker_trade)
                    self._update_entry_exposure(local_trade, broker_trade)
                if (
                    role == "PROTECTIVE_STOP"
                    and self._normalized_status(self._trade_status(broker_trade))
                    in PROTECTIVE_STOP_ACTIVE_BROKER_STATUSES
                    and not self._expected_protective_stop_cancellation(
                        local_trade,
                        order_id=self._order_id(broker_trade),
                    )
                ):
                    pending = safe_int(local_trade.get("_protective_stop_pending_generation"), 0)
                    if pending and self._activate_protective_stop(
                        state, local_trade, broker_trade, pending, now,
                        acknowledgement_source="BROKER_RECONCILIATION",
                    ):
                        continue
                    if pending:
                        # This snapshot disproves the pending parameters. Let
                        # synchronization use the broker's observed revision.
                        self._clear_pending_protective_stop_request(local_trade)
                    stop_quantity = self._working_protective_stop_quantity(
                        broker_trade, execution_filled=self._protective_stop_fill_total(local_trade)
                    )
                    current_quantity = safe_int(
                        local_trade.get("current_position_quantity"), 0
                    )
                    covers_position = (
                        current_quantity > 0 and stop_quantity == current_quantity
                    )
                    local_trade.update(
                        {
                            "protective_stop_order_id": self._order_id(
                                broker_trade
                            ),
                            "protective_stop_status": (
                                "STOP_ACTIVE"
                                if covers_position
                                else "STOP_COVERAGE_MISMATCH"
                            ),
                            "protective_stop_broker_status": self._trade_status(
                                broker_trade
                            ),
                            "broker_protection_active": covers_position,
                            "protective_stop_full_coverage": covers_position,
                            "protective_stop_quantity": stop_quantity,
                            "current_active_stop_price": self._number(
                                getattr(order, "auxPrice", None)
                            ),
                        }
                    )
            if order_ref.startswith("ORB|") and order_ref not in known_refs:
                symbol = self._contract_symbol(getattr(broker_trade, "contract", None))
                state.setdefault("blocked_symbols", [])
                if symbol and symbol not in state["blocked_symbols"]:
                    state["blocked_symbols"].append(symbol)
                self._event(
                    state,
                    now,
                    "",
                    symbol,
                    "UNRECONCILED_EXISTING_ORDER",
                    getattr(order, "orderId", None),
                    None,
                    None,
                    "BLOCKED",
                    "Broker ORB order could not be matched confidently.",
                )

        callback_changed_trades = {
            trade_id for trade_id, row in trades.items()
            if row.get("execution_fills_by_exec_id", {}) != fill_versions.get(trade_id, {})
        }
        for fill in fills:
            execution = getattr(fill, "execution", None)
            order_ref = str(getattr(execution, "orderRef", "") or "")
            matched_trade_id = known_refs.get(order_ref)
            if not matched_trade_id:
                continue
            local_trade = trades.get(matched_trade_id, {})
            order_role = self._order_role_for_ref(local_trade, order_ref)
            self._record_execution_fill(
                local_trade,
                fill,
                order_role=order_role,
            )
            self._apply_commission_report(
                state,
                local_trade,
                fill,
                getattr(fill, "commissionReport", None),
                now,
                order_role=order_role,
            )

        for local_trade in trades.values():
            self._recompute_execution_accounting(local_trade)

        positions_by_symbol: dict[tuple[str, int], float] = {}
        self._position_contracts.clear()
        live_refs = {
            str(getattr(trade.order, "orderRef", "") or "")
            for trade in open_trades if not self._trade_done(trade)
        }
        completed_refs = {
            str(getattr(trade.order, "orderRef", "") or "")
            for trade in [*open_trades, *completed_trades] if self._trade_done(trade)
        }
        for trade in trades.values():
            pending_ref = trade.get("_pending_exit_ref")
            if pending_ref and pending_ref not in live_refs:
                filled = sum(
                    safe_int(fill.get("quantity"), 0)
                    for fill in (trade.get("execution_fills_by_exec_id") or {}).values()
                    if fill.get("order_ref") == pending_ref
                )
                if pending_ref in completed_refs or filled >= safe_int(
                    trade.get("_pending_exit_quantity"), 1
                ):
                    trade.pop("_pending_exit_ref", None)
                else:
                    self._flag_execution_anomaly(
                        state, trade, now, "UNCONFIRMED_PENDING_EXIT",
                        f"Closing action {pending_ref} has no terminal broker evidence.",
                    )
            if self._entry_order_unsettled(trade) and trade.get("broker_entry_ref") not in live_refs:
                # Successful broker snapshot says no entry remainder is working.
                trade["entry_status"] = (
                    "Filled" if safe_int(trade.get("entry_filled_quantity"), 0)
                    >= safe_int(trade.get("contracts_requested"), 1) else "Cancelled"
                )
        expected_account = str(self.config.expected_ibkr_paper_account or "").strip()
        for position in positions:
            position_account = str(getattr(position, "account", "") or "").strip()
            if expected_account and position_account and position_account != expected_account:
                continue
            symbol = self._contract_symbol(getattr(position, "contract", None))
            if symbol not in self._allowed_symbols():
                continue
            quantity = safe_float(getattr(position, "position", 0.0), 0.0) or 0.0
            if abs(quantity) > 1e-9:
                position_contract = position.contract
                con_id = safe_int(getattr(position_contract, "conId", None), 0)
                key = (symbol, con_id)
                positions_by_symbol[key] = positions_by_symbol.get(key, 0.0) + quantity
                if con_id:
                    self._position_contracts[con_id] = position_contract

        occupied_trade_ids: set[str] = set()
        for (symbol, con_id), quantity in positions_by_symbol.items():
            matches = [
                (trade_id, trade)
                for trade_id, trade in trades.items()
                if trade.get("symbol") == symbol
                and trade.get("entry_submitted")
                and not str(trade.get("status", "")).startswith("SKIPPED")
                and (not str(trade.get("status", "")).startswith("CLOSED")
                     or self._entry_order_unsettled(trade))
                and (trade.get("direction") == "LONG") == (quantity > 0)
                and (
                    not con_id
                    or self._matches_contract(trade, self._position_contracts[con_id])
                )
            ]
            if len(matches) != 1:
                if symbol not in state.setdefault("blocked_symbols", []):
                    state["blocked_symbols"].append(symbol)
                for row in trades.values():
                    if (
                        con_id and row.get("entry_submitted")
                        and safe_int(row.get("contract_con_id"), 0) == con_id
                        and (row.get("direction") == "LONG") != (quantity > 0)
                    ):
                        self._flag_execution_anomaly(
                            state, row, now, "UNEXPECTED_REVERSE_POSITION",
                            f"Broker conId={con_id} reports signed position {quantity}.",
                        )
                key = f"{symbol}|{con_id}|{quantity}"
                known = state.setdefault("unmatched_position_keys", [])
                if key in known:
                    continue
                known.append(key)
                self._event(
                    state,
                    now,
                    "",
                    symbol,
                    "UNRECONCILED_EXISTING_POSITION",
                    None,
                    abs(quantity),
                    None,
                    "BLOCKED",
                    f"Unmatched broker position conId={con_id}; manual review required.",
                )
                continue
            trade_id, local_trade = matches[0]
            occupied_trade_ids.add(trade_id)
            if con_id:
                local_trade["contract_con_id"] = con_id
            if trade_id not in callback_changed_trades:
                broker_quantity = safe_int(abs(quantity), 0)
                ledger_quantity = self._remaining_position_from_execution_ledger(local_trade)
                if (
                    ledger_quantity is not None and ledger_quantity < broker_quantity
                    and self._non_stop_exit_fill_total(local_trade) > 0
                ):
                    # A snapshot that trails a known exit must not increase a
                    # stop or authorize another close. Wait for a matching view.
                    local_trade["_position_snapshot_conflict"] = True
                    local_trade["current_position_quantity"] = ledger_quantity
                    first_conflict = pd.to_datetime(
                        local_trade.setdefault("_position_snapshot_conflict_at", now.isoformat()),
                        errors="coerce", utc=True,
                    )
                    if not pd.isna(first_conflict) and (
                        now - first_conflict
                    ).total_seconds() >= self.config.futures_orb_protective_stop_fill_grace_seconds:
                        self._flag_execution_anomaly(
                            state, local_trade, now, "POSITION_SNAPSHOT_CONFLICT",
                            f"Broker={broker_quantity}; newer closing fills imply {ledger_quantity}.",
                        )
                else:
                    local_trade.pop("_position_snapshot_conflict", None)
                    local_trade.pop("_position_snapshot_conflict_at", None)
                    local_trade["current_position_quantity"] = broker_quantity
            local_trade["status"] = "ACTIVE"
            local_trade["execution_status"] = "ACTIVE"
            entry_fills = self._matching_fills(
                fills,
                local_trade.get("broker_entry_ref"),
            )
            if entry_fills:
                recovered_price = self._weighted_fill_price(entry_fills)
                recovered_quantity = sum(
                    safe_int(
                        getattr(getattr(fill, "execution", None), "shares", None),
                        0,
                    )
                    for fill in entry_fills
                )
                if recovered_price is not None:
                    local_trade["entry_average_fill_price"] = recovered_price
                    local_trade["entry_filled_quantity"] = max(
                        safe_int(local_trade.get("entry_filled_quantity"), 0),
                        recovered_quantity,
                    )
                    local_trade["entry_last_fill_time"] = self._fill_time_text(
                        entry_fills[-1]
                    )
                    self._initialize_actual_management(local_trade)
            submitted.add(trade_id)

        for trade_id, trade in trades.items():
            if not trade.get("entry_submitted"):
                continue
            submitted.add(trade_id)
            symbol = trade.get("symbol", "")
            current_quantity = safe_int(trade.get("current_position_quantity"), 0)
            if (
                any(root == symbol for root, _ in positions_by_symbol)
                and trade_id not in occupied_trade_ids
            ):
                trade["_position_identity_unconfirmed"] = True
                continue
            trade.pop("_position_identity_unconfirmed", None)
            if (
                current_quantity <= 0
                and trade_id not in occupied_trade_ids
                and self._expected_protective_stop_cancellation(trade)
            ):
                current_stop = self._find_current_protective_trade(trade)
                broker_status = (
                    self._trade_status(current_stop)
                    if current_stop is not None
                    else str(trade.get("protective_stop_broker_status") or "")
                )
                normalized_status = self._normalized_status(broker_status)
                if normalized_status in PROTECTIVE_STOP_CANCELLED_BROKER_STATUSES:
                    self._complete_protective_stop_cancellation(
                        state,
                        trade,
                        now,
                        broker_status=broker_status,
                        acknowledgement_source="BROKER_RECONCILIATION",
                    )
                elif (
                    normalized_status
                    in PROTECTIVE_STOP_CANCEL_PENDING_BROKER_STATUSES
                ):
                    self._mark_protective_stop_cancel_pending(
                        state,
                        trade,
                        now,
                        broker_status=broker_status,
                    )
                elif current_stop is None:
                    if self._protective_stop_cancel_deadline_expired(trade, now):
                        # reqAllOpenOrders is authoritative for working orders.
                        # Once the requested stop is absent after the bounded
                        # wait, reconciliation can safely retire local state.
                        self._complete_protective_stop_cancellation(
                            state,
                            trade,
                            now,
                            broker_status="Cancelled",
                            acknowledgement_source="BROKER_ORDER_ABSENT",
                        )
                    else:
                        self._log_protective_stop_cancel_wait(
                            state,
                            trade,
                            now,
                            broker_status=broker_status,
                        )
                elif (
                    normalized_status in PROTECTIVE_STOP_ACTIVE_BROKER_STATUSES
                    and (
                        trade.get("protective_stop_status") == "STOP_CANCELLED"
                        or self._protective_stop_cancel_deadline_expired(trade, now)
                    )
                ):
                    self._request_protective_stop_cancellation(
                        ib,
                        state,
                        trade,
                        current_stop,
                        now,
                        reason=str(
                            trade.get("protective_stop_cancel_reason")
                            or "BROKER_RECONCILIATION_POSITION_FLAT"
                        ),
                        retry=True,
                    )
                else:
                    self._log_protective_stop_cancel_wait(
                        state,
                        trade,
                        now,
                        broker_status=broker_status,
                    )
                continue
            if str(trade.get("status", "")).startswith(("CLOSED", "SKIPPED")):
                continue
            entry_filled = safe_int(trade.get("entry_filled_quantity"), 0)
            entry_status = self._normalized_status(trade.get("entry_status"))
            if (
                trade_id not in occupied_trade_ids
                and not any(root == symbol for root, _ in positions_by_symbol)
                and entry_filled <= 0
                and current_quantity <= 0
                and entry_status in TERMINAL_ORDER_STATUSES
            ):
                self._mark_terminal_unfilled(
                    state,
                    trade,
                    now,
                    status=entry_status,
                    message="Reconciliation confirmed a terminal entry with zero fills.",
                )
                continue
            if (
                trade_id not in occupied_trade_ids and entry_filled > 0
                and trade_id not in callback_changed_trades
                and not self._entry_order_unsettled(trade)
                and not trade.get("_pending_exit_ref")
                and not any(root == symbol for root, _ in positions_by_symbol)
            ):
                trade.pop("_position_snapshot_conflict", None)
                trade["current_position_quantity"] = 0
                stop_fills = self._matching_fills(
                    fills,
                    trade.get("broker_stop_ref"),
                )
                if stop_fills:
                    stop_fill_price = self._weighted_fill_price(stop_fills)
                    trade["runner_exit_price"] = stop_fill_price
                    trade["runner_exit_time"] = self._fill_time_text(stop_fills[-1])
                    active_stop = self._find_active_protective_trade(trade)
                    lifecycle = self._refresh_protective_stop_fill_lifecycle(
                        state,
                        trade,
                        active_stop,
                        now,
                    )
                    if lifecycle == "STOP_FILLED":
                        trade["status"] = "CLOSED_STOP_FILLED"
                        trade["execution_status"] = "CLOSED_STOP_FILLED"
                    else:
                        trade["status"] = "ACTIVE"
                        trade["execution_status"] = "ACTIVE"
                elif entry_status in TERMINAL_ORDER_STATUSES | {"FILLED"}:
                    trade["status"] = "CLOSED"
                    trade["execution_status"] = "CLOSED"
                trade["active_risk_dollars"] = 0.0
                trade["risk_released"] = True

        for trade in trades.values():
            if not trade.get("entry_submitted") or trade.get("_position_identity_unconfirmed"):
                continue
            symbol = str(trade.get("symbol", "")).upper()
            contract = self._management_contract(trade, qualified_contracts)
            if contract is None:
                continue
            current_quantity = safe_int(trade.get("current_position_quantity"), 0)
            if current_quantity <= 0:
                if (
                    trade.get("protective_stop_status") == "STOP_FILLING"
                    or self._find_active_protective_trade(trade) is not None
                ):
                    await self._synchronize_protective_stop(
                        data_manager,
                        state,
                        trade,
                        contract,
                        now,
                        reason="STOP_FILLING_FLAT_RECONCILIATION",
                        desired_quantity=0,
                    )
                continue
            if str(trade.get("status", "")).startswith(("CLOSED", "SKIPPED")):
                continue
            pending_exit_quantity = self._pending_broker_exit_quantity(trade)
            if (
                safe_int(trade.get("_protective_stop_pending_generation"), 0) > 0
                and self._find_current_protective_trade(trade) is None
            ):
                self._clear_pending_protective_stop_request(trade)
            if trade.get("_position_snapshot_conflict"):
                stop = self._find_active_protective_trade(trade)
                if stop is not None and current_quantity > 0:
                    self._emergency_cap_protective_stop(
                        state, trade, stop, now, reason="POSITION_SNAPSHOT_CONFLICT"
                    )
                continue
            desired_quantity = current_quantity
            allow_undercoverage = False
            if pending_exit_quantity:
                desired_quantity = max(0, current_quantity - pending_exit_quantity)
                allow_undercoverage = desired_quantity > 0
                if desired_quantity == 0:
                    continue
            await self._synchronize_protective_stop(
                data_manager,
                state,
                trade,
                contract,
                now,
                reason="BROKER_RECONCILIATION",
                desired_quantity=desired_quantity,
                allow_temporary_undercoverage=allow_undercoverage,
            )
            if self._entry_order_unsettled(trade):
                submitted_at = pd.to_datetime(trade.get("entry_submit_time"), errors="coerce", utc=True)
                if not pd.isna(submitted_at) and (
                    now - submitted_at
                ).total_seconds() >= self.config.futures_orb_execution_fill_timeout_seconds:
                    entry = next(
                        (item for item in open_trades if self._order_id(item) == trade["entry_order_id"]),
                        None,
                    )
                    if entry is not None:
                        self._cancel_broker_order(
                            ib, state, trade, entry, order_role="ENTRY",
                            reason="RECOVERED_ENTRY_REMAINDER_TIMEOUT", now=now,
                        )

        state["submitted_trade_ids"] = sorted(submitted)
        state["last_reconciled"] = now.isoformat()

    async def _process_new_candidates(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        plans: pd.DataFrame,
        qualified_contracts: dict[str, Any],
        now: datetime,
    ) -> None:
        if plans.empty or not state.get("reconciliation_ok", False):
            return
        candidates = plans[
            plans["symbol"].astype(str).str.upper().isin(self._allowed_symbols())
        ].copy()
        if candidates.empty:
            return
        candidates["_signal_time"] = pd.to_datetime(
            candidates["selected_signal_time_et"], errors="coerce"
        )
        candidates = candidates.sort_values(["_signal_time", "symbol"])

        for raw_plan in candidates.to_dict("records"):
            symbol = str(raw_plan.get("symbol", "")).strip().upper()
            candidate = build_official_orb_execution_candidate(
                raw_plan,
                point_values=self.config.futures_point_values,
                contract=self._contract_object(qualified_contracts.get(symbol)),
                candidate_source=str(
                    raw_plan.get("candidate_source") or "FAST_EXECUTION_POLLER"
                ),
                detected_at=raw_plan.get("signal_detected_time"),
                bar_minutes=self._bar_minutes(
                    self.config.futures_orb_entry_timeframe
                ),
            )
            plan = dict(raw_plan)
            plan.update(candidate.as_plan_dict())
            trade_id = candidate.trade_id
            processed_ids = set(state.setdefault("processed_trade_ids", []))
            if trade_id in set(state.get("submitted_trade_ids", [])) or trade_id in processed_ids:
                continue
            if symbol in state.get("blocked_symbols", []) or any(
                row.get("symbol") == symbol and row.get("entry_submitted") and (
                    row.get("_pending_exit_ref") or self._entry_order_unsettled(row)
                    or row.get("_position_snapshot_conflict")
                    or (row.get("carried_from_session") and (
                        safe_int(row.get("current_position_quantity"), 0) > 0
                        or row.get("protective_stop_status") in {
                            "STOP_CANCEL_PENDING", "STOP_CANCEL_FAILED",
                        }
                    ))
                    or row.get("protective_stop_status") == "STOP_CANCEL_FAILED"
                )
                for row in state["trades"].values()
            ):
                self._record_skip(state, plan, trade_id, "UNRECONCILED_EXISTING_POSITION", now)
                continue
            freshness = evaluate_orb_entry_freshness(
                signal_bar_start=(
                    plan.get("selected_signal_time_et") or plan.get("signal_time")
                ),
                evaluated_at=now,
                bar_minutes=self._bar_minutes(
                    self.config.futures_orb_entry_timeframe
                ),
                max_delay_seconds=self.config.futures_orb_max_entry_delay_seconds,
            )
            self._record_candidate_first_seen(
                state,
                plan,
                candidate,
                freshness,
                now,
            )
            if self.config.futures_orb_require_fresh_entry and not freshness.fresh:
                if freshness.rejection_reason == "SIGNAL_BAR_NOT_COMPLETE":
                    self._record_pending_candidate(
                        state,
                        plan,
                        candidate,
                        freshness,
                        now,
                        reason="SIGNAL_BAR_NOT_COMPLETE",
                    )
                else:
                    self._record_skip(
                        state,
                        plan,
                        trade_id,
                        freshness.rejection_reason,
                        now,
                        execution_status=(
                            "SKIPPED_STALE_ENTRY"
                            if freshness.rejection_reason == "STALE_ORB_ENTRY"
                            else "INVALID_CANDIDATE"
                        ),
                        freshness=freshness,
                        candidate=candidate,
                        terminal=True,
                    )
                continue
            if candidate.candidate_status == TRANSIENT_CANDIDATE_INCOMPLETE:
                self._record_pending_candidate(
                    state,
                    plan,
                    candidate,
                    freshness,
                    now,
                    reason=candidate.validation_reason,
                )
                continue
            if candidate.candidate_status == PERMANENT_INVALID_CANDIDATE:
                self._record_skip(
                    state,
                    plan,
                    trade_id,
                    "INVALID_ENTRY_OR_STOP",
                    now,
                    execution_status="INVALID_CANDIDATE",
                    freshness=freshness,
                    candidate=candidate,
                    terminal=True,
                )
                continue

            self._record_candidate_valid(
                state,
                plan,
                candidate,
                freshness,
                now,
            )
            qualified_value = qualified_contracts.get(symbol)
            contract = self._contract_object(qualified_value)
            if contract is None:
                self._record_skip(
                    state,
                    plan,
                    trade_id,
                    "QUALIFIED_CONTRACT_UNAVAILABLE",
                    now,
                    freshness=freshness,
                    candidate=candidate,
                )
                continue
            if not self._matches_contract(plan, contract):
                self._record_skip(
                    state, plan, trade_id, "SIGNAL_CONTRACT_MISMATCH", now,
                    freshness=freshness, candidate=candidate, terminal=True,
                )
                continue
            health = getattr(data_manager, "futures_contract_health", None)
            if health is not None and not health.permits_bars(contract):
                continue
            point_value = self._number(getattr(qualified_value, "multiplier", None))
            if point_value is None:
                point_value = candidate.point_value
            plan["point_value"] = point_value
            minimum_tick = self._minimum_tick(qualified_value, contract, symbol)
            if minimum_tick is None:
                self._record_skip(
                    state,
                    plan,
                    trade_id,
                    "MINIMUM_TICK_UNAVAILABLE",
                    now,
                    freshness=freshness,
                    candidate=candidate,
                )
                continue
            raw_strategy_stop = candidate.selected_stop_price
            try:
                broker_stop = normalize_protective_stop_price(
                    raw_strategy_stop,
                    minimum_tick,
                    candidate.direction,
                )
            except ValueError:
                self._record_skip(
                    state,
                    plan,
                    trade_id,
                    "INVALID_BROKER_STOP_PRICE",
                    now,
                    freshness=freshness,
                    candidate=candidate,
                )
                continue
            plan.update(
                {
                    "raw_strategy_stop_price": raw_strategy_stop,
                    "minimum_tick": minimum_tick,
                    "broker_stop_price": broker_stop,
                    "selected_stop_price": broker_stop,
                    "stop_price": broker_stop,
                }
            )
            state["trades"][trade_id].update(
                {
                    "raw_strategy_stop_price": raw_strategy_stop,
                    "minimum_tick": minimum_tick,
                    "initial_broker_stop_price": broker_stop,
                    "initial_stop_price": broker_stop,
                    "stop_normalized": broker_stop,
                    "risk_distance": abs(candidate.entry_price - broker_stop),
                    "risk_dollars_per_contract": (
                        abs(candidate.entry_price - broker_stop)
                        * candidate.point_value
                    ),
                }
            )
            self._candidate_event(
                state,
                now,
                candidate,
                freshness,
                "BROKER_STOP_NORMALIZED",
                "READY",
                "Strategy stop normalized outward to the executable contract tick.",
                event_metadata={
                    "raw_strategy_stop_price": raw_strategy_stop,
                    "minimum_tick": minimum_tick,
                    "normalized_broker_stop_price": broker_stop,
                },
            )
            if self._submitted_trade_count(state) >= int(
                self.config.futures_orb_max_trades_per_day
            ):
                self._record_skip(state, plan, trade_id, "MAX_DAILY_TRADES_REACHED", now)
                continue
            if any(
                trade.get("symbol") == symbol
                and trade.get("entry_submitted")
                for trade in state.get("trades", {}).values()
            ):
                self._record_skip(state, plan, trade_id, "ONE_TRADE_PER_SYMBOL_PER_DAY", now)
                continue

            snapshot = await data_manager.get_account_snapshot(
                self.config.expected_ibkr_paper_account
            )
            if snapshot is None:
                self._record_skip(
                    state,
                    plan,
                    trade_id,
                    "ACCOUNT_VALUE_UNAVAILABLE",
                    now,
                    freshness=freshness,
                    candidate=candidate,
                )
                continue
            self._candidate_event(
                state,
                now,
                candidate,
                freshness,
                "ACCOUNT_VALUE_REFRESHED",
                "READY",
                "Fresh IBKR NetLiquidation snapshot retrieved.",
            )
            allowed, reason = self.gate.validate(
                strategy=STRATEGY_NAME,
                symbol=symbol,
                connected_account=snapshot.account,
                trade_id=trade_id,
                submitted_trade_ids=set(state.get("submitted_trade_ids", [])),
                new_entry=True,
            )
            if not allowed:
                self._record_skip(
                    state,
                    plan,
                    trade_id,
                    reason,
                    now,
                    snapshot,
                    freshness=freshness,
                    candidate=candidate,
                )
                continue

            risk = calculate_official_futures_orb_size(
                net_liquidation=snapshot.net_liquidation,
                entry_price=candidate.entry_price,
                stop_price=broker_stop,
                point_value=point_value,
                risk_percent_per_trade=self.config.futures_orb_risk_percent_per_trade,
                max_open_risk_percent=self.config.futures_orb_max_open_risk_percent,
                active_open_risk=self._active_risk(state),
            )
            if not risk.allowed:
                self._record_skip(
                    state,
                    plan,
                    trade_id,
                    risk.rejection_reason,
                    now,
                    snapshot,
                    risk,
                    freshness=freshness,
                    candidate=candidate,
                )
                continue
            self._candidate_event(
                state,
                now,
                candidate,
                freshness,
                "RISK_SIZED",
                "READY",
                f"Official dynamic size calculated: {risk.contracts} contract(s).",
                quantity=risk.contracts,
                event_metadata={
                    "raw_strategy_stop_price": raw_strategy_stop,
                    "minimum_tick": minimum_tick,
                    "normalized_broker_stop_price": broker_stop,
                },
            )
            entry_order = self._build_futures_orb_entry_order(
                plan,
                snapshot,
                risk,
            )
            if self.config.futures_orb_require_margin_check:
                self._candidate_event(
                    state,
                    now,
                    candidate,
                    freshness,
                    "MARGIN_CHECK_STARTED",
                    "PENDING",
                    "IBKR What-If margin validation started.",
                    quantity=risk.contracts,
                )
                margin = await self._check_margin_feasibility(
                    data_manager,
                    contract,
                    plan,
                    snapshot,
                    risk,
                    now,
                    trade_id=trade_id,
                    order=entry_order,
                )
            else:
                margin = MarginCheckResult(
                    True,
                    "DISABLED",
                    "Margin check disabled by configuration.",
                    now,
                    now,
                    trade_id=trade_id,
                    checked_quantity=risk.contracts,
                    order_action=str(getattr(entry_order, "action", "") or ""),
                    order_type=str(getattr(entry_order, "orderType", "") or ""),
                    time_in_force=str(getattr(entry_order, "tif", "") or ""),
                    outside_rth=bool(getattr(entry_order, "outsideRth", False)),
                )
            self._record_margin_events(
                state,
                candidate,
                freshness,
                margin,
            )
            if self.config.futures_orb_require_margin_check and not margin.passed:
                reason = self._margin_skip_reason(margin.status)
                self._record_skip(
                    state,
                    plan,
                    trade_id,
                    reason,
                    now,
                    snapshot,
                    risk,
                    execution_status="SKIPPED_MARGIN_CHECK",
                    freshness=freshness,
                    margin=margin,
                    candidate=candidate,
                    terminal=True,
                )
                continue
            submission_now = self._as_et(self._clock())
            submission_freshness = evaluate_orb_entry_freshness(
                signal_bar_start=(
                    plan.get("selected_signal_time_et") or plan.get("signal_time")
                ),
                evaluated_at=submission_now,
                bar_minutes=self._bar_minutes(
                    self.config.futures_orb_entry_timeframe
                ),
                max_delay_seconds=self.config.futures_orb_max_entry_delay_seconds,
            )
            if (
                self.config.futures_orb_require_fresh_entry
                and not submission_freshness.fresh
            ):
                self._record_skip(
                    state,
                    plan,
                    trade_id,
                    submission_freshness.rejection_reason,
                    submission_now,
                    snapshot,
                    risk,
                    execution_status="SKIPPED_STALE_ENTRY",
                    freshness=submission_freshness,
                    margin=margin,
                    candidate=candidate,
                    terminal=True,
                )
                continue
            await self._submit_entry(
                data_manager,
                state,
                plan,
                trade_id,
                contract,
                snapshot,
                risk,
                submission_now,
                freshness=submission_freshness,
                margin=margin,
                entry_order=entry_order,
                candidate=candidate,
            )

    async def _check_margin_feasibility(
        self,
        data_manager: IBDataManager,
        contract: Any,
        plan: dict[str, Any],
        snapshot: IBKRAccountSnapshot,
        risk: DynamicRiskDecision,
        now: datetime,
        *,
        trade_id: str,
        order: Any,
    ) -> MarginCheckResult:
        """Run a bounded, non-transmitting What-If for the canonical entry."""
        started_at = self._as_et(self._clock())
        symbol = str(plan.get("symbol", "")).strip().upper()
        context = {
            "trade_id": trade_id,
            "symbol": symbol,
            "quantity": risk.contracts,
            "order_action": str(getattr(order, "action", "") or ""),
            "order_type": str(getattr(order, "orderType", "") or ""),
            "time_in_force": str(getattr(order, "tif", "") or ""),
            "error_codes": [],
            "error_messages": [],
        }
        self._active_margin_context = context
        try:
            order_state = await asyncio.wait_for(
                data_manager.ib.whatIfOrderAsync(contract, order),
                timeout=float(
                    self.config.futures_orb_margin_check_timeout_seconds
                ),
            )
        except asyncio.TimeoutError:
            completed_at = self._as_et(self._clock())
            return MarginCheckResult(
                False,
                "TIMEOUT",
                "IBKR What-If margin validation timed out.",
                started_at,
                completed_at,
                failure_reason="MARGIN_CHECK_TIMEOUT",
                trade_id=trade_id,
                checked_quantity=risk.contracts,
                order_action=context["order_action"],
                order_type=context["order_type"],
                time_in_force=context["time_in_force"],
                outside_rth=bool(getattr(order, "outsideRth", False)),
                available_funds_before=snapshot.available_funds,
                excess_liquidity_before=snapshot.excess_liquidity,
                ibkr_error_codes=tuple(context["error_codes"]),
                ibkr_error_messages=tuple(context["error_messages"]),
            )
        except Exception as exc:
            completed_at = self._as_et(self._clock())
            self.logger.warning("IBKR What-If margin check failed for %s: %s", symbol, exc)
            return MarginCheckResult(
                False,
                "ERROR",
                str(exc),
                started_at,
                completed_at,
                failure_reason="MARGIN_CHECK_ERROR",
                trade_id=trade_id,
                checked_quantity=risk.contracts,
                order_action=context["order_action"],
                order_type=context["order_type"],
                time_in_force=context["time_in_force"],
                outside_rth=bool(getattr(order, "outsideRth", False)),
                available_funds_before=snapshot.available_funds,
                excess_liquidity_before=snapshot.excess_liquidity,
                ibkr_error_codes=tuple(context["error_codes"]),
                ibkr_error_messages=tuple(context["error_messages"]),
            )
        finally:
            self._active_margin_context = None

        completed_at = self._as_et(self._clock())
        return self._evaluate_margin_order_state(
            order_state=order_state,
            snapshot=snapshot,
            trade_id=trade_id,
            order=order,
            started_at=started_at,
            completed_at=completed_at,
            ibkr_error_codes=tuple(context["error_codes"]),
            ibkr_error_messages=tuple(context["error_messages"]),
        )

    def _evaluate_margin_order_state(
        self,
        *,
        order_state: Any,
        snapshot: IBKRAccountSnapshot,
        trade_id: str,
        order: Any,
        started_at: datetime,
        completed_at: datetime,
        ibkr_error_codes: tuple[int, ...] = (),
        ibkr_error_messages: tuple[str, ...] = (),
    ) -> MarginCheckResult:
        """Convert one broker OrderState into an explicit feasibility result."""
        numeric_fields = {
            "init_margin_before": "initMarginBefore",
            "initial_margin_change": "initMarginChange",
            "init_margin_after": "initMarginAfter",
            "maint_margin_before": "maintMarginBefore",
            "maintenance_margin_change": "maintMarginChange",
            "maint_margin_after": "maintMarginAfter",
            "equity_with_loan_before": "equityWithLoanBefore",
            "equity_with_loan_change": "equityWithLoanChange",
            "equity_with_loan_after": "equityWithLoanAfter",
            "commission_estimate": "commission",
            "min_commission_estimate": "minCommission",
            "max_commission_estimate": "maxCommission",
        }
        parsed = {
            result_name: parse_ibkr_margin_value(
                getattr(order_state, source_name, None)
            )
            for result_name, source_name in numeric_fields.items()
        }
        warning = str(getattr(order_state, "warningText", "") or "").strip()
        broker_status = str(getattr(order_state, "status", "") or "").strip()
        completed_status = str(
            getattr(order_state, "completedStatus", "") or ""
        ).strip()
        completed_time = str(
            getattr(order_state, "completedTime", "") or ""
        ).strip()
        codes = tuple(dict.fromkeys(int(code) for code in ibkr_error_codes))
        messages = tuple(
            dict.fromkeys(str(message).strip() for message in ibkr_error_messages if str(message).strip())
        )
        nonfatal_codes = {10349}
        fatal_codes = tuple(code for code in codes if code not in nonfatal_codes)
        message = "; ".join(
            value
            for value in (broker_status, completed_status, warning, *messages)
            if value
        )
        text = message.lower()
        insufficient_words = (
            "insufficient",
            "not enough",
            "margin deficit",
            "exceeds available",
        )
        rejection_words = (
            "cannot be accepted",
            "rejected",
            "inactive",
            "cancelled",
            "invalid order",
        )

        available_after = None
        if (
            snapshot.available_funds is not None
            and parsed["initial_margin_change"] is not None
        ):
            available_after = snapshot.available_funds - max(
                parsed["initial_margin_change"], 0.0
            )
        excess_after = None
        if (
            snapshot.excess_liquidity is not None
            and parsed["maintenance_margin_change"] is not None
        ):
            excess_after = snapshot.excess_liquidity - max(
                parsed["maintenance_margin_change"], 0.0
            )

        checks: list[bool] = []
        if available_after is not None:
            checks.append(available_after >= -1e-6)
        if excess_after is not None:
            checks.append(excess_after >= -1e-6)
        if (
            parsed["equity_with_loan_after"] is not None
            and parsed["init_margin_after"] is not None
        ):
            checks.append(
                parsed["equity_with_loan_after"]
                >= parsed["init_margin_after"] - 1e-6
            )
        if (
            parsed["equity_with_loan_after"] is not None
            and parsed["maint_margin_after"] is not None
        ):
            checks.append(
                parsed["equity_with_loan_after"]
                >= parsed["maint_margin_after"] - 1e-6
            )

        status = "PASSED"
        failure_reason = ""
        passed = True
        if any(word in text for word in insufficient_words):
            status = "INSUFFICIENT_MARGIN"
            failure_reason = "INSUFFICIENT_BROKER_MARGIN"
            passed = False
        elif fatal_codes or any(word in text for word in rejection_words):
            status = "IBKR_REJECTED"
            failure_reason = "MARGIN_CHECK_ORDER_INVALID"
            passed = False
        elif not checks:
            status = "UNAVAILABLE"
            failure_reason = "MARGIN_CHECK_UNAVAILABLE"
            passed = False
        elif not all(checks):
            status = "INSUFFICIENT_MARGIN"
            failure_reason = "INSUFFICIENT_BROKER_MARGIN"
            passed = False

        if not message:
            message = (
                "IBKR What-If margin validation passed."
                if passed
                else "IBKR What-If returned no usable capacity comparison."
            )
        return MarginCheckResult(
            passed=passed,
            status=status,
            message=message,
            started_at=started_at,
            completed_at=completed_at,
            failure_reason=failure_reason,
            trade_id=trade_id,
            checked_quantity=safe_int(getattr(order, "totalQuantity", 0), 0),
            order_action=str(getattr(order, "action", "") or ""),
            order_type=str(getattr(order, "orderType", "") or ""),
            time_in_force=str(getattr(order, "tif", "") or ""),
            outside_rth=bool(getattr(order, "outsideRth", False)),
            available_funds_before=snapshot.available_funds,
            available_funds_after_estimate=available_after,
            excess_liquidity_before=snapshot.excess_liquidity,
            excess_liquidity_after_estimate=excess_after,
            commission_currency=str(
                getattr(order_state, "commissionCurrency", "") or ""
            ),
            warning_text=warning,
            completed_time=completed_time,
            completed_status=completed_status,
            ibkr_error_codes=codes,
            ibkr_error_messages=messages,
            raw_order_state_json=self._safe_order_state_json(order_state),
            **parsed,
        )

    @staticmethod
    def _safe_order_state_json(order_state: Any) -> str:
        """Serialize only documented non-sensitive OrderState fields."""
        field_names = (
            "status",
            "initMarginBefore", "maintMarginBefore", "equityWithLoanBefore",
            "initMarginChange", "maintMarginChange", "equityWithLoanChange",
            "initMarginAfter", "maintMarginAfter", "equityWithLoanAfter",
            "commission", "minCommission", "maxCommission",
            "commissionCurrency", "warningText", "completedTime",
            "completedStatus",
        )
        payload = {
            name: getattr(order_state, name, None)
            for name in field_names
            if hasattr(order_state, name)
        }
        return json.dumps(payload, default=str, sort_keys=True, separators=(",", ":"))

    @staticmethod
    def _margin_skip_reason(status: str) -> str:
        return {
            "INSUFFICIENT_MARGIN": "INSUFFICIENT_BROKER_MARGIN",
            "IBKR_REJECTED": "MARGIN_CHECK_ORDER_INVALID",
            "TIMEOUT": "MARGIN_CHECK_TIMEOUT",
        }.get(str(status).upper(), "MARGIN_CHECK_UNAVAILABLE")

    def _record_margin_events(
        self,
        state: dict[str, Any],
        candidate: OfficialORBExecutionCandidate,
        freshness: EntryFreshnessDecision,
        margin: MarginCheckResult,
    ) -> None:
        """Persist one structured result and one outcome-specific margin event."""
        metadata = self._margin_event_metadata(margin)
        if margin.warning_text or margin.ibkr_error_codes:
            nonfatal = bool(margin.ibkr_error_codes) and all(
                code == 10349 for code in margin.ibkr_error_codes
            )
            self._candidate_event(
                state,
                margin.completed_at,
                candidate,
                freshness,
                "MARGIN_CHECK_WARNING",
                "NONFATAL_ORDER_WARNING" if nonfatal else "BROKER_WARNING",
                margin.warning_text or "; ".join(margin.ibkr_error_messages),
                quantity=margin.checked_quantity,
                event_metadata=metadata,
            )
        self._candidate_event(
            state,
            margin.completed_at,
            candidate,
            freshness,
            "MARGIN_CHECK_RESULT",
            margin.status,
            margin.message,
            quantity=margin.checked_quantity,
            event_metadata=metadata,
        )
        specific_event = {
            "PASSED": "MARGIN_CHECK_PASSED",
            "INSUFFICIENT_MARGIN": "MARGIN_CHECK_INSUFFICIENT",
            "TIMEOUT": "MARGIN_CHECK_TIMEOUT",
            "IBKR_REJECTED": "MARGIN_CHECK_REJECTED",
            "UNAVAILABLE": "MARGIN_CHECK_UNAVAILABLE",
            "ERROR": "MARGIN_CHECK_UNAVAILABLE",
        }.get(margin.status)
        if specific_event:
            self._candidate_event(
                state,
                margin.completed_at,
                candidate,
                freshness,
                specific_event,
                margin.status,
                margin.message,
                quantity=margin.checked_quantity,
                event_metadata=metadata,
            )

    @staticmethod
    def _margin_event_metadata(margin: MarginCheckResult) -> dict[str, Any]:
        return {
            "order_action": margin.order_action,
            "order_type": margin.order_type,
            "time_in_force": margin.time_in_force,
            "outside_rth": margin.outside_rth,
            "margin_check_start_time": margin.started_at.isoformat(),
            "margin_check_end_time": margin.completed_at.isoformat(),
            "margin_check_latency_seconds": margin.latency_seconds,
            "margin_checked_quantity": margin.checked_quantity,
            "margin_result": margin.status,
            "margin_failure_reason": margin.failure_reason,
            "init_margin_before": margin.init_margin_before,
            "initial_margin_change": margin.initial_margin_change,
            "init_margin_after": margin.init_margin_after,
            "maint_margin_before": margin.maint_margin_before,
            "maintenance_margin_change": margin.maintenance_margin_change,
            "maint_margin_after": margin.maint_margin_after,
            "equity_with_loan_before": margin.equity_with_loan_before,
            "equity_with_loan_change": margin.equity_with_loan_change,
            "equity_with_loan_after": margin.equity_with_loan_after,
            "available_funds_before": margin.available_funds_before,
            "available_funds_after_estimate": (
                margin.available_funds_after_estimate
            ),
            "excess_liquidity_before": margin.excess_liquidity_before,
            "excess_liquidity_after_estimate": (
                margin.excess_liquidity_after_estimate
            ),
            "commission_estimate": margin.commission_estimate,
            "min_commission_estimate": margin.min_commission_estimate,
            "max_commission_estimate": margin.max_commission_estimate,
            "commission_currency": margin.commission_currency,
            "margin_warning_text": margin.warning_text,
            "margin_ibkr_error_codes": json.dumps(margin.ibkr_error_codes),
            "margin_ibkr_error_messages": json.dumps(
                margin.ibkr_error_messages
            ),
            "margin_raw_order_state_json": margin.raw_order_state_json,
        }

    @staticmethod
    def _margin_row_values(margin: MarginCheckResult | None) -> dict[str, Any]:
        """Project the complete broker preflight result into trade-ledger fields."""
        if margin is None:
            return {}
        return {
            "margin_check_start_time": margin.started_at.isoformat(),
            "margin_check_end_time": margin.completed_at.isoformat(),
            "margin_check_status": margin.status,
            "margin_check_message": margin.message,
            "margin_failure_reason": margin.failure_reason,
            "margin_checked_trade_id": margin.trade_id,
            "margin_checked_quantity": margin.checked_quantity,
            "margin_order_action": margin.order_action,
            "margin_order_type": margin.order_type,
            "margin_order_tif": margin.time_in_force,
            "margin_order_outside_rth": margin.outside_rth,
            "margin_check_latency_seconds": margin.latency_seconds,
            "init_margin_before": margin.init_margin_before,
            "initial_margin_change": margin.initial_margin_change,
            "init_margin_after": margin.init_margin_after,
            "maint_margin_before": margin.maint_margin_before,
            "maintenance_margin_change": margin.maintenance_margin_change,
            "maint_margin_after": margin.maint_margin_after,
            "equity_with_loan_before": margin.equity_with_loan_before,
            "equity_with_loan_change": margin.equity_with_loan_change,
            "equity_with_loan_after": margin.equity_with_loan_after,
            "available_funds_before": margin.available_funds_before,
            "available_funds_after_estimate": (
                margin.available_funds_after_estimate
            ),
            "excess_liquidity_before": margin.excess_liquidity_before,
            "excess_liquidity_after_estimate": (
                margin.excess_liquidity_after_estimate
            ),
            "commission_estimate": margin.commission_estimate,
            "min_commission_estimate": margin.min_commission_estimate,
            "max_commission_estimate": margin.max_commission_estimate,
            "commission_currency": margin.commission_currency,
            "margin_warning_text": margin.warning_text,
            "margin_ibkr_error_codes": json.dumps(margin.ibkr_error_codes),
            "margin_ibkr_error_messages": json.dumps(
                margin.ibkr_error_messages
            ),
            "margin_raw_order_state_json": margin.raw_order_state_json,
        }

    async def _submit_entry(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        plan: dict[str, Any],
        trade_id: str,
        contract: Any,
        snapshot: IBKRAccountSnapshot,
        risk: DynamicRiskDecision,
        now: datetime,
        *,
        freshness: EntryFreshnessDecision | None = None,
        margin: MarginCheckResult | None = None,
        entry_order: Any | None = None,
        candidate: OfficialORBExecutionCandidate | None = None,
    ) -> None:
        symbol = str(plan["symbol"]).upper()
        direction = str(plan["direction"]).upper()
        action = "BUY" if direction == "LONG" else "SELL"
        broker_ref = self._broker_ref(plan, "ENTRY")
        order = entry_order or self._build_futures_orb_entry_order(
            plan,
            snapshot,
            risk,
        )
        final_now = self._as_et(self._clock())
        final_freshness = evaluate_orb_entry_freshness(
            signal_bar_start=(
                plan.get("selected_signal_time_et") or plan.get("signal_time")
            ),
            evaluated_at=final_now,
            bar_minutes=self._bar_minutes(self.config.futures_orb_entry_timeframe),
            max_delay_seconds=self.config.futures_orb_max_entry_delay_seconds,
        )
        allowed, reason = self.gate.validate(
            strategy=STRATEGY_NAME,
            symbol=symbol,
            connected_account=snapshot.account,
            trade_id=trade_id,
            submitted_trade_ids=set(state.get("submitted_trade_ids", [])),
            new_entry=True,
        )
        if allowed and self.config.futures_orb_require_fresh_entry:
            allowed = final_freshness.fresh
            reason = final_freshness.rejection_reason if not allowed else ""
        if allowed and self._submitted_trade_count(state) >= int(
            self.config.futures_orb_max_trades_per_day
        ):
            allowed, reason = False, "MAX_DAILY_TRADES_REACHED"
        if allowed and any(
            row.get("symbol") == symbol and row.get("entry_submitted")
            for existing_id, row in state.get("trades", {}).items()
            if existing_id != trade_id
        ):
            allowed, reason = False, "ONE_TRADE_PER_SYMBOL_PER_DAY"
        if allowed and risk.contracts < 1:
            allowed, reason = False, "INVALID_ORDER_QUANTITY"
        if allowed and (
            self._active_risk(state) + risk.actual_initial_risk
            > risk.max_open_risk_budget + 1e-6
        ):
            allowed, reason = False, "MAX_DYNAMIC_OPEN_RISK_EXCEEDED"
        if allowed and self.config.futures_orb_require_margin_check:
            margin_matches = (
                margin is not None
                and margin.passed
                and margin.trade_id == trade_id
                and margin.checked_quantity == risk.contracts
                and margin.order_action == action
                and margin.order_type == str(getattr(order, "orderType", "") or "")
                and margin.time_in_force == str(getattr(order, "tif", "") or "")
            )
            if not margin_matches:
                allowed, reason = False, "MARGIN_RESULT_MISMATCH_OR_EXPIRED"
        if not allowed:
            self._record_skip(
                state,
                plan,
                trade_id,
                reason,
                final_now,
                snapshot,
                risk,
                execution_status=(
                    "SKIPPED_STALE_ENTRY"
                    if reason == "STALE_ORB_ENTRY"
                    else "SKIPPED_FINAL_BROKER_GATE"
                ),
                freshness=final_freshness,
                margin=margin,
                candidate=candidate,
                terminal=True,
            )
            return
        if candidate is not None:
            self._candidate_event(
                state,
                final_now,
                candidate,
                final_freshness,
                "ENTRY_SUBMISSION_READY",
                "READY",
                "All final PAPER broker gates passed.",
                quantity=risk.contracts,
                event_metadata={
                    "order_action": action,
                    "order_type": str(getattr(order, "orderType", "") or ""),
                    "time_in_force": str(getattr(order, "tif", "") or ""),
                    "outside_rth": bool(getattr(order, "outsideRth", False)),
                },
            )
        now = final_now
        health = getattr(data_manager, "futures_contract_health", None)
        if health is not None and not health.permits_bars(contract):
            return
        row = self._execution_row(
            plan,
            trade_id,
            snapshot,
            risk,
            now,
            freshness=freshness,
            margin=margin,
        )
        row["contract_con_id"] = safe_int(getattr(contract, "conId", None), 0) or None
        row["orb_quality_score"] = self._number(plan.get("orb_quality_score", plan.get("quality_score")))
        quality_bucket = plan.get("orb_quality_bucket")
        row["orb_quality_bucket"] = str(quality_bucket) if pd.notna(quality_bucket) else None
        row["contract_exchange"] = getattr(contract, "exchange", None)
        prior = state.setdefault("trades", {}).get(trade_id, {})
        for key in (
            "candidate_first_seen_time",
            "candidate_first_valid_time",
            "candidate_previously_incomplete",
            "retry_count",
            "candidate_source",
            "signal_row_identifier",
            "selected_stop_model",
            "entry_raw",
            "entry_normalized",
            "stop_raw",
            "stop_normalized",
            "risk_distance",
            "validation_result",
            "validation_reason",
            "retryable",
        ):
            if key in prior:
                row[key] = prior[key]
        row.update(
            {
                "entry_submitted": True,
                "broker_entry_ref": broker_ref,
                "entry_order_type": "MKT",
                "entry_submit_time": now.isoformat(),
                "entry_submission_time": now.isoformat(),
                "order_submit_time": now.isoformat(),
                "entry_status": "SUBMITTING",
                "status": "ENTRY_SUBMITTING",
                "execution_status": "ENTRY_SUBMITTING",
                "active_risk_dollars": risk.actual_initial_risk,
            }
        )
        self._update_latency_fields(row)
        state.setdefault("trades", {})[trade_id] = row
        state.setdefault("submitted_trade_ids", []).append(trade_id)
        state["submitted_trade_ids"] = sorted(set(state["submitted_trade_ids"]))
        # Persist the ID before crossing the broker boundary. If the API call
        # succeeds at TWS but the response is lost, restart reconciliation can
        # recover by orderRef without submitting the entry again.
        self._save_state_for_cycle(state, now)
        self._event(
            state,
            now,
            trade_id,
            symbol,
            "CREATED",
            None,
            risk.contracts,
            None,
            "CREATED",
            "Official IBKR PAPER entry order created locally.",
            order_role="ENTRY",
        )
        self._event(
            state,
            now,
            trade_id,
            symbol,
            "SUBMITTING",
            None,
            risk.contracts,
            None,
            "SUBMITTING",
            "Submitting official IBKR PAPER entry order.",
            order_role="ENTRY",
        )
        try:
            cache = getattr(data_manager, "research_quotes", {}).get(row["contract_con_id"])
            row.update(cache.snapshot(direction) if cache is not None else {"quote_status": "NOT_OBSERVED"})
        except Exception:
            row["quote_status"] = "TELEMETRY_UNAVAILABLE"
        row["quote_order_boundary_at"] = datetime.now(EASTERN).isoformat()
        try:
            trade = data_manager.ib.placeOrder(contract, order)
        except Exception as exc:
            row["entry_status"] = "SUBMISSION_UNCERTAIN"
            row["status"] = "ENTRY_SUBMISSION_UNCERTAIN"
            row["execution_status"] = "ENTRY_SUBMISSION_UNCERTAIN"
            self._event(
                state, now, trade_id, symbol, "ENTRY_SUBMISSION_UNCERTAIN",
                None, risk.contracts, None, "BLOCKED", str(exc),
                order_role="ENTRY",
                error_message=str(exc),
            )
            self._save_state_for_cycle(state, now)
            return
        row.update(
            {
                "entry_order_id": self._order_id(trade),
                "entry_perm_id": self._perm_id(trade),
                "entry_status": self._trade_status(trade),
                "status": "ENTRY_SUBMITTED",
                "execution_status": "ENTRY_SUBMITTED",
            }
        )
        self._remember_broker_trade(trade)
        self._attach_trade_events(trade, row, state, "ENTRY")
        self._event_from_trade(
            state,
            now,
            row,
            trade,
            event_type=self._order_transition_event_type(trade),
            order_role="ENTRY",
            message="IBKR PAPER market entry submitted.",
        )
        self._event(
            state,
            now,
            trade_id,
            symbol,
            "ENTRY_SUBMITTED",
            self._order_id(trade),
            risk.contracts,
            None,
            self._trade_status(trade),
            "Official IBKR PAPER entry submitted once after final gates.",
            order_role="ENTRY",
            candidate_metadata={
                "order_action": action,
                "order_type": str(getattr(order, "orderType", "") or ""),
                "time_in_force": str(getattr(order, "tif", "") or ""),
                "outside_rth": bool(getattr(order, "outsideRth", False)),
            },
        )
        self._save_state_for_cycle(state, now)

        await self._wait_for_entry_fills(
            data_manager,
            state,
            row,
            trade,
            contract,
            snapshot.account,
            now,
        )

    async def _wait_for_entry_fills(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        row: dict[str, Any],
        entry_trade: Any,
        contract: Any,
        account: str,
        now: datetime,
    ) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + float(
            self.config.futures_orb_execution_fill_timeout_seconds
        )
        protected_quantity = 0
        while True:
            observed_at = datetime.now(EASTERN)
            filled = self._filled_quantity(entry_trade)
            average_fill = self._average_fill_price(entry_trade)
            row["entry_status"] = self._trade_status(entry_trade)
            if filled > protected_quantity and average_fill is not None:
                self._update_entry_exposure(row, entry_trade)
                average_fill = (
                    self._number(row.get("entry_average_fill_price"))
                    or average_fill
                )
                fill_time = self._latest_fill_time(entry_trade, observed_at)
                row["entry_filled_quantity"] = filled
                row["entry_average_fill_price"] = average_fill
                row["entry_last_fill_time"] = fill_time
                row["first_fill_time"] = row.get("first_fill_time") or fill_time
                row["final_fill_time"] = fill_time
                self._initialize_actual_management(row)
                if safe_int(row.get("current_position_quantity"), 0) <= 0:
                    break
                row["status"] = "ACTIVE"
                row["execution_status"] = "ACTIVE"
                protected = await self._ensure_protective_stop(
                    data_manager,
                    state,
                    row,
                    contract,
                    account,
                    row["current_position_quantity"],
                    float(row["initial_stop_price"]),
                    now,
                )
                if not protected:
                    if not self._trade_done(entry_trade):
                        self._cancel_broker_order(
                            data_manager.ib, state, row, entry_trade, order_role="ENTRY",
                            reason="UNPROTECTED_ENTRY_REMAINDER_TIMEOUT", now=observed_at,
                        )
                    self._flag_execution_anomaly(
                        state, row, observed_at, "PARTIAL_ENTRY_PROTECTION_SYNC_FAILURE",
                        "Entry protection could not be confirmed within the acknowledgement window.",
                    )
                    await self._submit_exit(
                        data_manager,
                        state,
                        row,
                        contract,
                        safe_int(row.get("current_position_quantity"), 0),
                        "UNPROTECTED_ENTRY_EXIT",
                        now,
                    )
                    break
                protected_quantity = filled
            if (
                self._protective_stop_terminal(row)
                and not self._trade_done(entry_trade)
            ):
                break
            if self._filled_quantity(entry_trade) > protected_quantity:
                # Acknowledgement covered the submitted revision, not the
                # extra fills that arrived while we were awaiting it.
                continue
            if self._trade_done(entry_trade) or loop.time() >= deadline:
                break
            await asyncio.sleep(
                float(self.config.futures_orb_execution_poll_interval_seconds)
            )

        requested = safe_int(row.get("contracts_requested"), 0)
        if (
            self._filled_quantity(entry_trade) < requested
            and not self._trade_done(entry_trade)
            and not row.get("_pending_bot_cancel_reason")
        ):
            self._cancel_broker_order(
                data_manager.ib,
                state,
                row,
                entry_trade,
                order_role="ENTRY",
                reason="UNFILLED_ENTRY_REMAINDER_TIMEOUT",
                now=datetime.now(EASTERN),
            )
        row["entry_status"] = self._trade_status(entry_trade)
        filled = self._filled_quantity(entry_trade)
        if filled <= 0:
            if self._normalized_status(row.get("entry_status")) in TERMINAL_ORDER_STATUSES:
                self._mark_terminal_unfilled(
                    state,
                    row,
                    datetime.now(EASTERN),
                    status=self._normalized_status(row.get("entry_status")),
                    message="Entry reached a terminal broker state with zero fills.",
                )
            else:
                row["status"] = "ENTRY_NOT_FILLED"
                row["execution_status"] = "ENTRY_NOT_FILLED"
                row["entry_filled_quantity"] = 0
                row["current_position_quantity"] = 0
                row["active_risk_dollars"] = 0.0
                row["execution_pnl"] = 0.0
                row["gross_realized_pnl"] = 0.0
                row["net_realized_pnl"] = 0.0
                row["risk_released"] = True
        else:
            self._update_entry_exposure(row, entry_trade)
            row["entry_filled_quantity"] = max(
                safe_int(row.get("entry_filled_quantity"), 0),
                filled,
            )
            ledger_quantity = self._remaining_position_from_execution_ledger(row)
            if ledger_quantity is not None and row.get("execution_fills_by_exec_id"):
                row["current_position_quantity"] = min(
                    ledger_quantity, safe_int(row.get("current_position_quantity"), ledger_quantity)
                )
            row["entry_average_fill_price"] = (
                self._number(row.get("entry_average_fill_price"))
                or self._average_fill_price(entry_trade)
            )
            row["final_fill_time"] = row.get("entry_last_fill_time")
            self._initialize_actual_management(row)
            if (
                safe_int(row.get("current_position_quantity"), 0) > 0
            ):
                current = safe_int(row.get("current_position_quantity"), 0)
                if not row.get("broker_protection_active") or (
                    safe_int(row.get("protective_stop_quantity"), 0) != current
                ):
                    await self._synchronize_protective_stop(
                        data_manager, state, row, contract, now,
                        reason="ENTRY_SETTLEMENT",
                    )
                if self._trade_done(entry_trade) and row.get("broker_protection_active"):
                    await self._enforce_post_fill_risk_compliance(
                        data_manager, state, row, contract, account, now,
                    )
        self._update_latency_fields(row)
        row["last_updated"] = now.isoformat()

    async def _enforce_post_fill_risk_compliance(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        row: dict[str, Any],
        contract: Any,
        account: str,
        now: datetime,
    ) -> None:
        """Resize an actually filled position to its original trade-risk budget."""
        if row.get("post_fill_risk_check_completed"):
            return
        current_quantity = safe_int(row.get("current_position_quantity"), 0)
        if (
            current_quantity <= 0
            or self._entry_order_unsettled(row)
            or self._pending_broker_exit_quantity(row)
            or row.get("_pending_exit_ref")
        ):
            return
        filled_quantity = max(
            safe_int(row.get("original_entry_filled_quantity"), 0),
            safe_int(row.get("entry_filled_quantity"), 0),
        )
        entry_price = self._number(row.get("entry_average_fill_price"))
        stop_price = self._number(
            row.get("initial_broker_stop_price") or row.get("initial_stop_price")
        )
        point_value = self._number(row.get("point_value"))
        risk_budget = self._number(row.get("calculated_trade_risk_budget"))
        if (
            filled_quantity <= 0
            or entry_price is None
            or stop_price is None
            or point_value is None
            or risk_budget is None
        ):
            self._mark_execution_invalid(row, "POST_FILL_RISK_DATA_UNAVAILABLE")
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "POST_FILL_RISK_CHECK_FAILED",
                row.get("entry_order_id"),
                filled_quantity,
                entry_price,
                "CRITICAL",
                "Actual fill, executable stop, multiplier, or risk budget is unavailable.",
                order_role="ENTRY",
            )
            return

        decision = calculate_post_fill_risk_compliance(
            actual_entry_fill=entry_price,
            broker_stop_price=stop_price,
            point_value=point_value,
            filled_quantity=current_quantity,
            risk_budget=risk_budget,
        )
        filled_risk = filled_quantity * decision.risk_per_contract
        risk_check_time = self._next_event_timestamp()
        planned_risk = self._number(row.get("planned_initial_risk"))
        if planned_risk is None:
            planned_risk_per_contract = self._number(
                row.get("risk_dollars_per_contract")
            )
            planned_risk = (
                planned_risk_per_contract
                * safe_int(row.get("contracts_requested"), 0)
                if planned_risk_per_contract is not None
                else None
            )
        row.update(
            {
                "planned_initial_risk": planned_risk,
                "actual_risk_per_contract": decision.risk_per_contract,
                "actual_filled_risk_before_resize": filled_risk,
                "execution_filled_risk_before_resize": filled_risk,
                "execution_actual_filled_quantity": filled_quantity,
                "execution_actual_weighted_entry": entry_price,
                "actual_initial_risk": filled_risk,
                "initial_actual_risk": filled_risk,
                "post_fill_risk_action": decision.action,
                "post_fill_risk_check_time": risk_check_time.isoformat(),
            }
        )
        message = (
            f"symbol={row.get('symbol')}; side={row.get('direction')}; "
            f"requested_quantity={row.get('contracts_requested')}; "
            f"filled_quantity={filled_quantity}; current_position={current_quantity}; actual_entry_fill={entry_price}; "
            f"broker_stop={stop_price}; risk_per_contract={decision.risk_per_contract}; "
            f"actual_filled_risk={filled_risk}; "
            f"risk_budget={decision.risk_budget}; "
            f"max_compliant_quantity={decision.max_compliant_quantity}; "
            f"action={decision.action}"
        )
        self.logger.info("POST-FILL RISK CHECK: %s", message)
        self._event(
            state,
            now,
            row["trade_id"],
            row["symbol"],
            "POST_FILL_RISK_CHECK",
            row.get("entry_order_id"),
            filled_quantity,
            entry_price,
            decision.action,
            message,
            order_role="ENTRY",
        )

        target_quantity = decision.retained_quantity
        starting_quantity = current_quantity
        attempts = 0
        while current_quantity > target_quantity and attempts < 3:
            attempts += 1
            excess = current_quantity - target_quantity
            base_role = (
                "POST_FILL_RISK_FLATTEN"
                if target_quantity <= 0
                else "POST_FILL_RISK_REDUCTION"
            )
            role = base_role if attempts == 1 else f"{base_role}_RETRY_{attempts}"
            await self._submit_exit(
                data_manager,
                state,
                row,
                contract,
                excess,
                role,
                now,
            )
            current_quantity = safe_int(row.get("current_position_quantity"), 0)
            if row.get("_pending_exit_ref") or self._pending_broker_exit_quantity(row):
                return

        if current_quantity > target_quantity:
            await self._submit_exit(
                data_manager,
                state,
                row,
                contract,
                current_quantity,
                "POST_FILL_RISK_COMPLIANCE_FLATTEN",
                now,
            )
            current_quantity = safe_int(row.get("current_position_quantity"), 0)
            if row.get("_pending_exit_ref") or self._pending_broker_exit_quantity(row):
                return

        retained_quantity = min(current_quantity, target_quantity)
        ledger_reduction = sum(
            safe_int(fill.get("quantity"), 0)
            for fill in (row.get("execution_fills_by_exec_id") or {}).values()
            if str(fill.get("order_role", "")).startswith("POST_FILL_RISK")
        )
        actual_reduction = max(
            ledger_reduction, max(0, starting_quantity - current_quantity)
        )
        row.update(
            {
                "risk_compliant_retained_quantity": retained_quantity,
                "risk_reduction_quantity": actual_reduction,
                "risk_reduction_reason": (
                    "POST_FILL_RISK_REDUCTION" if actual_reduction else ""
                ),
                "actual_retained_initial_risk": (
                    decision.risk_per_contract * retained_quantity
                ),
                "execution_retained_quantity": retained_quantity,
                "execution_actual_retained_initial_risk": (
                    decision.risk_per_contract * retained_quantity
                ),
                "active_risk_dollars": (
                    decision.risk_per_contract * retained_quantity
                ),
            }
        )
        protection_active = False
        if retained_quantity > 0:
            stop_already_covers = bool(
                row.get("broker_protection_active")
                and safe_int(row.get("protective_stop_quantity"), 0)
                == retained_quantity
            )
            if stop_already_covers:
                protection_active = True
            else:
                row["protective_stop_status"] = "STOP_COVERAGE_MISMATCH"
                row["broker_protection_active"] = False
                protection_active = await self._ensure_protective_stop(
                    data_manager,
                    state,
                    row,
                    contract,
                    account,
                    retained_quantity,
                    stop_price,
                    now,
                    request_reason="POST_FILL_RISK_RESIZE",
                )
        else:
            row["active_risk_dollars"] = 0.0
            row["risk_released"] = True
            if decision.max_compliant_quantity == 0 and current_quantity == 0:
                row["status"] = "CLOSED_POST_FILL_RISK_COMPLIANCE"
                row["execution_status"] = row["status"]
                self._mark_execution_invalid(row, "POST_FILL_NO_COMPLIANT_QUANTITY")

        if current_quantity > target_quantity:
            self._mark_execution_invalid(
                row,
                "POST_FILL_RISK_REDUCTION_FAILED",
            )
            self.logger.critical(
                "POST-FILL RISK REDUCTION FAILED: symbol=%s current=%s compliant=%s",
                row.get("symbol"),
                current_quantity,
                target_quantity,
            )
        elif decision.action == "REDUCE_TO_COMPLIANT_QUANTITY" and row.get("management_valid", True):
            row["execution_quality_status"] = (
                "EXECUTION_VALID_WITH_POST_FILL_RISK_REDUCTION"
            )

        # Broker callbacks persist and normalize state while stop replacement is
        # being acknowledged. Reassert the retained allocation after that async
        # boundary so the audit message cannot inherit the original allocation.
        current_quantity = safe_int(row.get("current_position_quantity"), 0)
        retained_quantity = min(current_quantity, target_quantity)
        row["risk_compliant_retained_quantity"] = retained_quantity
        row["execution_retained_quantity"] = retained_quantity
        row["actual_retained_initial_risk"] = decision.risk_per_contract * retained_quantity
        row["execution_actual_retained_initial_risk"] = row["actual_retained_initial_risk"]
        protection_active = bool(
            protection_active and row.get("broker_protection_active")
            and safe_int(row.get("protective_stop_quantity"), 0) == current_quantity
        )
        self._set_current_management_allocation(
            row,
            retained_quantity,
            reset_remaining=True,
        )
        row["post_fill_risk_check_completed"] = (
            current_quantity <= target_quantity
            and (current_quantity == 0 or protection_active)
        )
        self._recompute_execution_accounting(row)
        allocation = (
            safe_int(row.get("target_1_5R_quantity"), 0),
            safe_int(row.get("target_2R_quantity"), 0),
            safe_int(row.get("runner_quantity"), 0),
        )
        if sum(allocation) != retained_quantity:
            integrity_message = (
                f"symbol={row.get('symbol')}; managed_position_quantity="
                f"{retained_quantity}; target_1_5R_quantity={allocation[0]}; "
                f"target_2R_quantity={allocation[1]}; runner_quantity="
                f"{allocation[2]}; action=RECALCULATE_ALLOCATION"
            )
            self.logger.error("MANAGEMENT ALLOCATION INTEGRITY: %s", integrity_message)
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "MANAGEMENT_ALLOCATION_MISMATCH",
                None,
                retained_quantity,
                None,
                "CORRECTED",
                integrity_message,
            )
            self._set_current_management_allocation(
                row,
                retained_quantity,
                reset_remaining=True,
            )
            allocation = (
                safe_int(row.get("target_1_5R_quantity"), 0),
                safe_int(row.get("target_2R_quantity"), 0),
                safe_int(row.get("runner_quantity"), 0),
            )
        reduction_message = (
            f"original_filled_quantity={filled_quantity}; "
            f"reduction_quantity={actual_reduction}; "
            f"retained_quantity={retained_quantity}; "
            f"reduction_order_id={row.get('risk_reduction_order_id')}; "
            f"reduction_fill_price={row.get('risk_reduction_exit_price')}; "
            f"new_target_allocations={allocation}; "
            f"new_protective_stop_quantity={row.get('protective_stop_quantity')}; "
            f"broker_protection_active={protection_active}"
        )
        self.logger.info("POST-FILL RISK REDUCTION: %s", reduction_message)
        if actual_reduction > 0:
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "POST_FILL_RISK_REDUCTION",
                row.get("risk_reduction_order_id"),
                actual_reduction,
                row.get("risk_reduction_exit_price"),
                "COMPLETED" if current_quantity <= target_quantity else "CRITICAL",
                reduction_message,
                order_role="POST_FILL_RISK_REDUCTION",
            )

    async def _ensure_protective_stop(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        row: dict[str, Any],
        contract: Any,
        account: str,
        quantity: int,
        stop_price: float,
        now: datetime,
        *,
        request_reason: str = "POSITION_PROTECTION",
        allow_temporary_undercoverage: bool = False,
    ) -> bool:
        """Create or modify a stop and return true only after broker acceptance."""
        actual_position_quantity = safe_int(
            row.get("current_position_quantity"), 0
        )
        requested_quantity = max(0, int(quantity))
        if actual_position_quantity <= 0:
            return False
        current_stop = self._find_current_protective_trade(row)
        if current_stop is not None and self._normalized_status(
            self._trade_status(current_stop)
        ) in PROTECTIVE_STOP_CANCEL_PENDING_BROKER_STATUSES:
            # A late entry fill can reopen exposure during retirement.
            # Do not create a second stop while the first can still execute.
            return False
        if requested_quantity > actual_position_quantity:
            message = (
                f"symbol={row.get('symbol')}; actual_position_quantity="
                f"{actual_position_quantity}; requested_stop_quantity="
                f"{requested_quantity}; reason={request_reason}; "
                "action=CRITICAL_OVERCOVERAGE_CORRECTION"
            )
            self.logger.critical("POSITION/STOP RECONCILIATION: %s", message)
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "CRITICAL_POSITION_STOP_MISMATCH",
                row.get("protective_stop_order_id"),
                requested_quantity,
                stop_price,
                "CORRECTING",
                message,
                order_role="PROTECTIVE_STOP",
            )
            requested_quantity = actual_position_quantity
        if requested_quantity < actual_position_quantity and not allow_temporary_undercoverage:
            requested_quantity = actual_position_quantity
        quantity = requested_quantity
        allowed, reason = self.gate.validate(
            strategy=STRATEGY_NAME,
            symbol=row["symbol"],
            connected_account=account,
            trade_id=row["trade_id"],
            submitted_trade_ids=set(),
            new_entry=False,
        )
        if not allowed:
            self._event(
                state, now, row["trade_id"], row["symbol"],
                "PROTECTIVE_STOP_BLOCKED", None, quantity, stop_price,
                "BLOCKED", reason,
            )
            return False
        action = "SELL" if row["direction"] == "LONG" else "BUY"
        minimum_tick = self._number(row.get("minimum_tick")) or self._minimum_tick(
            None,
            contract,
            row["symbol"],
        )
        if minimum_tick is None:
            self._record_protective_stop_failure(
                state,
                row,
                now,
                error_code=None,
                error_message="Contract minimum tick is unavailable.",
                normalized_stop=None,
                quantity=quantity,
                signature="MINIMUM_TICK_UNAVAILABLE",
                status="STOP_REJECTED",
            )
            return False
        normalized_stop = normalize_protective_stop_price(
            stop_price,
            minimum_tick,
            row["direction"],
        )
        normalization_mode = futures_tick_normalization_mode(
            stop_price,
            minimum_tick,
        )
        signature = self._protective_stop_signature(
            action,
            quantity,
            normalized_stop,
        )
        if safe_int(row.get("_protective_stop_pending_generation"), 0) > 0:
            return False
        failed_signatures = set(row.get("protective_stop_failed_signatures", []))
        retry_count = safe_int(row.get("protective_stop_retry_count"), 0)
        max_retries = int(self.config.futures_orb_protective_stop_max_retries)
        if signature in failed_signatures or retry_count >= max_retries:
            self._emit_critical_protection_failure(
                state,
                row,
                now,
                quantity=quantity,
                intended_stop=stop_price,
                normalized_stop=normalized_stop,
                error_code=row.get("protective_stop_last_error_code"),
                error_message=(
                    row.get("protective_stop_last_error_message")
                    or "Protective-stop retry guard is open."
                ),
                signature=signature,
            )
            return False
        unconfirmed = row.get("_unconfirmed_stop_attempts") or {}
        if safe_int(unconfirmed.get(signature), 0) >= max(1, max_retries):
            return False

        entry_price = self._number(row.get("entry_average_fill_price"))
        point_value = self._number(row.get("point_value"))
        stop_distance = (
            abs(entry_price - normalized_stop)
            if entry_price is not None
            else None
        )
        risk_per_contract = (
            stop_distance * point_value
            if stop_distance is not None and point_value is not None
            else None
        )
        self._event(
            state,
            now,
            row["trade_id"],
            row["symbol"],
            "PROTECTIVE_STOP_CALCULATION",
            row.get("protective_stop_order_id"),
            quantity,
            normalized_stop,
            "CALCULATED",
            (
                f"raw_strategy_stop={stop_price}; minimum_tick={minimum_tick}; "
                f"normalized_broker_stop={normalized_stop}; "
                f"normalization_mode={normalization_mode}; entry={entry_price}; "
                f"stop_distance={stop_distance}; risk_per_contract={risk_per_contract}; "
                f"total_risk={risk_per_contract * quantity if risk_per_contract is not None else None}"
            ),
            order_role="PROTECTIVE_STOP",
            candidate_metadata={
                "raw_strategy_stop_price": stop_price,
                "minimum_tick": minimum_tick,
                "normalized_broker_stop_price": normalized_stop,
                "normalization_mode": normalization_mode,
                "broker_protection_active": bool(
                    row.get("broker_protection_active")
                ),
                "protective_stop_retry_count": retry_count,
            },
        )

        existing = self._find_active_protective_trade(row)
        protection_was_active = bool(
            existing is not None and row.get("broker_protection_active")
        )
        broker_ref = row.get("broker_stop_ref") or self._broker_ref(row, "STOP")
        request_action = "MODIFY_EXISTING" if existing is not None else "CREATE_NEW"
        if request_reason == "BREAKEVEN_AFTER_1_5R":
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "BREAKEVEN_STOP_REQUESTED",
                self._order_id(existing) if existing is not None else None,
                quantity,
                normalized_stop,
                "REQUESTED",
                (
                    f"old_stop_order_id={row.get('protective_stop_order_id')}; "
                    f"old_stop_state={row.get('protective_stop_status')}; "
                    f"remaining_quantity={quantity}; actual_entry_fill={entry_price}; "
                    f"normalized_be_stop={normalized_stop}; action={request_action}"
                ),
                order_role="PROTECTIVE_STOP",
            )

        generation = safe_int(row.get("protective_stop_generation"), 0) + 1
        row["protective_stop_generation"] = generation
        row["_protective_stop_pending_generation"] = generation
        row["_protective_stop_pending_expected_quantity"] = int(quantity)
        row["_protective_stop_pending_expected_price"] = float(normalized_stop)
        row["_protective_stop_pending_signature"] = signature
        row["_protective_stop_pending_allows_undercoverage"] = bool(
            allow_temporary_undercoverage
        )
        row["protective_stop_attempt_count"] = safe_int(
            row.get("protective_stop_attempt_count"), 0
        ) + 1
        if existing is not None:
            row["_protective_stop_pending_order_id"] = self._order_id(existing)
            order = copy(existing.order)
            # IBKR keeps totalQuantity cumulative after a partial fill. Add the
            # already-filled amount so `quantity` remains the desired working
            # protection, rather than accidentally reducing it a second time.
            order.totalQuantity = max(
                self._filled_quantity(existing), self._protective_stop_fill_total(row)
            ) + int(quantity)
            order.auxPrice = float(normalized_stop)
            order.tif = "DAY"
            order.outsideRth = False
            row["protective_stop_status"] = "STOP_REPLACE_PENDING"
            try:
                trade = data_manager.ib.placeOrder(contract, order)
            except Exception as exc:
                row.pop("_protective_stop_pending_generation", None)
                self._record_protective_stop_failure(
                    state,
                    row,
                    now,
                    error_code=None,
                    error_message=str(exc),
                    normalized_stop=normalized_stop,
                    quantity=quantity,
                    signature=signature,
                    status="STOP_REJECTED",
                    protection_still_active=protection_was_active,
                )
                return bool(row.get("broker_protection_active"))
            event_type = "PROTECTIVE_STOP_REPLACE_SUBMITTED"
        else:
            order = self._stop_order(
                action,
                int(quantity),
                float(normalized_stop),
                account=account,
                order_ref=broker_ref,
                tif="DAY",
                outside_rth=False,
            )
            row["protective_stop_status"] = "STOP_SUBMITTED"
            row["broker_protection_active"] = False
            try:
                trade = data_manager.ib.placeOrder(contract, order)
            except Exception as exc:
                row.pop("_protective_stop_pending_generation", None)
                self._record_protective_stop_failure(
                    state,
                    row,
                    now,
                    error_code=None,
                    error_message=str(exc),
                    normalized_stop=normalized_stop,
                    quantity=quantity,
                    signature=signature,
                    status="STOP_REJECTED",
                )
                return False
            event_type = "PROTECTIVE_STOP_SUBMITTED"
        self._remember_broker_trade(trade)
        if safe_int(row.get("_protective_stop_pending_generation"), 0) == generation:
            row["_protective_stop_pending_order_id"] = self._order_id(trade)
        row.update(
            {
                "broker_stop_ref": broker_ref,
                "protective_stop_order_id": self._order_id(trade),
                "initial_stop_order_id": row.get("initial_stop_order_id")
                or self._order_id(trade),
                "protective_stop_broker_status": self._trade_status(trade),
                "protective_stop_requested_price": normalized_stop,
                "protective_stop_requested_signature": signature,
                "runner_current_stop": normalized_stop,
            }
        )
        self._attach_trade_events(trade, row, state, "PROTECTIVE_STOP")
        submission_message = (
            f"order_id={self._order_id(trade)}; revision={generation}; "
            f"quantity={quantity}; stop_price={normalized_stop}"
        )
        self.logger.info(
            "%s: %s",
            (
                "PROTECTIVE STOP MODIFICATION SUBMITTED"
                if existing is not None
                else "PROTECTIVE STOP SUBMITTED"
            ),
            submission_message,
        )
        self._event(
            state, now, row["trade_id"], row["symbol"], event_type,
            self._order_id(trade), quantity, normalized_stop,
            row["protective_stop_status"],
            f"Protective stop submitted; awaiting broker acknowledgement; "
            f"{submission_message}.",
            order_role="PROTECTIVE_STOP",
            candidate_metadata={
                "raw_strategy_stop_price": stop_price,
                "minimum_tick": minimum_tick,
                "normalized_broker_stop_price": normalized_stop,
                "normalization_mode": normalization_mode,
                "broker_protection_active": bool(
                    row.get("broker_protection_active")
                ),
                "protective_stop_retry_count": retry_count,
            },
        )
        acknowledged = await self._wait_for_protective_stop_ack(
            data_manager,
            state,
            row,
            trade,
            generation,
            now,
            is_new=existing is None or trade is not existing,
            normalized_stop=normalized_stop,
            quantity=quantity,
            signature=signature,
            protection_still_active=protection_was_active,
        )
        return acknowledged

    async def _wait_for_protective_stop_ack(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        row: dict[str, Any],
        trade: Any,
        generation: int,
        submitted_at: datetime,
        *,
        is_new: bool,
        normalized_stop: float,
        quantity: int,
        signature: str,
        protection_still_active: bool,
    ) -> bool:
        """Use callbacks first, then reconcile broker state before declaring failure."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + float(
            self.config.futures_orb_protective_stop_ack_timeout_seconds
        )
        broker_status = ""
        while True:
            if row.get("protective_stop_status") in {
                "STOP_REJECTED",
                "STOP_CANCELLED",
            }:
                return False
            if safe_int(
                row.get("protective_stop_acknowledged_generation"), 0
            ) == generation:
                return True
            if self._protective_stop_terminal(row, trade):
                return True
            if safe_int(
                row.get("protective_stop_coverage_mismatch_generation"), 0
            ) == generation:
                break
            broker_status = self._normalized_status(self._trade_status(trade))
            if is_new and broker_status in PROTECTIVE_STOP_ACTIVE_BROKER_STATUSES:
                if self._activate_protective_stop(
                    state,
                    row,
                    trade,
                    generation,
                    datetime.now(EASTERN),
                    acknowledgement_source="CALLBACK",
                ):
                    return True
            if broker_status in TERMINAL_ORDER_STATUSES:
                break
            if loop.time() >= deadline:
                break
            await asyncio.sleep(
                float(self.config.futures_orb_execution_poll_interval_seconds)
            )

        if broker_status in TERMINAL_ORDER_STATUSES:
            terminal_status = (
                "STOP_CANCELLED"
                if broker_status in {"CANCELLED", "APICANCELLED"}
                else "STOP_REJECTED"
            )
            self._record_protective_stop_failure(
                state,
                row,
                datetime.now(EASTERN),
                error_code=row.get("protective_stop_last_error_code"),
                error_message=(row.get("protective_stop_last_error_message") or
                               f"IBKR reported terminal stop status {broker_status}."),
                normalized_stop=normalized_stop,
                quantity=quantity,
                signature=signature,
                status=terminal_status,
                protection_still_active=False,
            )
            return False

        timeout_time = datetime.now(EASTERN)
        timeout_message = (
            f"order_id={self._order_id(trade)}; revision={generation}; "
            f"requested_quantity={quantity}; requested_stop={normalized_stop}; "
            "action=BROKER_RECONCILIATION"
        )
        self.logger.warning("PROTECTIVE STOP ACK TIMEOUT: %s", timeout_message)
        self._event(
            state,
            timeout_time,
            row["trade_id"],
            row["symbol"],
            "PROTECTIVE_STOP_ACK_TIMEOUT",
            self._order_id(trade),
            quantity,
            normalized_stop,
            "BROKER_RECONCILIATION_REQUIRED",
            timeout_message,
            order_role="PROTECTIVE_STOP",
        )
        return await self._reconcile_protective_stop_ack(
            data_manager,
            state,
            row,
            trade,
            generation,
            normalized_stop=normalized_stop,
            quantity=quantity,
            signature=signature,
            protection_still_active=protection_still_active,
        )

    async def _reconcile_protective_stop_ack(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        row: dict[str, Any],
        requested_trade: Any,
        generation: int,
        *,
        normalized_stop: float,
        quantity: int,
        signature: str,
        protection_still_active: bool,
    ) -> bool:
        """Confirm a timed-out stop revision from a fresh broker order snapshot."""
        if generation != safe_int(row.get("_protective_stop_pending_generation"), 0):
            return False
        if signature != str(row.get("_protective_stop_pending_signature", "")):
            return False

        ib = getattr(data_manager, "ib", None)
        broker_trades: list[Any] = []
        reconciliation_error = ""
        try:
            try:
                broker_trades = list(await asyncio.wait_for(ib.reqOpenOrdersAsync(), timeout=5))
            except (AttributeError, TypeError):
                broker_trades = list(await asyncio.wait_for(ib.reqAllOpenOrdersAsync(), timeout=5))
        except Exception as exc:
            reconciliation_error = str(exc)

        if safe_int(row.get("protective_stop_acknowledged_generation"), 0) == generation:
            return True
        if generation != safe_int(row.get("_protective_stop_pending_generation"), 0):
            return False
        requested_order_id = self._order_id(requested_trade)
        matching = next(
            (
                candidate
                for candidate in broker_trades
                if self._broker_stop_matches_request(
                    row,
                    requested_trade,
                    candidate,
                    quantity=quantity,
                    normalized_stop=normalized_stop,
                )
            ),
            None,
        )
        if matching is not None:
            self._remember_broker_trade(matching)
            self._attach_trade_events(matching, row, state, "PROTECTIVE_STOP")
            activated = self._activate_protective_stop(
                state,
                row,
                matching,
                generation,
                datetime.now(EASTERN),
                acknowledgement_source="BROKER_RECONCILIATION",
            )
            if activated:
                return True

        observed = next(
            (
                candidate
                for candidate in broker_trades
                if self._order_id(candidate) == requested_order_id
            ),
            None,
        )
        observed_order = getattr(observed, "order", None)
        observed_status = self._trade_status(observed) if observed is not None else ""
        observed_quantity = (
            self._working_protective_stop_quantity(observed)
            if observed is not None
            else None
        )
        observed_stop = self._number(getattr(observed_order, "auxPrice", None))
        message = (
            f"order_id={requested_order_id}; revision={generation}; "
            f"requested_quantity={quantity}; requested_stop={normalized_stop}; "
            f"broker_quantity={observed_quantity}; broker_stop={observed_stop}; "
            f"broker_status={observed_status or 'NOT_FOUND'}; "
            f"reconciliation_error={reconciliation_error or 'NONE'}"
        )
        self.logger.critical("PROTECTIVE STOP UNCONFIRMED: %s", message)
        unconfirmed = dict(row.get("_unconfirmed_stop_attempts") or {})
        unconfirmed[signature] = safe_int(unconfirmed.get(signature), 0) + 1
        row["_unconfirmed_stop_attempts"] = unconfirmed
        if unconfirmed[signature] >= max(1, int(self.config.futures_orb_protective_stop_max_retries)):
            self._flag_execution_anomaly(
                state, row, datetime.now(EASTERN), "STOP_ACK_RECOVERY_EXHAUSTED", message,
            )
        row.update(
            {
                "protective_stop_status": "STOP_ACK_UNCONFIRMED",
                "protective_stop_broker_status": observed_status,
                "broker_protection_active": bool(protection_still_active),
                "protective_stop_reconciliation_required": True,
                "protective_stop_last_error_code": None,
                "protective_stop_last_error_message": message,
            }
        )
        self._clear_pending_protective_stop_request(row)
        self._event(
            state,
            datetime.now(EASTERN),
            row["trade_id"],
            row["symbol"],
            "PROTECTIVE_STOP_UNCONFIRMED",
            requested_order_id,
            quantity,
            normalized_stop,
            "STOP_ACK_UNCONFIRMED",
            message,
            order_role="PROTECTIVE_STOP",
        )
        return False

    def _broker_stop_matches_request(
        self,
        row: dict[str, Any],
        requested_trade: Any,
        broker_trade: Any,
        *,
        quantity: int,
        normalized_stop: float,
    ) -> bool:
        """Match a broker working order to the exact current stop revision."""
        requested_order = getattr(requested_trade, "order", None)
        broker_order = getattr(broker_trade, "order", None)
        if requested_order is None or broker_order is None:
            return False
        if self._order_id(broker_trade) != self._order_id(requested_trade):
            return False
        requested_perm_id = safe_int(
            getattr(getattr(requested_trade, "orderStatus", None), "permId", None),
            0,
        )
        broker_perm_id = safe_int(
            getattr(getattr(broker_trade, "orderStatus", None), "permId", None),
            0,
        )
        if requested_perm_id > 0 and broker_perm_id > 0 and requested_perm_id != broker_perm_id:
            return False
        if self._normalized_status(self._trade_status(broker_trade)) not in PROTECTIVE_STOP_ACTIVE_BROKER_STATUSES:
            return False
        expected_action = "SELL" if row.get("direction") == "LONG" else "BUY"
        if str(getattr(broker_order, "action", "")).upper() != expected_action:
            return False
        if str(getattr(broker_order, "orderType", "")).upper() != "STP":
            return False
        if self._working_protective_stop_quantity(
            broker_trade, execution_filled=self._protective_stop_fill_total(row)
        ) != int(quantity):
            return False
        broker_price = self._number(getattr(broker_order, "auxPrice", None))
        minimum_tick = self._number(row.get("minimum_tick")) or 0.01
        if not self._broker_prices_match(broker_price, normalized_stop, minimum_tick):
            return False
        expected_symbol = str(row.get("symbol", "")).upper()
        broker_contract = getattr(broker_trade, "contract", None)
        broker_symbol = self._contract_symbol(broker_contract).upper()
        if expected_symbol and broker_symbol and expected_symbol != broker_symbol:
            return False
        requested_contract = getattr(requested_trade, "contract", None)
        requested_con_id = safe_int(getattr(requested_contract, "conId", None), 0)
        broker_con_id = safe_int(getattr(broker_contract, "conId", None), 0)
        return not (
            requested_con_id > 0
            and broker_con_id > 0
            and requested_con_id != broker_con_id
        )

    @staticmethod
    def _broker_prices_match(left: Any, right: Any, minimum_tick: Any) -> bool:
        """Compare broker prices with a tolerance far smaller than one tick."""
        try:
            left_value = Decimal(str(left))
            right_value = Decimal(str(right))
            tick = Decimal(str(minimum_tick))
        except (InvalidOperation, TypeError, ValueError):
            return False
        tolerance = max(Decimal("1e-9"), abs(tick) * Decimal("1e-9"))
        return abs(left_value - right_value) <= tolerance

    def _activate_protective_stop(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        trade: Any,
        generation: int,
        now: datetime,
        *,
        acknowledgement_source: str = "CALLBACK",
    ) -> bool:
        """Record broker-confirmed protection for one exact stop generation."""
        if generation > 0 and safe_int(
            row.get("protective_stop_acknowledged_generation"), 0
        ) == generation:
            return True
        if generation != safe_int(row.get("_protective_stop_pending_generation"), 0):
            return False
        pending_order_id = safe_int(
            row.get("_protective_stop_pending_order_id"), -1
        )
        if pending_order_id >= 0 and self._order_id(trade) != pending_order_id:
            return False
        if self._normalized_status(self._trade_status(trade)) not in PROTECTIVE_STOP_ACTIVE_BROKER_STATUSES:
            return False
        price = self._number(getattr(getattr(trade, "order", None), "auxPrice", None))
        quantity = self._working_protective_stop_quantity(
            trade, execution_filled=self._protective_stop_fill_total(row)
        )
        broker_status = self._trade_status(trade)
        current_quantity = safe_int(row.get("current_position_quantity"), 0)
        expected_quantity = safe_int(
            row.get("_protective_stop_pending_expected_quantity"),
            current_quantity,
        )
        expected_price = self._number(
            row.get("_protective_stop_pending_expected_price")
        )
        minimum_tick = self._number(row.get("minimum_tick")) or 0.01
        price_matches = (
            expected_price is not None
            and self._broker_prices_match(price, expected_price, minimum_tick)
        )
        if not price_matches or not self._broker_stop_matches_request(
            row, trade, trade, quantity=expected_quantity, normalized_stop=expected_price
        ):
            return False
        broker_contract = getattr(trade, "contract", None)
        if row.get("contract_con_id") and not self._matches_contract(row, broker_contract):
            return False
        full_coverage = quantity == current_quantity
        pre_exit = row.get("_protective_stop_pending_allows_undercoverage", False)
        safe_partial = 0 < quantity < current_quantity
        row.update(
            {
                "protective_stop_status": (
                    "STOP_ACTIVE" if full_coverage else
                    "STOP_ACTIVE_TRANSITION" if safe_partial and pre_exit else
                    "STOP_COVERAGE_SYNC_PENDING"
                ),
                "protective_stop_broker_status": broker_status,
                "broker_protection_active": full_coverage or (safe_partial and pre_exit),
                "protective_stop_full_coverage": full_coverage,
                "protective_stop_acknowledged_generation": generation,
                "protective_stop_quantity": quantity,
                "current_active_stop_price": price,
                "runner_current_stop": price,
                "protective_stop_retry_count": 0,
                "protective_stop_last_error_code": None,
                "protective_stop_last_error_message": "",
                "protective_stop_ack_source": acknowledgement_source,
                "protective_stop_reconciliation_required": False,
            }
        )
        row.pop("protective_stop_coverage_mismatch_generation", None)
        row.pop("_unconfirmed_stop_attempts", None)
        self._clear_pending_protective_stop_request(row)
        self._initialize_protective_stop_fill_tracking(
            row,
            quantity=quantity,
        )
        if self._protective_stop_fill_total(row) > 0:
            self._refresh_protective_stop_fill_lifecycle(
                state,
                row,
                trade,
                now,
            )
        self._event(
            state,
            now,
            row["trade_id"],
            row["symbol"],
            "PROTECTIVE_STOP_ACTIVE" if full_coverage or pre_exit else "PROTECTION_SYNC_REQUIRED",
            self._order_id(trade),
            quantity,
            price,
            broker_status,
            (
                f"IBKR acknowledged full protective-stop coverage via "
                f"{acknowledgement_source}."
                if full_coverage
                else (
                    f"IBKR acknowledged revision {generation} via {acknowledgement_source}; "
                    f"confirmed_quantity={quantity}; current_position={current_quantity}."
                )
            ),
            order_role="PROTECTIVE_STOP",
            candidate_metadata={
                "broker_protection_active": row["broker_protection_active"],
                "acknowledgement_source": acknowledgement_source,
            },
        )
        self.logger.info(
            "PROTECTIVE STOP ACTIVE: order_id=%s; revision=%s; quantity=%s; "
            "stop_price=%s; ack_source=%s",
            self._order_id(trade),
            generation,
            quantity,
            price,
            acknowledgement_source,
        )
        return True

    @staticmethod
    def _clear_pending_protective_stop_request(row: dict[str, Any]) -> None:
        """Remove the identity of a completed or abandoned stop revision."""
        for field in (
            "_protective_stop_pending_generation",
            "_protective_stop_pending_order_id",
            "_protective_stop_pending_expected_quantity",
            "_protective_stop_pending_expected_price",
            "_protective_stop_pending_signature",
            "_protective_stop_pending_allows_undercoverage",
        ):
            row.pop(field, None)

    def _record_protective_stop_failure(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        now: datetime,
        *,
        error_code: Any,
        error_message: str,
        normalized_stop: float | None,
        quantity: int,
        signature: str,
        status: str,
        protection_still_active: bool = False,
    ) -> None:
        """Persist one stop failure once and open a guard for its parameters."""
        failure_key = "|".join(
            (
                str(row.get("protective_stop_order_id") or ""),
                str(error_code or ""),
                signature,
            )
        )
        handled = set(row.get("protective_stop_handled_failure_keys", []))
        if failure_key in handled:
            return
        handled.add(failure_key)
        failed_signatures = set(row.get("protective_stop_failed_signatures", []))
        failed_signatures.add(signature)
        retry_count = safe_int(row.get("protective_stop_retry_count"), 0) + 1
        row.update(
            {
                "protective_stop_status": status,
                "protective_stop_broker_status": str(
                    row.get("protective_stop_broker_status") or ""
                ),
                "broker_protection_active": protection_still_active,
                "protective_stop_retry_count": retry_count,
                "protective_stop_last_error_code": error_code,
                "protective_stop_last_error_message": error_message,
                "protective_stop_failed_signatures": sorted(failed_signatures),
                "protective_stop_handled_failure_keys": sorted(handled),
            }
        )
        self._clear_pending_protective_stop_request(row)
        self._clear_protective_stop_correction(row)
        self._mark_management_invalid(row, "PROTECTIVE_STOP_FAILURE")
        self._event(
            state,
            now,
            row["trade_id"],
            row["symbol"],
            (
                "PROTECTIVE_STOP_CANCELLED"
                if status == "STOP_CANCELLED"
                else "PROTECTIVE_STOP_REJECTED"
            ),
            row.get("protective_stop_order_id"),
            quantity,
            normalized_stop,
            status,
            error_message,
            order_role="PROTECTIVE_STOP",
            error_code=error_code,
            error_message=error_message,
            candidate_metadata={
                "normalized_broker_stop_price": normalized_stop,
                "broker_protection_active": protection_still_active,
                "protective_stop_retry_count": retry_count,
            },
        )
        self._emit_critical_protection_failure(
            state,
            row,
            now,
            quantity=quantity,
            intended_stop=row.get("protective_stop_requested_price"),
            normalized_stop=normalized_stop,
            error_code=error_code,
            error_message=error_message,
            signature=signature,
        )

    def _emit_critical_protection_failure(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        now: datetime,
        *,
        quantity: int,
        intended_stop: Any,
        normalized_stop: Any,
        error_code: Any,
        error_message: str,
        signature: str,
    ) -> None:
        """Emit one unmistakable critical event per failed stop signature."""
        emitted = set(row.get("critical_protection_failure_signatures", []))
        if signature in emitted:
            return
        emitted.add(signature)
        row["critical_protection_failure_signatures"] = sorted(emitted)
        message = (
            f"symbol={row.get('symbol')}; side={row.get('direction')}; "
            f"current_quantity={quantity}; entry={row.get('entry_average_fill_price')}; "
            f"intended_stop={intended_stop}; normalized_stop={normalized_stop}; "
            f"broker_error={error_code}: {error_message}; "
            f"retry_count={row.get('protective_stop_retry_count')}; "
            f"broker_protection_active={bool(row.get('broker_protection_active'))}"
        )
        self.logger.critical("PROTECTIVE_STOP_FAILURE: %s", message)
        self._event(
            state,
            now,
            row["trade_id"],
            row["symbol"],
            "CRITICAL_PROTECTIVE_STOP_FAILURE",
            row.get("protective_stop_order_id"),
            quantity,
            normalized_stop,
            "CRITICAL",
            message,
            order_role="PROTECTIVE_STOP",
            error_code=error_code,
            error_message=error_message,
            candidate_metadata={
                "normalized_broker_stop_price": normalized_stop,
                "broker_protection_active": bool(
                    row.get("broker_protection_active")
                ),
                "protective_stop_retry_count": row.get(
                    "protective_stop_retry_count"
                ),
            },
        )

    @staticmethod
    def _mark_management_invalid(row: dict[str, Any], reason: str) -> None:
        row["execution_quality_status"] = (
            "EXECUTION_VALID_BUT_MANAGEMENT_INVALID"
        )
        row["management_valid"] = False
        row["management_invalid_reason"] = reason

    @staticmethod
    def _mark_execution_invalid(row: dict[str, Any], reason: str) -> None:
        row["execution_quality_status"] = "EXECUTION_INVALID_RISK_COMPLIANCE"
        row["management_valid"] = False
        row["management_invalid_reason"] = reason

    def _flag_execution_anomaly(
        self, state: dict[str, Any], row: dict[str, Any], now: datetime,
        reason: str, message: str,
    ) -> None:
        reasons = list(row.get("execution_anomaly_reasons") or ())
        if reason in reasons:
            return
        reasons.append(reason)
        row["execution_anomaly_reasons"] = reasons
        self._mark_management_invalid(row, reason)
        self._event(
            state, now, row["trade_id"], row["symbol"], "EXECUTION_MANAGEMENT_ANOMALY",
            row.get("protective_stop_order_id"), row.get("current_position_quantity"),
            None, reason, message,
        )

    @staticmethod
    def _protective_stop_signature(
        action: str,
        quantity: int,
        stop_price: float,
    ) -> str:
        return f"{action}|{int(quantity)}|{Decimal(str(stop_price)).normalize()}"

    @staticmethod
    def _protective_stop_fill_records(
        row: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        """Return unique executions belonging to the current protective order."""
        current_order_id = safe_int(row.get("protective_stop_order_id"), 0)
        records: dict[str, dict[str, Any]] = {}
        for exec_id, record in (
            row.get("execution_fills_by_exec_id", {}) or {}
        ).items():
            if str(record.get("order_role", "")) != "PROTECTIVE_STOP":
                continue
            record_order_id = safe_int(record.get("order_id"), 0)
            if (
                current_order_id > 0
                and record_order_id > 0
                and record_order_id != current_order_id
            ):
                continue
            records[str(exec_id)] = record
        return records

    @classmethod
    def _protective_stop_fill_total(cls, row: dict[str, Any]) -> int:
        """Return cumulative protective quantity from the deduplicated ledger."""
        return sum(
            safe_int(record.get("quantity"), 0)
            for record in cls._protective_stop_fill_records(row).values()
        )

    @staticmethod
    def _non_stop_exit_fill_total(row: dict[str, Any]) -> int:
        """Return fills from targets, reductions, manual exits, and EOD exits."""
        return sum(
            safe_int(record.get("quantity"), 0)
            for record in (
                row.get("execution_fills_by_exec_id", {}) or {}
            ).values()
            if str(record.get("order_role", ""))
            not in {"", "ENTRY", "PROTECTIVE_STOP"}
        )

    def _initialize_protective_stop_fill_tracking(
        self,
        row: dict[str, Any],
        *,
        quantity: int,
    ) -> None:
        """Start a clean fill lifecycle for one broker-confirmed stop revision."""
        cumulative = self._protective_stop_fill_total(row)
        original_quantity = max(int(quantity) + cumulative, cumulative)
        row.update(
            {
                "protective_stop_original_quantity": original_quantity,
                "protective_stop_cumulative_filled_quantity": cumulative,
                "protective_stop_remaining_expected_quantity": max(
                    0, original_quantity - cumulative
                ),
                "protective_stop_fill_exec_ids": sorted(
                    self._protective_stop_fill_records(row)
                ),
                "protective_stop_external_exit_quantity_baseline": (
                    self._non_stop_exit_fill_total(row)
                ),
                "protective_stop_fill_started_at": (
                    row.get("protective_stop_fill_started_at")
                    if cumulative > 0
                    else None
                ),
                "protective_stop_reconciliation_pending": (
                    bool(row.get("protective_stop_reconciliation_pending"))
                    if cumulative > 0
                    else False
                ),
                "protective_stop_reconciliation_deadline": (
                    row.get("protective_stop_reconciliation_deadline")
                    if cumulative > 0
                    else None
                ),
            }
        )
        self._clear_protective_stop_correction(row)

    def _refresh_protective_stop_fill_lifecycle(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        trade: Any | None,
        now: datetime,
    ) -> str:
        """Advance STOP_FILLING from unique executions and terminal broker state."""
        records = self._protective_stop_fill_records(row)
        previous_ids = {
            str(value)
            for value in (row.get("protective_stop_fill_exec_ids", []) or [])
        }
        current_ids = set(records)
        new_ids = sorted(current_ids - previous_ids)
        cumulative = sum(
            safe_int(record.get("quantity"), 0)
            for record in records.values()
        )
        broker_status = (
            self._trade_status(trade)
            if trade is not None
            else str(row.get("protective_stop_broker_status", "") or "")
        )
        normalized_broker_status = self._normalized_status(broker_status)
        broker_total = safe_int(
            getattr(getattr(trade, "order", None), "totalQuantity", None),
            0,
        )
        original = max(
            safe_int(row.get("protective_stop_original_quantity"), 0),
            broker_total,
            cumulative,
        )
        if original <= 0:
            original = max(
                safe_int(row.get("protective_stop_quantity"), 0),
                cumulative,
            )
        previous_cumulative = safe_int(
            row.get("protective_stop_cumulative_filled_quantity"), 0
        )
        remaining_expected = max(0, original - cumulative)
        current_position = max(
            0, safe_int(row.get("current_position_quantity"), 0)
        )
        row.update(
            {
                "protective_stop_original_quantity": original,
                "protective_stop_cumulative_filled_quantity": cumulative,
                "protective_stop_remaining_expected_quantity": remaining_expected,
                "protective_stop_fill_exec_ids": sorted(current_ids),
                "protective_stop_broker_status": broker_status,
            }
        )

        broker_filled = normalized_broker_status == PROTECTIVE_STOP_FILLED_BROKER_STATUS
        ledger_filled = original > 0 and cumulative >= original
        if broker_filled or ledger_filled:
            row.update(
                {
                    "protective_stop_status": "STOP_FILLED",
                    "protective_stop_quantity": 0,
                    "protective_stop_remaining_expected_quantity": 0,
                    "protective_stop_reconciliation_pending": False,
                    "protective_stop_reconciliation_deadline": None,
                    "broker_protection_active": False,
                    "protective_stop_full_coverage": False,
                    "protective_stop_reconciliation_required": False,
                }
            )
            self._clear_pending_protective_stop_request(row)
            self._clear_protective_stop_correction(row)
            terminal_key = str(
                safe_int(row.get("protective_stop_order_id"), 0)
            )
            if row.get("protective_stop_terminal_event_key") != terminal_key:
                row["protective_stop_terminal_event_key"] = terminal_key
                self._event(
                    state,
                    now,
                    row["trade_id"],
                    row["symbol"],
                    "PROTECTIVE_STOP_FILLED",
                    row.get("protective_stop_order_id"),
                    cumulative or original,
                    row.get("current_active_stop_price"),
                    broker_status or "FILLED_BY_EXECUTION_LEDGER",
                    (
                        f"Protective stop reached terminal fill state; "
                        f"original_quantity={original}; cumulative_fill_quantity="
                        f"{cumulative}; position_quantity={current_position}."
                    ),
                    order_role="PROTECTIVE_STOP",
                    filled=cumulative,
                    remaining=0,
                )
            if current_position == 0 and not self._entry_order_unsettled(row) and not row.get("_pending_exit_ref"):
                row.update(
                    {
                        "status": "CLOSED_STOP_FILLED",
                        "execution_status": "CLOSED_STOP_FILLED",
                        "active_risk_dollars": 0.0,
                        "risk_released": True,
                    }
                )
                if (
                    row.get("management_invalid_reason")
                    == "PROTECTIVE_STOP_FAILURE"
                    and safe_int(row.get("protective_stop_last_error_code"), 0)
                    in {104, 10148}
                    and not row.get("execution_anomaly_reasons")
                ):
                    row.update(
                        {
                            "management_valid": True,
                            "management_invalid_reason": "",
                            "execution_quality_status": "EXECUTION_VALID",
                        }
                    )
            return "STOP_FILLED"

        if cumulative <= 0:
            return str(row.get("protective_stop_status", "") or "")

        first_fill = previous_cumulative <= 0
        fill_changed = cumulative != previous_cumulative or bool(new_ids)
        if first_fill and row.get("protective_stop_external_exit_quantity_baseline") is None:
            row["protective_stop_external_exit_quantity_baseline"] = (
                self._non_stop_exit_fill_total(row)
            )
        if fill_changed:
            row["protective_stop_fill_started_at"] = (
                row.get("protective_stop_fill_started_at") or now.isoformat()
            )
            row["protective_stop_reconciliation_deadline"] = (
                now
                + timedelta(
                    seconds=float(
                        self.config.futures_orb_protective_stop_fill_grace_seconds
                    )
                )
            ).isoformat()
            self._clear_protective_stop_correction(row)
        row.update(
            {
                "protective_stop_status": "STOP_FILLING",
                "protective_stop_quantity": remaining_expected,
                "broker_protection_active": remaining_expected > 0,
                "protective_stop_full_coverage": (
                    remaining_expected == current_position and current_position > 0
                ),
            }
        )
        if first_fill:
            first_quantity = sum(
                safe_int(records[exec_id].get("quantity"), 0)
                for exec_id in new_ids
            )
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "PROTECTIVE_STOP_FILL_STARTED",
                row.get("protective_stop_order_id"),
                first_quantity,
                row.get("current_active_stop_price"),
                "STOP_FILLING",
                (
                    f"original_quantity={original}; first_fill_quantity="
                    f"{first_quantity}; cumulative_fill_quantity={cumulative}; "
                    f"position_after_fill={current_position}."
                ),
                order_role="PROTECTIVE_STOP",
                filled=cumulative,
                remaining=remaining_expected,
            )
        for exec_id in new_ids:
            record = records[exec_id]
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "PROTECTIVE_STOP_PARTIAL_FILL",
                row.get("protective_stop_order_id"),
                safe_int(record.get("quantity"), 0),
                record.get("price"),
                "STOP_FILLING",
                (
                    f"execution_id={exec_id}; fill_quantity="
                    f"{safe_int(record.get('quantity'), 0)}; "
                    f"cumulative_fill_quantity={cumulative}; "
                    f"expected_remaining={remaining_expected}."
                ),
                order_role="PROTECTIVE_STOP",
                exec_id=exec_id,
                filled=cumulative,
                remaining=remaining_expected,
                broker_timestamp=record.get("timestamp"),
            )
        if current_position == 0 and remaining_expected > 0:
            row["protective_stop_reconciliation_pending"] = True
            reconciliation_key = (
                f"{safe_int(row.get('protective_stop_order_id'), 0)}|"
                f"{current_position}|{remaining_expected}|{cumulative}|"
                f"{normalized_broker_status}"
            )
            if row.get("protective_stop_fill_reconciliation_key") != reconciliation_key:
                row["protective_stop_fill_reconciliation_key"] = reconciliation_key
                self._event(
                    state,
                    now,
                    row["trade_id"],
                    row["symbol"],
                    "PROTECTIVE_STOP_FILL_RECONCILING",
                    row.get("protective_stop_order_id"),
                    remaining_expected,
                    row.get("current_active_stop_price"),
                    broker_status or "CALLBACKS_PENDING",
                    (
                        f"position_quantity={current_position}; local_remaining="
                        f"{remaining_expected}; cumulative_fill_quantity={cumulative}; "
                        "reason=POSITION_FLAT_BEFORE_FINAL_STOP_CALLBACK."
                    ),
                    order_role="PROTECTIVE_STOP",
                    filled=cumulative,
                    remaining=remaining_expected,
                )
        return "STOP_FILLING"

    @staticmethod
    def _clear_protective_stop_correction(row: dict[str, Any]) -> None:
        row["protective_stop_correction_pending"] = False
        row["protective_stop_correction_signature"] = ""
        row["protective_stop_correction_requested_at"] = None

    def _claim_protective_stop_correction(
        self,
        row: dict[str, Any],
        signature: str,
        now: datetime,
    ) -> bool:
        """Allow one identical broker correction per acknowledgement interval."""
        previous = str(row.get("protective_stop_correction_signature", "") or "")
        requested_at = pd.to_datetime(
            row.get("protective_stop_correction_requested_at"), errors="coerce"
        )
        still_pending = bool(row.get("protective_stop_correction_pending"))
        if still_pending and previous == signature and not pd.isna(requested_at):
            if requested_at.tzinfo is None:
                requested_at = requested_at.tz_localize(EASTERN)
            else:
                requested_at = requested_at.tz_convert(EASTERN)
            elapsed = (pd.Timestamp(now) - requested_at).total_seconds()
            if elapsed < float(
                self.config.futures_orb_protective_stop_ack_timeout_seconds
            ):
                return False
        row.update(
            {
                "protective_stop_correction_pending": True,
                "protective_stop_correction_signature": signature,
                "protective_stop_correction_requested_at": now.isoformat(),
            }
        )
        return True

    def _protective_stop_fill_grace_active(
        self,
        row: dict[str, Any],
        now: datetime,
    ) -> bool:
        deadline = pd.to_datetime(
            row.get("protective_stop_reconciliation_deadline"), errors="coerce"
        )
        if pd.isna(deadline):
            return False
        if deadline.tzinfo is None:
            deadline = deadline.tz_localize(EASTERN)
        else:
            deadline = deadline.tz_convert(EASTERN)
        return pd.Timestamp(now) < deadline

    def _protective_stop_external_exit_delta(self, row: dict[str, Any]) -> int:
        baseline = safe_int(
            row.get("protective_stop_external_exit_quantity_baseline"), 0
        )
        exits = self._non_stop_exit_fill_total(row)
        if exits <= baseline:
            return 0
        # On restart an earlier reduction may arrive after the stop snapshot.
        # Its broker execution time, not its replay order, identifies it.
        stop_times = [
            pd.to_datetime(fill.get("timestamp"), errors="coerce", utc=True)
            for fill in self._protective_stop_fill_records(row).values()
        ]
        known_stop_times = [stamp for stamp in stop_times if not pd.isna(stamp)]
        if known_stop_times:
            first_stop = min(known_stop_times)
            earlier_exits = sum(
                safe_int(fill.get("quantity"), 0)
                for fill in (row.get("execution_fills_by_exec_id") or {}).values()
                if str(fill.get("order_role", "")) not in {"", "ENTRY", "PROTECTIVE_STOP"}
                and pd.to_datetime(fill.get("timestamp"), errors="coerce", utc=True) < first_stop
            )
            baseline = max(baseline, earlier_exits)
        return max(0, exits - baseline)

    def _should_defer_protective_stop_correction(
        self,
        row: dict[str, Any],
        trade: Any | None,
        now: datetime,
    ) -> bool:
        """Defer only mismatches attributable to the same stop's own fills."""
        if row.get("protective_stop_status") != "STOP_FILLING":
            return False
        if trade is not None and not self._is_current_protective_trade(row, trade):
            return False
        if self._protective_stop_fill_total(row) <= 0:
            return False
        if self._protective_stop_external_exit_delta(row) > 0:
            return False
        return self._protective_stop_fill_grace_active(row, now)

    def _protective_stop_terminal(
        self,
        row: dict[str, Any],
        trade: Any | None = None,
    ) -> bool:
        if row.get("protective_stop_status") == "STOP_FILLED":
            return True
        if (
            self._normalized_status(
                str(row.get("protective_stop_broker_status", "") or "")
            )
            == PROTECTIVE_STOP_FILLED_BROKER_STATUS
        ):
            return True
        if (
            trade is not None
            and self._normalized_status(self._trade_status(trade))
            == PROTECTIVE_STOP_FILLED_BROKER_STATUS
        ):
            return True
        original = safe_int(row.get("protective_stop_original_quantity"), 0)
        cumulative = self._protective_stop_fill_total(row)
        return original > 0 and cumulative >= original

    def _find_current_protective_trade(self, row: dict[str, Any]) -> Any | None:
        """Return the current stop even while IBKR reports a cancel state."""
        order_id = row.get("protective_stop_order_id")
        broker_ref = str(row.get("broker_stop_ref") or "")
        for trade in self._broker_open_trades:
            trade_order = getattr(trade, "order", None)
            same_id = (
                order_id not in (None, "")
                and self._order_id(trade) == safe_int(order_id, -1)
            )
            same_ref = broker_ref and str(
                getattr(trade_order, "orderRef", "") or ""
            ) == broker_ref
            if same_id or same_ref:
                return trade
        return None

    def _expected_protective_stop_cancellation(
        self,
        row: dict[str, Any],
        *,
        order_id: int | None = None,
    ) -> bool:
        """Prove that the current flat-position stop is being retired by the bot."""
        if safe_int(row.get("current_position_quantity"), 0) != 0:
            return False
        current_order_id = safe_int(row.get("protective_stop_order_id"), -1)
        cancel_order_id = safe_int(row.get("protective_stop_cancel_order_id"), -1)
        if current_order_id < 0 or cancel_order_id != current_order_id:
            return False
        if order_id is not None and safe_int(order_id, -1) != current_order_id:
            return False
        if str(row.get("protective_stop_cancel_source", "") or "") != "BOT":
            return False
        if not str(row.get("protective_stop_cancel_reason", "") or ""):
            return False
        return self._normalized_status(row.get("protective_stop_status")) in {
            "STOPCANCELPENDING",
            "STOPCANCELLED",
            "STOPCANCELFAILED",
        }

    def _protective_stop_cancel_deadline_expired(
        self,
        row: dict[str, Any],
        now: datetime,
    ) -> bool:
        deadline = pd.to_datetime(
            row.get("protective_stop_cancel_deadline"), errors="coerce"
        )
        if pd.isna(deadline):
            return True
        if deadline.tzinfo is None:
            deadline = deadline.tz_localize(EASTERN)
        else:
            deadline = deadline.tz_convert(EASTERN)
        observed = pd.Timestamp(now)
        if observed.tzinfo is None:
            observed = observed.tz_localize(EASTERN)
        else:
            observed = observed.tz_convert(EASTERN)
        return observed >= deadline

    def _log_protective_stop_cancel_wait(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        now: datetime,
        *,
        broker_status: str,
    ) -> None:
        """Record one noncritical wait event for each cancel attempt."""
        wait_key = "|".join(
            (
                str(row.get("protective_stop_cancel_order_id") or ""),
                str(row.get("protective_stop_cancel_retry_count") or 0),
                self._normalized_status(broker_status),
            )
        )
        if row.get("protective_stop_cancel_wait_event_key") == wait_key:
            return
        row["protective_stop_cancel_wait_event_key"] = wait_key
        message = (
            "position=0; stop_state=STOP_CANCEL_PENDING; "
            f"broker_status={broker_status or 'UNKNOWN'}; "
            "action=WAIT_FOR_CANCEL_CONFIRMATION"
        )
        self.logger.info("POSITION/STOP RECONCILIATION: %s", message)
        self._event(
            state,
            now,
            row["trade_id"],
            row["symbol"],
            "POSITION_STOP_RECONCILIATION",
            row.get("protective_stop_cancel_order_id"),
            row.get("protective_stop_quantity"),
            row.get("current_active_stop_price"),
            "WAIT_FOR_CANCEL_CONFIRMATION",
            message,
            order_role="PROTECTIVE_STOP",
            cancel_source="BOT",
            cancel_reason=row.get("protective_stop_cancel_reason"),
        )

    def _mark_protective_stop_cancel_pending(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        now: datetime,
        *,
        broker_status: str = "PendingCancel",
    ) -> None:
        """Persist IBKR's acknowledgement that intentional retirement is pending."""
        if row.get("protective_stop_status") == "STOP_CANCELLED":
            return
        row.update(
            {
                "protective_stop_status": "STOP_CANCEL_PENDING",
                "protective_stop_broker_status": broker_status or "PendingCancel",
                "broker_protection_active": False,
                "protective_stop_reconciliation_required": False,
            }
        )
        pending_key = "|".join(
            (
                str(row.get("protective_stop_cancel_order_id") or ""),
                self._normalized_status(broker_status),
            )
        )
        if row.get("protective_stop_cancel_pending_event_key") != pending_key:
            row["protective_stop_cancel_pending_event_key"] = pending_key
            self.logger.info(
                "PROTECTIVE STOP CANCEL PENDING: order_id=%s; broker_status=%s",
                row.get("protective_stop_cancel_order_id"),
                broker_status,
            )
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "PROTECTIVE_STOP_CANCEL_PENDING",
                row.get("protective_stop_cancel_order_id"),
                row.get("protective_stop_quantity"),
                row.get("current_active_stop_price"),
                "STOP_CANCEL_PENDING",
                "IBKR reports that intentional protective-stop cancellation is pending.",
                order_role="PROTECTIVE_STOP",
                cancel_source="BOT",
                cancel_reason=row.get("protective_stop_cancel_reason"),
            )
        self._log_protective_stop_cancel_wait(
            state,
            row,
            now,
            broker_status=broker_status,
        )

    def _complete_protective_stop_cancellation(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        now: datetime,
        *,
        broker_status: str = "Cancelled",
        acknowledgement_source: str,
    ) -> None:
        """Retire an intentionally cancelled stop without creating a rejection."""
        if not self._expected_protective_stop_cancellation(row):
            return
        already_terminal = row.get("protective_stop_status") == "STOP_CANCELLED"
        row.update(
            {
                "protective_stop_status": "STOP_CANCELLED",
                "protective_stop_broker_status": broker_status or "Cancelled",
                "protective_stop_quantity": 0,
                "protective_stop_remaining_expected_quantity": 0,
                "broker_protection_active": False,
                "protective_stop_full_coverage": False,
                "protective_stop_reconciliation_pending": False,
                "protective_stop_reconciliation_required": False,
                "protective_stop_cancelled_at": (
                    row.get("protective_stop_cancelled_at") or now.isoformat()
                ),
                "protective_stop_cancel_ack_source": acknowledgement_source,
            }
        )
        row.pop("_pending_bot_cancel_reason", None)
        self._clear_protective_stop_correction(row)
        if row.get("management_invalid_reason") == "ORPHAN_STOP_CANCEL_FAILURE":
            row["management_valid"] = True
            row["management_invalid_reason"] = ""
            row["execution_quality_status"] = "EXECUTION_VALID"
        terminal_key = str(row.get("protective_stop_cancel_order_id") or "")
        if (
            not already_terminal
            or row.get("protective_stop_cancelled_event_key") != terminal_key
        ):
            row["protective_stop_cancelled_event_key"] = terminal_key
            self.logger.info(
                "PROTECTIVE STOP CANCELLED: order_id=%s; position_quantity=0; "
                "cancel_reason=%s; terminal_state=true",
                row.get("protective_stop_cancel_order_id"),
                row.get("protective_stop_cancel_reason"),
            )
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "PROTECTIVE_STOP_CANCELLED",
                row.get("protective_stop_cancel_order_id"),
                0,
                row.get("current_active_stop_price"),
                "STOP_CANCELLED",
                "Intentional protective-stop retirement was confirmed.",
                order_role="PROTECTIVE_STOP",
                cancel_source="BOT",
                cancel_reason=row.get("protective_stop_cancel_reason"),
            )

    def _request_protective_stop_cancellation(
        self,
        ib: Any,
        state: dict[str, Any],
        row: dict[str, Any],
        trade: Any,
        now: datetime,
        *,
        reason: str,
        retry: bool = False,
    ) -> bool:
        """Request one bounded, order-specific cancellation for a flat position."""
        if safe_int(row.get("current_position_quantity"), 0) != 0:
            return False
        if self._protective_stop_terminal(row, trade):
            self._refresh_protective_stop_fill_lifecycle(state, row, trade, now)
            return True
        order_id = self._order_id(trade)
        broker_status = self._trade_status(trade)
        normalized_status = self._normalized_status(broker_status)
        if normalized_status in PROTECTIVE_STOP_CANCELLED_BROKER_STATUSES:
            if not self._expected_protective_stop_cancellation(row, order_id=order_id):
                row.update(
                    {
                        "protective_stop_cancel_order_id": order_id,
                        "protective_stop_cancel_reason": reason,
                        "protective_stop_cancel_source": "BOT",
                        "protective_stop_status": "STOP_CANCEL_PENDING",
                    }
                )
            self._complete_protective_stop_cancellation(
                state,
                row,
                now,
                broker_status=broker_status,
                acknowledgement_source="BROKER_STATE",
            )
            return True
        if (
            self._expected_protective_stop_cancellation(row, order_id=order_id)
            and not retry
            and not self._protective_stop_cancel_deadline_expired(row, now)
        ):
            self._log_protective_stop_cancel_wait(
                state,
                row,
                now,
                broker_status=broker_status,
            )
            return True
        max_attempts = 1 + max(
            0, int(self.config.futures_orb_protective_stop_max_retries)
        )
        attempts = safe_int(row.get("protective_stop_cancel_retry_count"), 0)
        if attempts >= max_attempts:
            failure_key = f"{order_id}|{attempts}|CANCEL_RETRY_EXHAUSTED"
            if row.get("protective_stop_cancel_failure_event_key") != failure_key:
                row["protective_stop_cancel_failure_event_key"] = failure_key
                row["protective_stop_status"] = "STOP_CANCEL_FAILED"
                row["protective_stop_reconciliation_required"] = True
                self._mark_management_invalid(row, "ORPHAN_STOP_CANCEL_FAILURE")
                self._event(
                    state,
                    now,
                    row["trade_id"],
                    row["symbol"],
                    "CRITICAL_ORPHAN_STOP_CANCEL_FAILURE",
                    order_id,
                    row.get("protective_stop_quantity"),
                    row.get("current_active_stop_price"),
                    "CRITICAL",
                    "Protective stop remained active after bounded cancellation retries.",
                    order_role="PROTECTIVE_STOP",
                    cancel_source="BOT",
                    cancel_reason=row.get("protective_stop_cancel_reason") or reason,
                )
            return False
        attempts += 1
        timeout = max(
            0.0,
            float(
                self.config.futures_orb_protective_stop_cancel_ack_timeout_seconds
            ),
        )
        row.update(
            {
                "protective_stop_cancel_order_id": order_id,
                "protective_stop_cancel_reason": (
                    row.get("protective_stop_cancel_reason") or reason
                ),
                "protective_stop_cancel_source": "BOT",
                "protective_stop_cancel_requested_at": (
                    row.get("protective_stop_cancel_requested_at") or now.isoformat()
                ),
                "protective_stop_cancel_deadline": (
                    now + timedelta(seconds=timeout)
                ).isoformat(),
                "protective_stop_cancel_retry_count": attempts,
                "protective_stop_status": "STOP_CANCEL_PENDING",
                "protective_stop_broker_status": broker_status,
                "broker_protection_active": False,
                "protective_stop_reconciliation_required": False,
                "_pending_bot_cancel_reason": reason,
            }
        )
        request_key = f"{order_id}|{attempts}"
        if row.get("protective_stop_cancel_request_event_key") != request_key:
            row["protective_stop_cancel_request_event_key"] = request_key
            self.logger.info(
                "PROTECTIVE STOP CANCEL REQUESTED: order_id=%s; "
                "position_quantity=0; cancel_reason=%s; cancel_source=BOT; attempt=%s",
                order_id,
                reason,
                attempts,
            )
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "PROTECTIVE_STOP_CANCEL_REQUESTED",
                order_id,
                row.get("protective_stop_quantity"),
                row.get("current_active_stop_price"),
                "STOP_CANCEL_PENDING",
                "Bot requested intentional cancellation of a flat-position stop.",
                order_role="PROTECTIVE_STOP",
                cancel_source="BOT",
                cancel_reason=reason,
            )
        try:
            ib.cancelOrder(trade.order)
        except Exception as exc:
            row["protective_stop_reconciliation_required"] = True
            self.logger.warning("Could not cancel PROTECTIVE_STOP order: %s", exc)
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "CANCEL_REQUEST_FAILED",
                order_id,
                row.get("protective_stop_quantity"),
                row.get("current_active_stop_price"),
                "ERROR",
                str(exc),
                order_role="PROTECTIVE_STOP",
                error_message=str(exc),
                cancel_source="BOT",
                cancel_reason=reason,
            )
            return False
        return True

    @staticmethod
    def _working_protective_stop_quantity(
        trade: Any, *, execution_filled: int = 0,
    ) -> int:
        """Return the broker quantity still working after any partial stop fill."""
        order = getattr(trade, "order", None)
        order_status = getattr(trade, "orderStatus", None)
        total = safe_int(getattr(order, "totalQuantity", None), 0)
        filled = safe_int(getattr(order_status, "filled", None), 0)
        remaining = safe_int(
            getattr(order_status, "remaining", None),
            max(0, total - filled),
        )
        return max(0, total - max(filled, execution_filled)) if total > 0 else remaining

    def _find_active_protective_trade(self, row: dict[str, Any]) -> Any | None:
        if row.get("protective_stop_status") in {
            "STOP_REJECTED",
            "STOP_CANCELLED",
            "STOP_ACK_TIMEOUT",
            "STOP_FILLED",
        }:
            return None
        order_id = row.get("protective_stop_order_id")
        broker_ref = str(row.get("broker_stop_ref") or "")
        for trade in self._broker_open_trades:
            trade_order = getattr(trade, "order", None)
            same_id = (
                order_id not in (None, "")
                and self._order_id(trade) == safe_int(order_id, -1)
            )
            same_ref = broker_ref and str(
                getattr(trade_order, "orderRef", "") or ""
            ) == broker_ref
            if not (same_id or same_ref):
                continue
            if (
                self._normalized_status(self._trade_status(trade))
                in PROTECTIVE_STOP_ACTIVE_BROKER_STATUSES
            ):
                return trade
        return None

    def _is_current_protective_trade(
        self,
        row: dict[str, Any],
        trade: Any,
    ) -> bool:
        """Return whether a callback belongs to the latest protective order."""
        current_order_id = row.get("protective_stop_order_id")
        if current_order_id not in (None, ""):
            return self._order_id(trade) == safe_int(current_order_id, -1)
        current_ref = str(row.get("broker_stop_ref", "") or "")
        trade_ref = str(
            getattr(getattr(trade, "order", None), "orderRef", "") or ""
        )
        return bool(current_ref and trade_ref == current_ref)

    def _emergency_cap_protective_stop(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        trade: Any,
        now: datetime,
        *,
        reason: str,
    ) -> bool:
        """Synchronously request a smaller stop when a callback exposes overcoverage."""
        actual_quantity = max(0, safe_int(row.get("current_position_quantity"), 0))
        working_quantity = self._working_protective_stop_quantity(
            trade, execution_filled=self._protective_stop_fill_total(row)
        )
        if self._protective_stop_terminal(row, trade):
            self._refresh_protective_stop_fill_lifecycle(state, row, trade, now)
            return True
        if working_quantity <= actual_quantity:
            return True
        if self._should_defer_protective_stop_correction(row, trade, now):
            return True
        if actual_quantity <= 0:
            ib = self._event_bound_ib
            if ib is None:
                row["protective_stop_reconciliation_required"] = True
                return False
            return self._request_protective_stop_cancellation(
                ib,
                state,
                row,
                trade,
                now,
                reason=f"{reason}_POSITION_FLAT",
            )
        correction_signature = "|".join(
            (
                str(self._order_id(trade)),
                "CANCEL" if actual_quantity <= 0 else "RESIZE",
                str(actual_quantity),
                str(getattr(getattr(trade, "order", None), "auxPrice", "")),
                reason,
                self._normalized_status(self._trade_status(trade)),
            )
        )
        if not self._claim_protective_stop_correction(
            row,
            correction_signature,
            now,
        ):
            return True
        message = (
            f"symbol={row.get('symbol')}; actual_position_quantity={actual_quantity}; "
            f"active_stop_quantity={working_quantity}; desired_stop_quantity="
            f"{actual_quantity}; reason={reason}; "
            "action=CRITICAL_OVERCOVERAGE_CORRECTION"
        )
        self.logger.critical("POSITION/STOP RECONCILIATION: %s", message)
        if self._normalized_status(self._trade_status(trade)) in PROTECTIVE_STOP_ACTIVE_BROKER_STATUSES:
            self._flag_execution_anomaly(
                state, row, now, "PROTECTIVE_STOP_OVERCOVERAGE", message
            )
        self._event(
            state,
            now,
            row["trade_id"],
            row["symbol"],
            "CRITICAL_POSITION_STOP_MISMATCH",
            self._order_id(trade),
            working_quantity,
            getattr(getattr(trade, "order", None), "auxPrice", None),
            "CORRECTING",
            message,
            order_role="PROTECTIVE_STOP",
        )
        ib = self._event_bound_ib
        if ib is None:
            row["protective_stop_reconciliation_required"] = True
            return False
        generation = safe_int(row.get("protective_stop_generation"), 0) + 1
        stop_price = self._number(
            getattr(getattr(trade, "order", None), "auxPrice", None)
        )
        stop_action = str(
            getattr(getattr(trade, "order", None), "action", "") or ""
        )
        row.update(
            {
                "protective_stop_generation": generation,
                "_protective_stop_pending_generation": generation,
                "_protective_stop_pending_order_id": self._order_id(trade),
                "_protective_stop_pending_expected_quantity": actual_quantity,
                "_protective_stop_pending_expected_price": stop_price,
                "_protective_stop_pending_signature": (
                    self._protective_stop_signature(
                        stop_action,
                        actual_quantity,
                        stop_price,
                    )
                    if stop_price is not None
                    else ""
                ),
                "_protective_stop_pending_allows_undercoverage": False,
                "protective_stop_status": "STOP_REPLACE_PENDING",
                "protective_stop_reconciliation_required": False,
            }
        )
        order = copy(trade.order)
        # The requested total must include any quantity this stop already
        # filled; the hard cap applies to the still-working remainder.
        order.totalQuantity = max(
            self._filled_quantity(trade), self._protective_stop_fill_total(row)
        ) + actual_quantity
        order.tif = "DAY"
        order.outsideRth = False
        try:
            corrected_trade = ib.placeOrder(trade.contract, order)
        except Exception:
            self.logger.exception("Emergency protective-stop resize failed.")
            row["protective_stop_reconciliation_required"] = True
            return False
        self._remember_broker_trade(corrected_trade)
        return True

    def _remember_broker_trade(self, trade: Any) -> None:
        order_id = self._order_id(trade)
        self._broker_open_trades = [
            existing
            for existing in self._broker_open_trades
            if existing is trade or self._order_id(existing) != order_id
        ]
        if trade not in self._broker_open_trades:
            self._broker_open_trades.append(trade)

    def _pending_broker_exit_quantity(self, row: dict[str, Any]) -> int:
        """Return active exit quantity that can still reduce this position."""
        exit_refs = {
            str(value)
            for value in (row.get("broker_exit_refs", {}) or {}).values()
            if str(value or "")
        }
        pending = 0
        for trade in self._broker_open_trades:
            order = getattr(trade, "order", None)
            if str(getattr(order, "orderRef", "") or "") not in exit_refs:
                continue
            if self._trade_done(trade):
                continue
            total = safe_int(getattr(order, "totalQuantity", None), 0)
            filled = self._filled_quantity(trade)
            remaining = safe_int(
                getattr(getattr(trade, "orderStatus", None), "remaining", None),
                max(0, total - filled),
            )
            pending += max(0, remaining)
        return pending

    def _entry_order_unsettled(self, row: dict[str, Any]) -> bool:
        status = self._normalized_status(row.get("entry_status"))
        return bool(
            row.get("entry_order_id") and status
            and status not in TERMINAL_ORDER_STATUSES | {"FILLED"}
        )

    def _cancel_entry_during_stop_fill(
        self, state: dict[str, Any], row: dict[str, Any], now: datetime,
    ) -> None:
        if not self._entry_order_unsettled(row) or self._event_bound_ib is None:
            return
        entry = next(
            (item for item in self._broker_open_trades
             if self._order_id(item) == row.get("entry_order_id")),
            None,
        )
        if entry is not None:
            self._cancel_broker_order(
                self._event_bound_ib, state, row, entry, order_role="ENTRY",
                reason="STOP_FILL_DURING_ENTRY", now=now,
            )

    def _update_entry_exposure(self, row: dict[str, Any], trade: Any) -> None:
        """Only the incremental entry execution increases position exposure."""
        prior = safe_int(row.get("entry_filled_quantity"), 0)
        self._capture_trade_execution_fills(row, trade, order_role="ENTRY")
        self._recompute_execution_accounting(row)
        filled = max(prior, self._filled_quantity(trade), safe_int(row.get("entry_filled_quantity"), 0))
        row["entry_filled_quantity"] = filled
        if filled <= prior:
            return
        current = self._remaining_position_from_execution_ledger(row)
        if current is None:
            return
        if prior > 0:
            current = min(
                current, safe_int(row.get("current_position_quantity"), 0) + filled - prior,
            )
        row["current_position_quantity"] = current
        row["post_fill_risk_check_completed"] = False
        if current > 0:
            row["risk_released"] = False
            row["status"] = row["execution_status"] = "ACTIVE"
            row["protective_stop_full_coverage"] = (
                safe_int(row.get("protective_stop_quantity"), 0) == current
                and bool(row.get("broker_protection_active"))
            )
            if not row["protective_stop_full_coverage"]:
                row["broker_protection_active"] = False
        self._initialize_actual_management(row)

    async def _manage_existing(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        qualified_contracts: dict[str, Any],
        bars_by_signal_id: dict[str, pd.DataFrame],
        now: datetime,
    ) -> None:
        for row in list(state.get("trades", {}).values()):
            if row.get("_position_identity_unconfirmed") or row.get("_position_snapshot_conflict"):
                continue
            if row.get("status") not in {"ACTIVE", "ENTRY_SUBMITTED"}:
                continue
            quantity = safe_int(row.get("current_position_quantity"), 0)
            if quantity <= 0:
                continue
            contract = self._management_contract(row, qualified_contracts)
            if contract is None:
                continue
            if self._pending_broker_exit_quantity(row) or row.get("_pending_exit_ref"):
                continue
            if (
                not self._entry_order_unsettled(row)
                and now.time() >= time.fromisoformat(self.config.futures_orb_force_close_time_et)
            ):
                await self._force_eod_exit(data_manager, state, row, contract, now)
                continue
            active_stop = self._find_active_protective_trade(row)
            stop_covers_position = False
            if active_stop is not None:
                lifecycle = self._refresh_protective_stop_fill_lifecycle(
                    state,
                    row,
                    active_stop,
                    now,
                )
                if (
                    lifecycle == "STOP_FILLING"
                    and self._should_defer_protective_stop_correction(
                        row,
                        active_stop,
                        now,
                    )
                ):
                    continue
                active_stop_quantity = self._working_protective_stop_quantity(
                    active_stop, execution_filled=self._protective_stop_fill_total(row)
                )
                stop_covers_position = active_stop_quantity == quantity
                row.update(
                    {
                        "protective_stop_status": (
                            row.get("protective_stop_status")
                            if lifecycle == "STOP_FILLING"
                            else (
                                "STOP_ACTIVE"
                                if stop_covers_position
                                else "STOP_COVERAGE_MISMATCH"
                            )
                        ),
                        "protective_stop_broker_status": self._trade_status(
                            active_stop
                        ),
                        "broker_protection_active": stop_covers_position,
                        "protective_stop_quantity": active_stop_quantity,
                        "current_active_stop_price": self._number(
                            getattr(active_stop.order, "auxPrice", None)
                        ),
                    }
                )
            if active_stop is None or not stop_covers_position:
                row["broker_protection_active"] = False
                stop_price = self._number(
                    (
                        getattr(active_stop.order, "auxPrice", None)
                        if active_stop is not None
                        else None
                    )
                    or row.get("runner_current_stop")
                    or row.get("initial_stop_price")
                )
                if stop_price is None:
                    self._event(
                        state, now, row["trade_id"], row["symbol"],
                        "PROTECTIVE_STOP_RECOVERY_BLOCKED", None, quantity, None,
                        "BLOCKED", "No reliable stop price was available.",
                    )
                    continue
                protected = await self._ensure_protective_stop(
                    data_manager,
                    state,
                    row,
                    contract,
                    self.config.expected_ibkr_paper_account,
                    quantity,
                    stop_price,
                    now,
                )
                if not protected:
                    continue
            if self._entry_order_unsettled(row):
                continue
            if row.get("entry_order_id") and not row.get("post_fill_risk_check_completed"):
                await self._enforce_post_fill_risk_compliance(
                    data_manager, state, row, contract,
                    self.config.expected_ibkr_paper_account, now,
                )
                if not row.get("post_fill_risk_check_completed") or not row.get("broker_protection_active"):
                    continue
            bars = bars_by_signal_id.get(row.get("signal_id", ""), pd.DataFrame())
            selected = self._contract_object(qualified_contracts.get(row.get("symbol")))
            if selected is not contract:
                # Never trail an old contract using the new contract's prices.
                bars = pd.DataFrame()
            await self._manage_trade_bars(
                data_manager, state, row, contract, bars, now
            )

    async def _manage_trade_bars(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        row: dict[str, Any],
        contract: Any,
        bars: pd.DataFrame,
        now: datetime,
    ) -> None:
        if bars is None or bars.empty:
            if now.time() >= time.fromisoformat(self.config.futures_orb_force_close_time_et):
                await self._force_eod_exit(data_manager, state, row, contract, now)
            return
        prepared = bars.copy()
        prepared["date"] = pd.to_datetime(prepared["date"], errors="coerce")
        if prepared["date"].dt.tz is None:
            prepared["date"] = prepared["date"].dt.tz_localize(EASTERN)
        else:
            prepared["date"] = prepared["date"].dt.tz_convert(EASTERN)
        for column in ("open", "high", "low", "close"):
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        prepared = prepared.dropna(subset=["date", "open", "high", "low", "close"])
        prepared = add_average_true_range(
            prepared.sort_values("date").reset_index(drop=True),
            int(self.config.futures_orb_atr_period),
        )
        entry_time = pd.to_datetime(
            row.get("entry_last_fill_time") or row.get("entry_submit_time"),
            errors="coerce",
        )
        if not pd.isna(entry_time):
            if entry_time.tzinfo is None:
                entry_time = entry_time.tz_localize(EASTERN)
            else:
                entry_time = entry_time.tz_convert(EASTERN)
            prepared = prepared[prepared["date"] > entry_time]
        bar_minutes = self._bar_minutes(
            self.config.futures_orb_runner_management_bar_size
        )
        prepared = prepared[
            (prepared["date"] + pd.Timedelta(minutes=bar_minutes))
            <= pd.Timestamp(now)
        ]
        last_managed = pd.to_datetime(row.get("last_management_bar_time"), errors="coerce")
        if not pd.isna(last_managed):
            if last_managed.tzinfo is None:
                last_managed = last_managed.tz_localize(EASTERN)
            prepared = prepared[prepared["date"] > last_managed]

        for _, bar in prepared.iterrows():
            if safe_int(row.get("current_position_quantity"), 0) <= 0:
                break
            phase = row.get("management_phase", "BEFORE_1_5R")
            if phase == "BEFORE_1_5R" and self._touches_target(row, bar, row.get("target_1_5R_price")):
                quantity = safe_int(row.get("target_1_5R_quantity"), 0)
                filled = await self._submit_exit(
                    data_manager, state, row, contract, quantity, "TARGET_1_5R", now
                )
                if filled > 0:
                    row["remaining_target_1_5R_quantity"] = max(
                        0,
                        safe_int(row.get("remaining_target_1_5R_quantity"), quantity)
                        - filled,
                    )
                if filled > 0 and safe_int(row.get("current_position_quantity"), 0) > 0:
                    row["management_phase"] = "AFTER_1_5R"
                    row["risk_released"] = True
                    row["active_risk_dollars"] = 0.0
                    await self._ensure_protective_stop(
                        data_manager,
                        state,
                        row,
                        contract,
                        self.config.expected_ibkr_paper_account,
                        safe_int(row.get("current_position_quantity"), 0),
                        float(row["entry_average_fill_price"]),
                        now,
                        request_reason="BREAKEVEN_AFTER_1_5R",
                    )
            elif phase == "AFTER_1_5R" and self._touches_target(row, bar, row.get("target_2R_price")):
                quantity = min(
                    safe_int(row.get("target_2R_quantity"), 0),
                    safe_int(row.get("current_position_quantity"), 0),
                )
                filled = await self._submit_exit(
                    data_manager, state, row, contract, quantity, "TARGET_2R", now
                )
                if filled > 0:
                    row["remaining_target_2R_quantity"] = max(
                        0,
                        safe_int(row.get("remaining_target_2R_quantity"), quantity)
                        - filled,
                    )
                if filled > 0 and safe_int(row.get("current_position_quantity"), 0) > 0:
                    row["management_phase"] = "AFTER_2R"
                    entry = float(row["entry_average_fill_price"])
                    risk_points = float(row["actual_risk_points"])
                    locked = entry + risk_points * 1.5 if row["direction"] == "LONG" else entry - risk_points * 1.5
                    row["runner_current_stop"] = locked
                    row["runner_trail_method"] = "ATR"
                    await self._ensure_protective_stop(
                        data_manager,
                        state,
                        row,
                        contract,
                        self.config.expected_ibkr_paper_account,
                        safe_int(row.get("current_position_quantity"), 0),
                        locked,
                        now,
                    )
            elif phase == "AFTER_2R":
                atr = self._number(bar.get("atr"))
                if atr is not None and atr > 0:
                    entry = float(row["entry_average_fill_price"])
                    risk_points = float(row["actual_risk_points"])
                    minimum = entry + risk_points * 1.5 if row["direction"] == "LONG" else entry - risk_points * 1.5
                    previous = float(row["runner_current_stop"])
                    _candidate, tightened = ratchet_atr_trailing_stop(
                        direction=row["direction"],
                        previous_stop=previous,
                        minimum_protection_stop=minimum,
                        completed_bar_close=float(bar["close"]),
                        atr=atr,
                        atr_multiplier=float(self.config.futures_orb_runner_atr_multiplier),
                    )
                    if abs(tightened - previous) > 1e-9:
                        row["runner_stop_updates"] = safe_int(
                            row.get("runner_stop_updates"), 0
                        ) + 1
                        await self._ensure_protective_stop(
                            data_manager,
                            state,
                            row,
                            contract,
                            self.config.expected_ibkr_paper_account,
                            safe_int(row.get("current_position_quantity"), 0),
                            tightened,
                            now,
                        )
            row["last_management_bar_time"] = pd.Timestamp(bar["date"]).isoformat()

        if now.time() >= time.fromisoformat(self.config.futures_orb_force_close_time_et):
            await self._force_eod_exit(data_manager, state, row, contract, now)

    async def _synchronize_protective_stop(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        row: dict[str, Any],
        contract: Any,
        now: datetime,
        *,
        reason: str,
        desired_quantity: int | None = None,
        allow_temporary_undercoverage: bool = False,
    ) -> bool:
        """Make the working stop safe first, then restore exact steady coverage."""
        actual_quantity = max(0, safe_int(row.get("current_position_quantity"), 0))
        desired = (
            actual_quantity
            if desired_quantity is None
            else max(0, min(int(desired_quantity), actual_quantity))
        )
        active_trade = self._find_active_protective_trade(row)
        active_quantity = (
            self._working_protective_stop_quantity(
                active_trade, execution_filled=self._protective_stop_fill_total(row)
            )
            if active_trade is not None
            else (
                safe_int(row.get("protective_stop_quantity"), 0)
                if row.get("broker_protection_active")
                else 0
            )
        )
        if active_trade is not None or self._protective_stop_fill_total(row) > 0:
            lifecycle = self._refresh_protective_stop_fill_lifecycle(
                state,
                row,
                active_trade,
                now,
            )
            if lifecycle == "STOP_FILLED":
                if actual_quantity <= 0:
                    return True
                # A terminal old stop cannot protect a residual position. The
                # normal missing-protection path must create a fresh order.
                active_trade = None
                active_quantity = 0
            if self._should_defer_protective_stop_correction(
                row,
                active_trade,
                now,
            ):
                return True
            if (
                row.get("protective_stop_status") == "STOP_FILLING"
                and actual_quantity <= 0
                and active_trade is None
            ):
                row.update(
                    {
                        "protective_stop_status": (
                            "STOP_FILL_RECONCILIATION_UNCONFIRMED"
                        ),
                        "protective_stop_reconciliation_pending": False,
                        "protective_stop_reconciliation_required": True,
                    }
                )
                timeout_key = (
                    f"{row.get('protective_stop_order_id')}|"
                    f"{row.get('protective_stop_cumulative_filled_quantity')}|"
                    f"{row.get('protective_stop_remaining_expected_quantity')}"
                )
                if row.get("protective_stop_fill_timeout_event_key") != timeout_key:
                    row["protective_stop_fill_timeout_event_key"] = timeout_key
                    self._event(
                        state,
                        now,
                        row["trade_id"],
                        row["symbol"],
                        "PROTECTIVE_STOP_FILL_RECONCILIATION_TIMEOUT",
                        row.get("protective_stop_order_id"),
                        row.get("protective_stop_remaining_expected_quantity"),
                        row.get("current_active_stop_price"),
                        "UNCONFIRMED",
                        (
                            "Position is flat, but neither the complete execution "
                            "ledger nor a broker Filled status was available after "
                            "the bounded stop-fill reconciliation window."
                        ),
                        order_role="PROTECTIVE_STOP",
                    )
                return False
        if actual_quantity <= 0:
            current_trade = self._find_current_protective_trade(row)
            if self._expected_protective_stop_cancellation(row):
                broker_status = (
                    self._trade_status(current_trade)
                    if current_trade is not None
                    else str(row.get("protective_stop_broker_status") or "")
                )
                normalized_status = self._normalized_status(broker_status)
                if normalized_status in PROTECTIVE_STOP_CANCELLED_BROKER_STATUSES:
                    self._complete_protective_stop_cancellation(
                        state,
                        row,
                        now,
                        broker_status=broker_status,
                        acknowledgement_source="BROKER_RECONCILIATION",
                    )
                elif normalized_status in PROTECTIVE_STOP_CANCEL_PENDING_BROKER_STATUSES:
                    self._mark_protective_stop_cancel_pending(
                        state,
                        row,
                        now,
                        broker_status=broker_status,
                    )
                elif (
                    current_trade is not None
                    and self._protective_stop_cancel_deadline_expired(row, now)
                ):
                    self._cancel_protective_stop(
                        data_manager,
                        state,
                        row,
                        now,
                        reason=str(
                            row.get("protective_stop_cancel_reason")
                            or f"{reason}_POSITION_FLAT"
                        ),
                    )
                else:
                    self._log_protective_stop_cancel_wait(
                        state,
                        row,
                        now,
                        broker_status=broker_status,
                    )
                return True
            if active_trade is not None or active_quantity > 0:
                self._cancel_protective_stop(
                    data_manager,
                    state,
                    row,
                    now,
                    reason=f"{reason}_POSITION_FLAT",
                )
            return True
        if desired <= 0:
            return False
        if (
            active_trade is not None
            and active_quantity == desired
            and active_quantity <= actual_quantity
        ):
            row["protective_stop_quantity"] = active_quantity
            row["broker_protection_active"] = True
            row["protective_stop_full_coverage"] = active_quantity == actual_quantity
            return True

        overcovered = active_quantity > actual_quantity
        action = (
            "CRITICAL_OVERCOVERAGE_CORRECTION"
            if overcovered
            else (
                "RESTORE_MISSING_PROTECTION"
                if active_quantity <= 0
                else "RESIZE_STOP"
            )
        )
        correction_signature = "|".join(
            (
                str(row.get("protective_stop_order_id") or ""),
                action,
                str(desired),
                str(row.get("current_active_stop_price") or ""),
                reason,
                str(actual_quantity),
                str(active_quantity),
                str(row.get("protective_stop_broker_status") or ""),
            )
        )
        if not self._claim_protective_stop_correction(
            row,
            correction_signature,
            now,
        ):
            return bool(row.get("broker_protection_active"))
        message = (
            f"symbol={row.get('symbol')}; actual_position_quantity={actual_quantity}; "
            f"active_stop_quantity={active_quantity}; desired_stop_quantity={desired}; "
            f"reason={reason}; action={action}"
        )
        log_method = self.logger.critical if overcovered else self.logger.info
        log_method("POSITION/STOP RECONCILIATION: %s", message)
        if overcovered and active_trade is not None and (
            row.get("protective_stop_status") != "STOP_FILLING"
            or self._protective_stop_external_exit_delta(row) > 0
        ):
            self._flag_execution_anomaly(
                state, row, now, "PROTECTIVE_STOP_OVERCOVERAGE", message
            )
        self._event(
            state,
            now,
            row["trade_id"],
            row["symbol"],
            (
                "CRITICAL_POSITION_STOP_MISMATCH"
                if overcovered
                else "POSITION_STOP_RECONCILIATION"
            ),
            row.get("protective_stop_order_id"),
            active_quantity,
            row.get("current_active_stop_price"),
            action,
            message,
            order_role="PROTECTIVE_STOP",
        )
        stop_price = self._number(
            row.get("current_active_stop_price")
            or row.get("runner_current_stop")
            or row.get("initial_broker_stop_price")
            or row.get("initial_stop_price")
        )
        if stop_price is None:
            return False
        return await self._ensure_protective_stop(
            data_manager,
            state,
            row,
            contract,
            self.config.expected_ibkr_paper_account,
            desired,
            stop_price,
            now,
            request_reason=reason,
            allow_temporary_undercoverage=allow_temporary_undercoverage,
        )

    async def _submit_exit(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        row: dict[str, Any],
        contract: Any,
        quantity: int,
        event_type: str,
        now: datetime,
    ) -> int:
        if (row.get("_pending_exit_ref") or self._pending_broker_exit_quantity(row)
                or row.get("_position_identity_unconfirmed") or row.get("_position_snapshot_conflict")):
            return 0
        if self._should_defer_protective_stop_correction(row, None, now):
            return 0
        quantity = min(quantity, safe_int(row.get("current_position_quantity"), 0))
        starting_position = safe_int(row.get("current_position_quantity"), 0)
        starting_stop_quantity = safe_int(row.get("protective_stop_quantity"), 0)
        event_key = f"{row['trade_id']}|{event_type}"
        if quantity <= 0 or event_key in set(row.setdefault("submitted_exit_keys", [])):
            return 0
        allowed, reason = self.gate.validate(
            strategy=STRATEGY_NAME,
            symbol=row["symbol"],
            connected_account=self.config.expected_ibkr_paper_account,
            trade_id=row["trade_id"],
            submitted_trade_ids=set(),
            new_entry=False,
        )
        if not allowed:
            self._event(state, now, row["trade_id"], row["symbol"], event_type, None, quantity, None, "BLOCKED", reason)
            return 0
        transition_reason = (
            "POST_FILL_RISK_REDUCTION"
            if event_type.startswith("POST_FILL_RISK")
            else (
                "TARGET_FILL"
                if event_type.startswith("TARGET_")
                else "PARTIAL_EXIT"
            )
        )
        if 0 < quantity < starting_position:
            desired_pre_exit_stop = starting_position - quantity
            transition_ready = await self._synchronize_protective_stop(
                data_manager,
                state,
                row,
                contract,
                now,
                reason=f"{transition_reason}_PRE_EXIT",
                desired_quantity=desired_pre_exit_stop,
                allow_temporary_undercoverage=True,
            )
            if not transition_ready:
                self.logger.critical(
                    "Exit blocked because the protective stop could not be safely "
                    "pre-sized: symbol=%s role=%s position=%s exit=%s.",
                    row.get("symbol"),
                    event_type,
                    starting_position,
                    quantity,
                )
                return 0
            if (
                safe_int(row.get("current_position_quantity"), 0) != starting_position
                or safe_int(row.get("protective_stop_quantity"), 0) != desired_pre_exit_stop
                or not row.get("broker_protection_active")
            ):
                await self._synchronize_protective_stop(
                    data_manager, state, row, contract, now, reason="EXIT_POSITION_CHANGED",
                )
                return 0
            row["protective_stop_transition_active"] = True
            row["protective_stop_transition_reason"] = transition_reason
            transition_message = (
                f"starting_position={starting_position}; "
                f"starting_stop_quantity={starting_stop_quantity}; "
                f"requested_reduction={quantity}; actual_reduction_fill=0; "
                f"current_position={starting_position}; "
                f"current_stop_quantity={desired_pre_exit_stop}; "
                "transition_state=STOP_PRE_SIZED_EXIT_PENDING"
            )
            self.logger.info("RISK REDUCTION TRANSITION: %s", transition_message)
            self._event(
                state,
                now,
                row["trade_id"],
                row["symbol"],
                "EXIT_PROTECTION_TRANSITION",
                row.get("protective_stop_order_id"),
                quantity,
                row.get("current_active_stop_price"),
                "STOP_PRE_SIZED_EXIT_PENDING",
                transition_message,
                order_role=event_type,
            )
        row["submitted_exit_keys"].append(event_key)
        action = "SELL" if row["direction"] == "LONG" else "BUY"
        exit_ref = self._broker_ref(row, event_type)
        row.setdefault("broker_exit_refs", {})[event_type] = exit_ref
        row["_pending_exit_ref"] = exit_ref
        row["_pending_exit_quantity"] = quantity
        order = self._market_order(
            action,
            quantity,
            account=self.config.expected_ibkr_paper_account,
            order_ref=exit_ref,
            tif="DAY",
            outside_rth=False,
        )
        self._save_state_for_cycle(state, now)
        try:
            trade = data_manager.ib.placeOrder(contract, order)
        except Exception as exc:
            row["protective_stop_reconciliation_required"] = True
            self._event(
                state, now, row["trade_id"], row["symbol"],
                f"{event_type}_SUBMISSION_UNCERTAIN", None, quantity, None,
                "BLOCKED", str(exc),
            )
            self._save_state_for_cycle(state, now)
            # The broker may have accepted the order before the client saw the
            # exception. Reconcile positions and open orders before deciding
            # whether restoring the larger stop would be safe.
            await self.reconcile(
                data_manager,
                state,
                {str(row.get("symbol", "")).upper(): contract},
                self._next_event_timestamp(),
            )
            return 0
        self._attach_trade_events(trade, row, state, event_type)
        self._remember_broker_trade(trade)
        self._event_from_trade(
            state,
            now,
            row,
            trade,
            event_type=self._order_transition_event_type(trade),
            order_role=event_type,
            message="IBKR PAPER exit order submitted.",
        )
        await self._wait_until_done(trade)
        observed_filled = min(quantity, self._filled_quantity(trade))
        if observed_filled < quantity and not self._trade_done(trade):
            self._cancel_broker_order(
                data_manager.ib,
                state,
                row,
                trade,
                order_role=event_type,
                reason="PARTIAL_EXIT_REMAINDER_CANCELLED_BEFORE_RECONCILIATION",
                now=self._next_event_timestamp(),
            )
        self._capture_trade_execution_fills(
            row,
            trade,
            order_role=event_type,
        )
        if self._trade_done(trade):
            row.pop("_pending_exit_ref", None)
        filled = min(quantity, self._filled_quantity(trade))
        fill_price = self._weighted_execution_price_for_order(
            row,
            self._order_id(trade),
            event_type,
        ) or self._average_fill_price(trade)
        if filled <= 0 or fill_price is None:
            row["protective_stop_transition_active"] = False
            if row.get("_pending_exit_ref"):
                return 0
            await self._synchronize_protective_stop(
                data_manager,
                state,
                row,
                contract,
                now,
                reason=f"{transition_reason}_NO_CONFIRMED_FILL",
            )
            return 0
        ledger_remaining = self._remaining_position_from_execution_ledger(row)
        row["current_position_quantity"] = (
            min(ledger_remaining, safe_int(row.get("current_position_quantity"), starting_position))
            if ledger_remaining is not None
            else max(0, starting_position - filled)
        )
        self._recompute_execution_accounting(row)
        prefix = "target_1_5R" if event_type == "TARGET_1_5R" else "target_2R"
        if event_type in {"TARGET_1_5R", "TARGET_2R"}:
            row[f"{prefix}_order_id"] = self._order_id(trade)
            row[f"{prefix}_fill_price"] = fill_price
            row[f"{prefix}_fill_time"] = self._latest_fill_time(trade, now)
        if event_type.startswith("POST_FILL_RISK"):
            row["risk_reduction_order_id"] = self._order_id(trade)
            row["risk_reduction_exit_price"] = fill_price
        if row["current_position_quantity"] <= 0:
            closed_status = (
                "CLOSED_BY_TARGET"
                if event_type in {"TARGET_1_5R", "TARGET_2R"}
                else "CLOSED"
            )
            if self._entry_order_unsettled(row) or row.get("_pending_exit_ref"):
                closed_status = "ENTRY_SUBMITTED"
            row["status"] = row["execution_status"] = closed_status
            row["risk_released"] = True
            row["active_risk_dollars"] = 0.0
            self._cancel_protective_stop(
                data_manager,
                state,
                row,
                now,
                reason="POSITION_ALREADY_FLAT",
            )
        else:
            row["protective_stop_transition_active"] = False
            pending_exit = self._pending_broker_exit_quantity(row)
            await self._synchronize_protective_stop(
                data_manager,
                state,
                row,
                contract,
                now,
                reason=f"{transition_reason}_POST_FILL",
                desired_quantity=max(0, row["current_position_quantity"] - pending_exit),
                allow_temporary_undercoverage=pending_exit > 0,
            )
        transition_message = (
            f"starting_position={starting_position}; "
            f"starting_stop_quantity={starting_stop_quantity}; "
            f"requested_reduction={quantity}; actual_reduction_fill={filled}; "
            f"current_position={row.get('current_position_quantity')}; "
            f"current_stop_quantity={row.get('protective_stop_quantity')}; "
            "transition_state=POSITION_AND_STOP_RECONCILED"
        )
        self.logger.info("RISK REDUCTION TRANSITION: %s", transition_message)
        row["protective_stop_transition_active"] = False
        self._event(state, now, row["trade_id"], row["symbol"], event_type, self._order_id(trade), filled, fill_price, "FILLED", "Broker PAPER exit fill recorded.")
        return filled

    async def _force_eod_exit(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        row: dict[str, Any],
        contract: Any,
        now: datetime,
    ) -> None:
        quantity = safe_int(row.get("current_position_quantity"), 0)
        if (
            quantity <= 0 or row.get("forced_eod_exit")
            or row.get("_pending_exit_ref") or self._pending_broker_exit_quantity(row)
            or self._should_defer_protective_stop_correction(row, None, now)
        ):
            return
        self._cancel_protective_stop(
            data_manager,
            state,
            row,
            now,
            reason="EOD_FLATTEN_REPLACEMENT",
        )
        await self._submit_exit(
            data_manager, state, row, contract, quantity, "FORCED_EOD_EXIT", now
        )
        row["forced_eod_exit"] = row.get("current_position_quantity", 0) <= 0
        row["status"] = "CLOSED_EOD" if row.get("current_position_quantity", 0) <= 0 else row["status"]
        row["execution_status"] = row["status"]

    def _initialize_actual_management(self, row: dict[str, Any]) -> None:
        observed_quantity = safe_int(row.get("entry_filled_quantity"), 0)
        previous_original_quantity = safe_int(
            row.get("original_entry_filled_quantity"), 0
        )
        original_quantity = max(
            observed_quantity,
            previous_original_quantity,
        )
        entry = self._number(row.get("entry_average_fill_price"))
        stop = self._number(
            row.get("initial_broker_stop_price") or row.get("initial_stop_price")
        )
        point_value = self._number(row.get("point_value"))
        theoretical = self._number(row.get("theoretical_signal_price"))
        if original_quantity <= 0 or entry is None or stop is None or point_value is None:
            return
        risk_points = abs(entry - stop)
        initial_risk = original_quantity * risk_points * point_value
        row["entry_filled_quantity"] = original_quantity
        row["original_entry_filled_quantity"] = original_quantity
        row["original_entry_fill_price"] = entry
        row["original_contracts_requested"] = max(
            safe_int(row.get("original_contracts_requested"), 0),
            safe_int(row.get("contracts_requested"), 0),
        )
        row["initial_broker_stop_price"] = stop
        row["actual_risk_points"] = risk_points
        row["actual_initial_risk"] = initial_risk
        row["initial_actual_risk"] = initial_risk
        row["execution_actual_weighted_entry"] = entry
        row["execution_actual_filled_quantity"] = original_quantity
        if self._number(row.get("actual_filled_risk_before_resize")) is None:
            row["actual_filled_risk_before_resize"] = initial_risk
        row["execution_filled_risk_before_resize"] = self._number(
            row.get("actual_filled_risk_before_resize")
        )
        retained_quantity = safe_int(
            row.get("risk_compliant_retained_quantity"), 0
        )
        if retained_quantity <= 0 and not row.get("post_fill_risk_check_completed"):
            retained_quantity = (
                safe_int(row.get("current_position_quantity"), 0)
                if row.get("execution_fills_by_exec_id") else original_quantity
            )
        retained_risk = retained_quantity * risk_points * point_value
        row["actual_risk_per_contract"] = risk_points * point_value
        row["actual_retained_initial_risk"] = retained_risk
        row["execution_retained_quantity"] = retained_quantity
        row["execution_actual_retained_initial_risk"] = retained_risk
        if not row.get("risk_released"):
            current_quantity = safe_int(
                row.get("current_position_quantity"), retained_quantity
            )
            row["active_risk_dollars"] = (
                current_quantity * risk_points * point_value
            )
        row["entry_slippage_points"] = (
            (entry - theoretical) if row["direction"] == "LONG" else (theoretical - entry)
        ) if theoretical is not None else None
        row["entry_slippage_dollars"] = (
            row["entry_slippage_points"] * point_value * original_quantity
            if row["entry_slippage_points"] is not None
            else None
        )
        sign = 1 if row["direction"] == "LONG" else -1
        row["target_1_5R_price"] = entry + sign * risk_points * 1.5
        row["target_2R_price"] = entry + sign * risk_points * 2.0
        original_first, original_second, original_runner = (
            allocate_futures_orb_management_quantity(
                original_quantity,
                self.config.futures_orb_paper_small_size_contract_threshold,
            )
        )
        row["original_target_1_5R_quantity"] = original_first
        row["original_target_2R_quantity"] = original_second
        row["original_runner_quantity"] = original_runner
        if not row.get("management_phase"):
            row["management_phase"] = "BEFORE_1_5R"
        allocation_quantity = (
            retained_quantity
            if row.get("post_fill_risk_check_completed")
            else retained_quantity
        )
        allocation_changed = allocation_quantity != safe_int(
            row.get("management_allocation_quantity"), 0
        )
        self._set_current_management_allocation(
            row,
            allocation_quantity,
            reset_remaining=(
                allocation_changed
                and row.get("management_phase") in {None, "", "BEFORE_1_5R"}
            ),
        )
        if self._number(row.get("runner_current_stop")) is None:
            row["runner_current_stop"] = stop

    def _set_current_management_allocation(
        self,
        row: dict[str, Any],
        quantity: int,
        *,
        reset_remaining: bool,
    ) -> None:
        """Set mutable target quantities without changing original allocations."""
        first, second, runner = allocate_futures_orb_management_quantity(
            quantity,
            self.config.futures_orb_paper_small_size_contract_threshold,
        )
        row["management_allocation_quantity"] = max(0, int(quantity))
        row["target_1_5R_quantity"] = first
        row["target_2R_quantity"] = second
        row["runner_quantity"] = runner
        if reset_remaining or row.get("remaining_target_1_5R_quantity") is None:
            row["remaining_target_1_5R_quantity"] = first
        if reset_remaining or row.get("remaining_target_2R_quantity") is None:
            row["remaining_target_2R_quantity"] = second
        if reset_remaining or row.get("remaining_runner_quantity") is None:
            row["remaining_runner_quantity"] = runner

    def _execution_row(
        self,
        plan: dict[str, Any],
        trade_id: str,
        snapshot: IBKRAccountSnapshot,
        risk: DynamicRiskDecision,
        now: datetime,
        *,
        freshness: EntryFreshnessDecision | None = None,
        margin: MarginCheckResult | None = None,
    ) -> dict[str, Any]:
        row = {column: None for column in EXECUTED_TRADE_COLUMNS}
        simulation_entry = self._number(
            plan.get("simulation_planned_entry") or plan.get("entry_price")
        )
        simulation_stop = self._number(
            plan.get("simulation_stop")
            or plan.get("broker_stop_price")
            or plan.get("stop_price")
        )
        simulation_quantity = safe_int(
            plan.get("simulation_quantity") or plan.get("contracts"),
            risk.contracts,
        )
        simulation_risk_per_contract = self._number(
            plan.get("simulation_risk_per_contract")
            or plan.get("risk_dollars_per_contract")
        ) or risk.risk_dollars_per_contract
        simulation_initial_risk = self._number(
            plan.get("simulation_initial_risk")
            or plan.get("actual_risk_dollars")
        )
        if simulation_initial_risk is None:
            simulation_initial_risk = (
                simulation_risk_per_contract * simulation_quantity
            )
        simulation_pnl = self._number(plan.get("final_total_pnl_simulated"))
        simulation_r = (
            simulation_pnl / simulation_initial_risk
            if simulation_pnl is not None and simulation_initial_risk > 0
            else self._number(plan.get("trade_R"))
        )
        row.update(
            {
                "trade_id": trade_id,
                "date": now.date().isoformat(),
                "symbol": str(plan.get("symbol", "")).upper(),
                "local_symbol": plan.get("local_symbol"),
                "contract_month": plan.get("contract_month"),
                "orb_window": plan.get("orb_window_minutes"),
                "direction": str(plan.get("direction", "")).upper(),
                "signal_id": plan.get("signal_id"),
                "signal_time": plan.get("selected_signal_time_et"),
                "signal_bar_start_time": self._timestamp_text(
                    freshness.signal_bar_start if freshness else None
                ),
                "signal_confirmed_time": self._timestamp_text(
                    freshness.signal_confirmed_at if freshness else None
                ),
                "signal_detected_time": (
                    plan.get("signal_detected_time")
                    or plan.get("plan_created_time_et")
                    or now.isoformat()
                ),
                "execution_evaluated_time": now.isoformat(),
                "entry_delay_seconds": (
                    freshness.entry_delay_seconds if freshness else None
                ),
                "max_allowed_entry_delay_seconds": (
                    self.config.futures_orb_max_entry_delay_seconds
                ),
                "candidate_status": plan.get("candidate_status"),
                "candidate_source": plan.get("candidate_source"),
                "signal_row_identifier": plan.get("signal_row_identifier"),
                "selected_stop_model": plan.get("selected_stop_model"),
                "entry_raw": plan.get("entry_raw"),
                "entry_normalized": self._number(plan.get("entry_price")),
                "stop_raw": plan.get("stop_raw"),
                "stop_normalized": self._number(plan.get("stop_price")),
                "risk_distance": self._number(plan.get("risk_distance")),
                "validation_result": plan.get("validation_result"),
                "validation_reason": plan.get("validation_reason"),
                "retryable": plan.get("retryable"),
                "theoretical_signal_price": self._number(plan.get("entry_price")),
                "point_value": self._number(plan.get("point_value")),
                "account_net_liquidation_at_sizing": snapshot.net_liquidation,
                "risk_percent_per_trade": self.config.futures_orb_risk_percent_per_trade,
                "calculated_trade_risk_budget": risk.trade_risk_budget,
                "max_open_risk_percent": self.config.futures_orb_max_open_risk_percent,
                "calculated_max_open_risk_budget": risk.max_open_risk_budget,
                "available_funds_at_sizing": snapshot.available_funds,
                "buying_power_at_sizing": snapshot.buying_power,
                "init_margin_requirement_at_sizing": (
                    snapshot.init_margin_requirement
                ),
                "maintenance_margin_requirement_at_sizing": (
                    snapshot.maintenance_margin_requirement
                ),
                "account_value_timestamp": snapshot.timestamp.isoformat(),
                "account_refresh_time": snapshot.timestamp.isoformat(),
                "excess_liquidity_at_sizing": snapshot.excess_liquidity,
                "risk_dollars_per_contract": risk.risk_dollars_per_contract,
                "contracts_requested": risk.contracts,
                "original_contracts_requested": risk.contracts,
                "actual_initial_risk": risk.actual_initial_risk,
                "initial_actual_risk": risk.actual_initial_risk,
                "planned_initial_risk": risk.actual_initial_risk,
                "simulation_planned_entry": simulation_entry,
                "simulation_stop": simulation_stop,
                "simulation_quantity": simulation_quantity,
                "simulation_risk_per_contract": simulation_risk_per_contract,
                "simulation_initial_risk": simulation_initial_risk,
                "execution_planned_entry": self._number(plan.get("entry_price")),
                "execution_requested_quantity": risk.contracts,
                "margin_check_start_time": self._timestamp_text(
                    margin.started_at if margin else None
                ),
                "margin_check_end_time": self._timestamp_text(
                    margin.completed_at if margin else None
                ),
                "margin_check_status": margin.status if margin else None,
                "margin_check_message": margin.message if margin else None,
                "initial_margin_change": (
                    margin.initial_margin_change if margin else None
                ),
                "maintenance_margin_change": (
                    margin.maintenance_margin_change if margin else None
                ),
                "available_funds_after_estimate": (
                    margin.available_funds_after_estimate if margin else None
                ),
                "commission_estimate": (
                    margin.commission_estimate if margin else None
                ),
                "raw_strategy_stop_price": self._number(
                    plan.get("raw_strategy_stop_price") or plan.get("stop_raw")
                ),
                "minimum_tick": self._number(plan.get("minimum_tick")),
                "initial_broker_stop_price": self._number(
                    plan.get("broker_stop_price") or plan.get("stop_price")
                ),
                "initial_stop_price": self._number(
                    plan.get("broker_stop_price") or plan.get("stop_price")
                ),
                "current_active_stop_price": None,
                "protective_stop_status": "STOP_NOT_SUBMITTED",
                "protective_stop_broker_status": "",
                "broker_protection_active": False,
                "protective_stop_retry_count": 0,
                "protective_stop_attempt_count": 0,
                "protective_stop_cancel_retry_count": 0,
                "runner_trail_method": "ATR_AFTER_2R",
                "runner_atr_multiplier": self.config.futures_orb_runner_atr_multiplier,
                "runner_stop_updates": 0,
                "forced_eod_exit": False,
                "gross_realized_pnl": 0.0,
                "commission": 0.0,
                "commission_execution_count": 0,
                "net_realized_pnl": 0.0,
                "simulation_pnl": simulation_pnl,
                "simulation_gross_pnl": simulation_pnl,
                "simulation_net_pnl": simulation_pnl,
                "simulation_r": simulation_r,
                "execution_pnl": 0.0,
                "execution_gross_pnl": 0.0,
                "execution_net_pnl": 0.0,
                "post_fill_risk_check_completed": False,
                "active_risk_dollars": risk.actual_initial_risk,
                "risk_released": False,
                "trade_allowed": True,
                "status": "READY",
                "execution_status": "READY",
                "execution_quality_status": "EXECUTION_VALID",
                "management_valid": True,
                "management_invalid_reason": "",
                "skip_reason": "",
                "last_updated": now.isoformat(),
                "submitted_exit_keys": [],
            }
        )
        row.update(self._margin_row_values(margin))
        self._update_latency_fields(row)
        return row

    def _record_candidate_first_seen(
        self,
        state: dict[str, Any],
        plan: dict[str, Any],
        candidate: OfficialORBExecutionCandidate,
        freshness: EntryFreshnessDecision,
        now: datetime,
    ) -> None:
        """Persist observation state before account or broker work begins."""
        row = state.setdefault("trades", {}).setdefault(candidate.trade_id, {})
        first_seen = not row.get("candidate_first_seen_time")
        row.update(self._candidate_tracking_values(plan, candidate, freshness, now))
        if first_seen:
            row.update(
                {
                    "candidate_first_seen_time": now.isoformat(),
                    "retry_count": 0,
                    "candidate_previously_incomplete": False,
                    "status": "CANDIDATE_OBSERVED",
                    "execution_status": "CANDIDATE_OBSERVED",
                }
            )
            self._update_latency_fields(row)
            self._candidate_event(
                state,
                now,
                candidate,
                freshness,
                "CANDIDATE_FIRST_SEEN",
                "OBSERVED",
                "Selected official ORB candidate observed by execution.",
            )

    def _record_pending_candidate(
        self,
        state: dict[str, Any],
        plan: dict[str, Any],
        candidate: OfficialORBExecutionCandidate,
        freshness: EntryFreshnessDecision,
        now: datetime,
        *,
        reason: str,
    ) -> None:
        """Persist a retryable candidate without consuming its trade ID."""
        row = state.setdefault("trades", {}).setdefault(candidate.trade_id, {})
        retry_count = safe_int(row.get("retry_count"), 0) + 1
        row.update(self._candidate_tracking_values(plan, candidate, freshness, now))
        row.update(
            {
                "candidate_status": TRANSIENT_CANDIDATE_INCOMPLETE,
                "validation_result": TRANSIENT_CANDIDATE_INCOMPLETE,
                "validation_reason": reason,
                "retryable": True,
                "retry_count": retry_count,
                "candidate_previously_incomplete": True,
                "entry_submitted": False,
                "trade_allowed": False,
                "status": "PENDING_CANDIDATE_DATA",
                "execution_status": "PENDING_CANDIDATE_DATA",
                "skip_reason": "",
                "last_updated": now.isoformat(),
            }
        )
        self._update_latency_fields(row)
        event_type = "CANDIDATE_INCOMPLETE" if retry_count == 1 else "CANDIDATE_RETRY"
        self._candidate_event(
            state,
            now,
            candidate,
            freshness,
            event_type,
            "PENDING_CANDIDATE_DATA",
            reason,
            retry_count=retry_count,
        )
        remaining = self._freshness_remaining_seconds(freshness)
        print(
            "Futures ORB execution candidate pending: "
            f"{candidate.symbol} {candidate.window_minutes}m {candidate.direction}; "
            f"entry={candidate.entry_price}, stop={candidate.selected_stop_price}, "
            f"reason={reason}, retry={retry_count}, freshness remaining={remaining:.1f}s."
        )

    def _record_candidate_valid(
        self,
        state: dict[str, Any],
        plan: dict[str, Any],
        candidate: OfficialORBExecutionCandidate,
        freshness: EntryFreshnessDecision,
        now: datetime,
    ) -> None:
        """Record the first time complete candidate risk inputs are valid."""
        row = state.setdefault("trades", {}).setdefault(candidate.trade_id, {})
        first_valid = not row.get("candidate_first_valid_time")
        row.update(self._candidate_tracking_values(plan, candidate, freshness, now))
        row.update(
            {
                "candidate_status": VALID_CANDIDATE,
                "validation_result": VALID_CANDIDATE,
                "validation_reason": "",
                "retryable": False,
                "candidate_first_valid_time": (
                    row.get("candidate_first_valid_time") or now.isoformat()
                ),
                "status": "CANDIDATE_VALID",
                "execution_status": "CANDIDATE_VALID",
                "last_updated": now.isoformat(),
            }
        )
        self._update_latency_fields(row)
        if first_valid:
            self._candidate_event(
                state,
                now,
                candidate,
                freshness,
                "CANDIDATE_VALID",
                "VALID",
                "Candidate entry, selected stop, and point value validated.",
                retry_count=safe_int(row.get("retry_count"), 0),
            )
        print(
            "Futures ORB execution candidate valid: "
            f"{candidate.symbol} {candidate.window_minutes}m {candidate.direction}; "
            f"entry={candidate.entry_price}, stop={candidate.selected_stop_price}, "
            f"risk/contract=${candidate.risk_per_contract:.2f}."
        )

    def _candidate_tracking_values(
        self,
        plan: dict[str, Any],
        candidate: OfficialORBExecutionCandidate,
        freshness: EntryFreshnessDecision,
        now: datetime,
    ) -> dict[str, Any]:
        broker_stop = self._number(
            plan.get("broker_stop_price") or plan.get("stop_price")
        )
        raw_strategy_stop = self._number(
            plan.get("raw_strategy_stop_price")
        )
        effective_stop = broker_stop or candidate.selected_stop_price
        risk_distance = (
            abs(candidate.entry_price - effective_stop)
            if candidate.entry_price is not None and effective_stop is not None
            else candidate.risk_distance
        )
        return {
            "trade_id": candidate.trade_id,
            "date": candidate.date or now.date().isoformat(),
            "symbol": candidate.symbol,
            "local_symbol": candidate.local_symbol,
            "contract_month": candidate.contract_month,
            "orb_window": candidate.window_minutes,
            "direction": candidate.direction,
            "signal_id": candidate.signal_id,
            "signal_time": candidate.signal_bar_start_time,
            "signal_bar_start_time": candidate.signal_bar_start_time,
            "signal_confirmed_time": candidate.signal_confirmed_time,
            "signal_detected_time": candidate.signal_detected_time,
            "execution_evaluated_time": now.isoformat(),
            "entry_delay_seconds": freshness.entry_delay_seconds,
            "max_allowed_entry_delay_seconds": self.config.futures_orb_max_entry_delay_seconds,
            "candidate_status": candidate.candidate_status,
            "candidate_source": candidate.candidate_source,
            "signal_row_identifier": candidate.signal_row_identifier,
            "selected_stop_model": candidate.selected_stop_model,
            "entry_raw": candidate.entry_raw,
            "entry_normalized": candidate.entry_price,
            "stop_raw": candidate.stop_raw,
            "stop_normalized": effective_stop,
            "risk_distance": risk_distance,
            "point_value": candidate.point_value,
            "risk_dollars_per_contract": (
                risk_distance * candidate.point_value
                if risk_distance is not None and candidate.point_value is not None
                else candidate.risk_per_contract
            ),
            "validation_result": candidate.validation_result,
            "validation_reason": candidate.validation_reason,
            "retryable": candidate.retryable,
            "theoretical_signal_price": candidate.entry_price,
            "raw_strategy_stop_price": (
                raw_strategy_stop
                if raw_strategy_stop is not None
                else candidate.selected_stop_price
            ),
            "minimum_tick": self._number(plan.get("minimum_tick")),
            "initial_broker_stop_price": effective_stop,
            "initial_stop_price": effective_stop,
            "simulation_pnl": self._number(plan.get("final_total_pnl_simulated")),
        }

    def _candidate_event(
        self,
        state: dict[str, Any],
        now: datetime,
        candidate: OfficialORBExecutionCandidate,
        freshness: EntryFreshnessDecision,
        event_type: str,
        status: str,
        message: str,
        *,
        quantity: Any = None,
        retry_count: int | None = None,
        event_metadata: dict[str, Any] | None = None,
    ) -> None:
        metadata = {
            "window_minutes": candidate.window_minutes,
            "direction": candidate.direction,
            "signal_bar_start_time": candidate.signal_bar_start_time,
            "signal_confirmed_time": candidate.signal_confirmed_time,
            "evaluation_time": now.isoformat(),
            "entry_raw": candidate.entry_raw,
            "entry_normalized": candidate.entry_price,
            "selected_stop_model": candidate.selected_stop_model,
            "stop_raw": candidate.stop_raw,
            "stop_normalized": candidate.selected_stop_price,
            "risk_distance": candidate.risk_distance,
            "point_value": candidate.point_value,
            "candidate_source": candidate.candidate_source,
            "signal_row_identifier": candidate.signal_row_identifier,
            "validation_result": candidate.validation_result,
            "validation_reason": candidate.validation_reason,
            "retryable": candidate.retryable,
            "retry_count": retry_count,
            "freshness_remaining_seconds": self._freshness_remaining_seconds(
                freshness
            ),
        }
        metadata.update(event_metadata or {})
        self._event(
            state,
            now,
            candidate.trade_id,
            candidate.symbol,
            event_type,
            None,
            quantity,
            None,
            status,
            message,
            candidate_metadata=metadata,
        )

    def _freshness_remaining_seconds(
        self,
        freshness: EntryFreshnessDecision,
    ) -> float:
        if freshness.entry_delay_seconds is None:
            return 0.0
        return max(
            0.0,
            float(self.config.futures_orb_max_entry_delay_seconds)
            - float(freshness.entry_delay_seconds),
        )

    def _record_skip(
        self,
        state: dict[str, Any],
        plan: dict[str, Any],
        trade_id: str,
        reason: str,
        now: datetime,
        snapshot: IBKRAccountSnapshot | None = None,
        risk: DynamicRiskDecision | None = None,
        *,
        execution_status: str = "SKIPPED",
        freshness: EntryFreshnessDecision | None = None,
        margin: MarginCheckResult | None = None,
        candidate: OfficialORBExecutionCandidate | None = None,
        terminal: bool = True,
    ) -> None:
        row = state.setdefault("trades", {}).get(trade_id, {})
        values = {
                "trade_id": trade_id,
                "date": now.date().isoformat(),
                "symbol": str(plan.get("symbol", "")).upper(),
                "local_symbol": plan.get("local_symbol"),
                "contract_month": plan.get("contract_month"),
                "orb_window": plan.get("orb_window_minutes"),
                "direction": str(plan.get("direction", "")).upper(),
                "signal_id": plan.get("signal_id"),
                "signal_time": plan.get("selected_signal_time_et"),
                "signal_bar_start_time": self._timestamp_text(
                    freshness.signal_bar_start if freshness else None
                ),
                "signal_confirmed_time": self._timestamp_text(
                    freshness.signal_confirmed_at if freshness else None
                ),
                "signal_detected_time": (
                    plan.get("signal_detected_time")
                    or plan.get("plan_created_time_et")
                ),
                "execution_evaluated_time": now.isoformat(),
                "entry_delay_seconds": (
                    freshness.entry_delay_seconds if freshness else None
                ),
                "max_allowed_entry_delay_seconds": (
                    self.config.futures_orb_max_entry_delay_seconds
                ),
                "theoretical_signal_price": self._number(plan.get("entry_price")),
                "margin_check_start_time": self._timestamp_text(
                    margin.started_at if margin else None
                ),
                "margin_check_end_time": self._timestamp_text(
                    margin.completed_at if margin else None
                ),
                "margin_check_status": margin.status if margin else None,
                "margin_check_message": margin.message if margin else None,
                "initial_margin_change": (
                    margin.initial_margin_change if margin else None
                ),
                "maintenance_margin_change": (
                    margin.maintenance_margin_change if margin else None
                ),
                "available_funds_after_estimate": (
                    margin.available_funds_after_estimate if margin else None
                ),
                "commission_estimate": (
                    margin.commission_estimate if margin else None
                ),
                "entry_submitted": False,
                "trade_allowed": False,
                "status": execution_status,
                "execution_status": execution_status,
                "skip_reason": reason,
                "last_updated": now.isoformat(),
            }
        if candidate is not None and freshness is not None:
            values.update(
                self._candidate_tracking_values(plan, candidate, freshness, now)
            )
        if snapshot is not None:
            values.update(
                {
                    "account_net_liquidation_at_sizing": snapshot.net_liquidation,
                    "account_value_timestamp": snapshot.timestamp.isoformat(),
                    "account_refresh_time": snapshot.timestamp.isoformat(),
                    "available_funds_at_sizing": snapshot.available_funds,
                    "buying_power_at_sizing": snapshot.buying_power,
                    "excess_liquidity_at_sizing": snapshot.excess_liquidity,
                }
            )
        if risk is not None:
            values.update(
                {
                    "calculated_trade_risk_budget": risk.trade_risk_budget,
                    "calculated_max_open_risk_budget": risk.max_open_risk_budget,
                    "risk_dollars_per_contract": risk.risk_dollars_per_contract,
                    "contracts_requested": risk.contracts,
                    "actual_initial_risk": risk.actual_initial_risk,
                }
            )
        values.update(self._margin_row_values(margin))
        row.update(values)
        self._update_latency_fields(row)
        state["trades"][trade_id] = row
        if terminal:
            state.setdefault("processed_trade_ids", []).append(trade_id)
            state["processed_trade_ids"] = sorted(set(state["processed_trade_ids"]))
        event_message = reason
        if candidate is not None and candidate.validation_reason:
            event_message = f"{reason}: {candidate.validation_reason}"
        if candidate is not None and freshness is not None:
            self._candidate_event(
                state,
                now,
                candidate,
                freshness,
                "ENTRY_SKIPPED",
                execution_status,
                event_message,
                retry_count=safe_int(row.get("retry_count"), 0),
            )
        else:
            self._event(
                state,
                now,
                trade_id,
                row["symbol"],
                "ENTRY_SKIPPED",
                None,
                None,
                None,
                execution_status,
                event_message,
            )

    def _write_outputs(self, output_dir: Path, now: datetime, state: dict[str, Any]) -> None:
        date_text = now.strftime("%Y%m%d")
        trades = list(state.get("trades", {}).values())
        trade_rows = []
        for row in trades:
            output_row = {
                column: row.get(column) for column in EXECUTED_TRADE_COLUMNS
            }
            output_row["execution_fills_json"] = json.dumps(
                list((row.get("execution_fills_by_exec_id", {}) or {}).values()),
                separators=(",", ":"),
                default=str,
            )
            trade_rows.append(output_row)
        pd.DataFrame(trade_rows, columns=EXECUTED_TRADE_COLUMNS).to_csv(
            output_dir / f"futures_orb_executed_trades_{date_text}.csv", index=False
        )
        events = state.get("events", [])
        pd.DataFrame(events, columns=EXECUTION_EVENT_COLUMNS).to_csv(
            output_dir / f"futures_orb_execution_events_{date_text}.csv", index=False
        )
        submitted = [row for row in trades if row.get("entry_submitted")]
        closed = [row for row in submitted if str(row.get("status", "")).startswith("CLOSED")]
        active = [row for row in submitted if row.get("status") in {"ACTIVE", "ENTRY_SUBMITTED"}]
        strategy_valid = [
            row for row in submitted if row.get("management_valid") is not False
        ]
        summary = {
            "date": now.date().isoformat(),
            "submitted_trades": len(submitted),
            "active_trades": len(active),
            "closed_trades": len(closed),
            "skipped_candidates": sum(
                str(row.get("status", "")).startswith("SKIPPED") for row in trades
            ),
            "gross_realized_pnl": sum(
                (safe_float(row.get("gross_realized_pnl"), 0.0) or 0.0)
                - (row.get("_carry_in_gross") or 0.0)
                for row in submitted
            ),
            "commission": sum(
                (safe_float(row.get("commission"), 0.0) or 0.0)
                - (row.get("_carry_in_commission") or 0.0)
                for row in submitted
            ),
            "net_realized_pnl": sum(
                (safe_float(row.get("net_realized_pnl"), 0.0) or 0.0)
                - (row.get("_carry_in_gross") or 0.0) + (row.get("_carry_in_commission") or 0.0)
                for row in submitted
            ),
            "management_invalid_trades": sum(
                row.get("management_valid") is False for row in submitted
            ),
            "strategy_valid_net_realized_pnl": sum(
                (safe_float(row.get("net_realized_pnl"), 0.0) or 0.0)
                - (row.get("_carry_in_gross") or 0.0) + (row.get("_carry_in_commission") or 0.0)
                for row in strategy_valid
            ),
            "simulation_pnl": sum(
                safe_float(row.get("simulation_pnl"), 0.0) or 0.0
                for row in submitted
            ),
            "execution_minus_simulation": sum(
                safe_float(row.get("execution_minus_simulation"), 0.0) or 0.0
                for row in submitted
            ),
            "unreconciled_symbols": ",".join(sorted(state.get("blocked_symbols", []))),
        }
        pd.DataFrame([summary], columns=EXECUTION_SUMMARY_COLUMNS).to_csv(
            output_dir / f"futures_orb_execution_daily_summary_{date_text}.csv",
            index=False,
        )

    def _refresh_simulation_comparison(
        self,
        state: dict[str, Any],
        plans: pd.DataFrame,
        *,
        now: datetime | None = None,
    ) -> None:
        """Link exact official simulation rows to their broker executions."""
        if plans.empty or "signal_id" not in plans:
            return
        by_signal = {
            str(row.get("signal_id", "")): row
            for row in plans.to_dict("records")
            if str(row.get("signal_id", ""))
            and str(row.get("strategy_name", STRATEGY_NAME) or STRATEGY_NAME)
            == STRATEGY_NAME
            and str(row.get("official_execution_comparable", "True")).lower()
            not in {"false", "0", "no"}
        }
        for trade in state.get("trades", {}).values():
            plan = by_signal.get(str(trade.get("signal_id", "")))
            if plan is None:
                continue
            if any(
                (
                    str(plan.get(field, "") or "").upper()
                    != str(trade.get(trade_field, "") or "").upper()
                )
                for field, trade_field in (
                    ("symbol", "symbol"),
                    ("direction", "direction"),
                )
            ):
                continue
            plan_window = safe_int(plan.get("orb_window_minutes"), 0)
            trade_window = safe_int(trade.get("orb_window"), 0)
            if plan_window and trade_window and plan_window != trade_window:
                continue
            simulation_pnl = self._number(plan.get("final_total_pnl_simulated"))
            if simulation_pnl is None:
                continue
            simulation_initial_risk = (
                self._number(trade.get("simulation_initial_risk"))
                or self._number(plan.get("simulation_initial_risk"))
                or self._number(trade.get("planned_initial_risk"))
                or self._number(plan.get("actual_risk_dollars"))
            )
            simulation_r = (
                simulation_pnl / simulation_initial_risk
                if simulation_initial_risk is not None
                and simulation_initial_risk > 0
                else self._number(plan.get("trade_R"))
            )
            previous = (
                self._number(trade.get("simulation_net_pnl")),
                self._number(trade.get("simulation_r")),
            )
            trade["simulation_pnl"] = simulation_pnl
            trade["simulation_gross_pnl"] = simulation_pnl
            # The official simulator currently does not model commissions.
            trade["simulation_net_pnl"] = simulation_pnl
            trade["simulation_planned_entry"] = (
                self._number(trade.get("simulation_planned_entry"))
                or self._number(plan.get("simulation_planned_entry"))
                or self._number(plan.get("entry_price"))
            )
            trade["simulation_stop"] = (
                self._number(trade.get("simulation_stop"))
                or self._number(plan.get("simulation_stop"))
                or self._number(plan.get("stop_price"))
            )
            trade["simulation_quantity"] = (
                safe_int(trade.get("simulation_quantity"), 0)
                or safe_int(plan.get("simulation_quantity"), 0)
                or safe_int(plan.get("contracts"), 0)
            )
            trade["simulation_risk_per_contract"] = (
                self._number(trade.get("simulation_risk_per_contract"))
                or self._number(plan.get("simulation_risk_per_contract"))
                or self._number(plan.get("risk_dollars_per_contract"))
            )
            trade["simulation_initial_risk"] = simulation_initial_risk
            trade["simulation_r"] = simulation_r
            self._refresh_net_execution_pnl(trade)
            current = (simulation_pnl, simulation_r)
            if current == previous:
                continue
            message = (
                f"symbol={trade.get('symbol')}; timeframe={trade.get('orb_window')}; "
                f"side={trade.get('direction')}; "
                f"simulation_initial_risk={simulation_initial_risk}; "
                f"simulation_pnl={simulation_pnl}; simulation_r={simulation_r}; "
                f"execution_filled_risk_before_resize="
                f"{trade.get('actual_filled_risk_before_resize')}; "
                f"execution_retained_initial_risk="
                f"{trade.get('actual_retained_initial_risk')}; "
                f"execution_net_pnl={trade.get('execution_net_pnl')}; "
                f"execution_r={trade.get('execution_r')}; "
                f"difference_pnl={trade.get('execution_minus_simulation_pnl')}; "
                f"difference_r={trade.get('execution_minus_simulation_r')}"
            )
            self.logger.info("EXECUTION VS SIMULATION: %s", message)
            if now is not None:
                self._event(
                    state,
                    now,
                    str(trade.get("trade_id", "")),
                    str(trade.get("symbol", "")),
                    "EXECUTION_VS_SIMULATION",
                    None,
                    trade.get("original_entry_filled_quantity"),
                    trade.get("entry_average_fill_price"),
                    "RECONCILED",
                    message,
                )

    def _event(
        self,
        state: dict[str, Any],
        timestamp: datetime,
        trade_id: str,
        symbol: str,
        event_type: str,
        order_id: Any,
        quantity: Any,
        price: Any,
        status: str,
        message: str,
        *,
        order_role: str | None = None,
        perm_id: Any = None,
        filled: Any = None,
        remaining: Any = None,
        average_fill_price: Any = None,
        last_fill_price: Any = None,
        why_held: Any = None,
        error_code: Any = None,
        error_message: Any = None,
        advanced_reject_message: Any = None,
        cancel_source: Any = None,
        cancel_reason: Any = None,
        exec_id: Any = None,
        commission: Any = None,
        broker_timestamp: Any = None,
        candidate_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Append one audit event using its real creation time.

        ``timestamp`` remains in the signature because callers often have a
        cycle or submission timestamp available. It is deliberately not used
        as the event occurrence time. Broker execution time, when available,
        is stored separately so it cannot overwrite the local audit clock.
        """
        events = state.setdefault("events", [])
        event_id = f"{trade_id}|{event_type}|{order_id}|{len(events) + 1}"
        occurred_at = self._next_event_timestamp()
        event = {column: None for column in EXECUTION_EVENT_COLUMNS}
        event.update(
            {
                "event_id": event_id,
                "timestamp": occurred_at.isoformat(),
                "event_timestamp": occurred_at.isoformat(),
                "broker_timestamp": self._timestamp_text(broker_timestamp),
                "trade_id": trade_id,
                "symbol": symbol,
                "event_type": event_type,
                "order_role": order_role,
                "order_id": order_id,
                "perm_id": perm_id,
                "quantity": quantity,
                "price": price,
                "status": status,
                "filled": filled,
                "remaining": remaining,
                "average_fill_price": average_fill_price,
                "last_fill_price": last_fill_price,
                "why_held": why_held,
                "error_code": error_code,
                "error_message": error_message,
                "advanced_reject_message": advanced_reject_message,
                "cancel_source": cancel_source,
                "cancel_reason": cancel_reason,
                "exec_id": exec_id,
                "commission": commission,
                "message": message,
            }
        )
        for key, value in (candidate_metadata or {}).items():
            if key in event:
                event[key] = value
        events.append(event)

    def _next_event_timestamp(self) -> datetime:
        """Return a timezone-aware, strictly increasing internal event time."""
        timestamp = pd.Timestamp(self._clock())
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(EASTERN)
        else:
            timestamp = timestamp.tz_convert(EASTERN)
        occurred_at = timestamp.to_pydatetime()
        if (
            self._last_event_timestamp is not None
            and occurred_at <= self._last_event_timestamp
        ):
            occurred_at = self._last_event_timestamp + timedelta(microseconds=1)
        self._last_event_timestamp = occurred_at
        return occurred_at

    def _event_from_trade(
        self,
        state: dict[str, Any],
        timestamp: datetime,
        row: dict[str, Any],
        trade: Any,
        *,
        event_type: str,
        order_role: str,
        message: str,
        cancel_source: str | None = None,
        cancel_reason: str | None = None,
        broker_timestamp: Any = None,
    ) -> None:
        """Persist one real IBKR order snapshot with its diagnostic fields."""
        order_status = getattr(trade, "orderStatus", None)
        order = getattr(trade, "order", None)
        self._event(
            state,
            timestamp,
            str(row.get("trade_id", "")),
            str(row.get("symbol", "")),
            event_type,
            self._order_id(trade),
            getattr(order, "totalQuantity", None),
            getattr(order, "auxPrice", None),
            self._trade_status(trade),
            message,
            order_role=order_role,
            perm_id=self._perm_id(trade),
            filled=safe_int(getattr(order_status, "filled", None), 0),
            remaining=safe_int(getattr(order_status, "remaining", None), 0),
            average_fill_price=safe_float(
                getattr(order_status, "avgFillPrice", None), None
            ),
            last_fill_price=safe_float(
                getattr(order_status, "lastFillPrice", None), None
            ),
            why_held=str(getattr(order_status, "whyHeld", "") or ""),
            advanced_reject_message=str(
                getattr(trade, "advancedError", "") or ""
            ),
            cancel_source=cancel_source,
            cancel_reason=cancel_reason,
            broker_timestamp=broker_timestamp,
        )

    def _attach_trade_events(
        self,
        trade: Any,
        row: dict[str, Any],
        state: dict[str, Any],
        order_role: str,
    ) -> None:
        """Attach persistent event capture to one ib_async Trade object."""
        key = (id(trade), order_role)
        if key in self._attached_trade_events:
            return
        self._attached_trade_events.add(key)
        trade_id = str(row.get("trade_id", ""))

        def current_context() -> tuple[dict[str, Any], dict[str, Any]]:
            active_state = self._active_state or state
            active_row = active_state.get("trades", {}).get(trade_id, row)
            return active_state, active_row

        def status_handler(*_args: Any) -> None:
            observed = datetime.now(EASTERN)
            active_state, active_row = current_context()
            status = self._trade_status(trade)
            active_row["last_updated"] = observed.isoformat()
            if (
                order_role == "PROTECTIVE_STOP"
                and not self._is_current_protective_trade(active_row, trade)
            ):
                self._event_from_trade(
                    active_state,
                    observed,
                    active_row,
                    trade,
                    event_type="STALE_PROTECTIVE_STOP_CALLBACK_IGNORED",
                    order_role=order_role,
                    message=(
                        "Late callback from an older protective order was ignored."
                    ),
                )
                if (
                    self._normalized_status(status)
                    in PROTECTIVE_STOP_ACTIVE_BROKER_STATUSES
                    and self._event_bound_ib is not None
                ):
                    try:
                        self._event_bound_ib.cancelOrder(trade.order)
                    except Exception:
                        self.logger.exception(
                            "Could not cancel stale protective order %s.",
                            self._order_id(trade),
                        )
                self._persist_active_state(observed)
                return
            if order_role == "ENTRY":
                active_row["entry_status"] = status
                self._update_entry_exposure(active_row, trade)
            elif order_role == "PROTECTIVE_STOP":
                normalized_status = self._normalized_status(status)
                if (
                    active_row.get("protective_stop_status") == "STOP_CANCELLED"
                    and normalized_status
                    in (
                        PROTECTIVE_STOP_ACTIVE_BROKER_STATUSES
                        | PROTECTIVE_STOP_CANCEL_PENDING_BROKER_STATUSES
                    )
                ):
                    stale_key = (
                        f"{self._order_id(trade)}|{normalized_status}|"
                        "AFTER_STOP_CANCELLED"
                    )
                    if (
                        active_row.get("protective_stop_stale_cancel_callback_key")
                        != stale_key
                    ):
                        active_row["protective_stop_stale_cancel_callback_key"] = (
                            stale_key
                        )
                        self._event_from_trade(
                            active_state,
                            observed,
                            active_row,
                            trade,
                            event_type=(
                                "STALE_PROTECTIVE_STOP_CALLBACK_IGNORED"
                            ),
                            order_role=order_role,
                            message=(
                                "Late active callback could not resurrect a "
                                "confirmed cancelled protective stop."
                            ),
                        )
                    self._persist_active_state(observed)
                    return
                active_row["protective_stop_broker_status"] = status
                cancel_lifecycle_handled = False
                if self._expected_protective_stop_cancellation(
                    active_row,
                    order_id=self._order_id(trade),
                ):
                    if (
                        normalized_status
                        in PROTECTIVE_STOP_CANCEL_PENDING_BROKER_STATUSES
                    ):
                        self._mark_protective_stop_cancel_pending(
                            active_state,
                            active_row,
                            observed,
                            broker_status=status,
                        )
                        cancel_lifecycle_handled = True
                    elif (
                        normalized_status
                        in PROTECTIVE_STOP_CANCELLED_BROKER_STATUSES
                    ):
                        self._complete_protective_stop_cancellation(
                            active_state,
                            active_row,
                            observed,
                            broker_status=status,
                            acknowledgement_source="CALLBACK",
                        )
                        cancel_lifecycle_handled = True
                generation = safe_int(
                    active_row.get("_protective_stop_pending_generation"), 0
                )
                if (
                    not cancel_lifecycle_handled
                    and not self._expected_protective_stop_cancellation(active_row)
                    and generation > 0
                    and normalized_status
                    in PROTECTIVE_STOP_ACTIVE_BROKER_STATUSES
                ):
                    self._activate_protective_stop(
                        active_state,
                        active_row,
                        trade,
                        generation,
                        observed,
                    )
                self._capture_trade_execution_fills(
                    active_row,
                    trade,
                    order_role=order_role,
                )
                self._recompute_execution_accounting(active_row)
                if self._filled_quantity(trade) > 0:
                    remaining = self._remaining_position_from_execution_ledger(active_row)
                    if remaining is not None:
                        active_row["current_position_quantity"] = min(
                            remaining, safe_int(active_row.get("current_position_quantity"), 0)
                        )
                lifecycle = self._refresh_protective_stop_fill_lifecycle(
                    active_state,
                    active_row,
                    trade,
                    observed,
                )
                if lifecycle in {"STOP_FILLING", "STOP_FILLED"}:
                    self._cancel_entry_during_stop_fill(active_state, active_row, observed)
                if (
                    lifecycle not in {"STOP_FILLING", "STOP_FILLED"}
                    and normalized_status in TERMINAL_ORDER_STATUSES
                ):
                    if self._expected_protective_stop_cancellation(
                        active_row,
                        order_id=self._order_id(trade),
                    ):
                        self._complete_protective_stop_cancellation(
                            active_state,
                            active_row,
                            observed,
                            broker_status=status,
                            acknowledgement_source="CALLBACK",
                        )
                        cancel_lifecycle_handled = True
                    elif active_row.get("_pending_bot_cancel_reason"):
                        active_row.update(
                            {
                                "protective_stop_status": "STOP_CANCELLED",
                                "protective_stop_broker_status": status,
                                "broker_protection_active": False,
                            }
                        )
                        cancel_lifecycle_handled = True
                    else:
                        stop_price = self._number(
                            active_row.get("protective_stop_requested_price")
                            or active_row.get("runner_current_stop")
                        )
                        quantity = max(
                            safe_int(active_row.get("current_position_quantity"), 0),
                            safe_int(active_row.get("protective_stop_quantity"), 0),
                        )
                        action = (
                            "SELL"
                            if active_row.get("direction") == "LONG"
                            else "BUY"
                        )
                        signature = (
                            self._protective_stop_signature(
                                action,
                                quantity,
                                stop_price,
                            )
                            if stop_price is not None and quantity > 0
                            else f"ORDER_ID|{self._order_id(trade)}"
                        )
                        self._record_protective_stop_failure(
                            active_state,
                            active_row,
                            observed,
                            error_code=None,
                            error_message=(
                                "IBKR unexpectedly cancelled the protective stop "
                                "without a valid flat-position cancellation intent."
                            ),
                            normalized_stop=stop_price,
                            quantity=quantity,
                            signature=signature,
                            status=(
                                "STOP_CANCELLED"
                                if normalized_status
                                in PROTECTIVE_STOP_CANCELLED_BROKER_STATUSES
                                else "STOP_REJECTED"
                            ),
                            protection_still_active=False,
                        )
                working_quantity = self._working_protective_stop_quantity(
                    trade, execution_filled=self._protective_stop_fill_total(active_row)
                )
                current_quantity = safe_int(
                    active_row.get("current_position_quantity"), 0
                )
                if (
                    working_quantity > current_quantity
                    and not cancel_lifecycle_handled
                    and not self._expected_protective_stop_cancellation(active_row)
                    and not self._protective_stop_terminal(active_row, trade)
                    and not self._should_defer_protective_stop_correction(
                        active_row,
                        trade,
                        observed,
                    )
                ):
                    self._emergency_cap_protective_stop(
                        active_state,
                        active_row,
                        trade,
                        observed,
                        reason="BROKER_STATUS_CALLBACK",
                    )
            filled_quantity = self._filled_quantity(trade)
            requested_quantity = safe_int(
                getattr(getattr(trade, "order", None), "totalQuantity", None), 0
            )
            event_type = "ORDER_STATUS"
            if filled_quantity > 0:
                event_type = (
                    "FILLED"
                    if requested_quantity > 0 and filled_quantity >= requested_quantity
                    else "PARTIALLY_FILLED"
                )
            emit_status_event = True
            if order_role == "PROTECTIVE_STOP":
                status_key = (
                    f"{self._order_id(trade)}|{self._normalized_status(status)}|"
                    f"{filled_quantity}|"
                    f"{safe_int(getattr(getattr(trade, 'orderStatus', None), 'remaining', None), 0)}"
                )
                emit_status_event = (
                    active_row.get("protective_stop_last_order_status_event_key")
                    != status_key
                )
                active_row["protective_stop_last_order_status_event_key"] = status_key
            if emit_status_event:
                self._event_from_trade(
                    active_state,
                    observed,
                    active_row,
                    trade,
                    event_type=event_type,
                    order_role=order_role,
                    message="IBKR order status update.",
                )
            if (
                order_role == "ENTRY"
                and self._normalized_status(status) in TERMINAL_ORDER_STATUSES
                and self._filled_quantity(trade) <= 0
            ):
                self._mark_terminal_unfilled(
                    active_state,
                    active_row,
                    observed,
                    status=self._normalized_status(status),
                    message="IBKR reported a terminal entry status with zero fills.",
                )
            if (
                order_role not in {"ENTRY", "PROTECTIVE_STOP"}
                and active_row.get("_pending_exit_ref") == getattr(trade.order, "orderRef", None)
                and self._trade_done(trade)
            ):
                self._capture_trade_execution_fills(active_row, trade, order_role=order_role)
                remaining = self._remaining_position_from_execution_ledger(active_row)
                if remaining is not None:
                    active_row["current_position_quantity"] = min(
                        remaining, safe_int(active_row.get("current_position_quantity"), 0)
                    )
                active_row.pop("_pending_exit_ref", None)
            self._persist_active_state(observed)

        def fill_handler(*_args: Any) -> None:
            observed = datetime.now(EASTERN)
            active_state, active_row = current_context()
            fill = _args[-1] if _args else None
            new_execution_recorded = False
            if fill is not None and fill is not trade:
                new_execution_recorded = self._record_execution_fill(
                    active_row,
                    fill,
                    order_role=order_role,
                )
            if order_role == "ENTRY":
                self._update_entry_exposure(active_row, trade)
            captured_new_execution = self._capture_trade_execution_fills(
                active_row,
                trade,
                order_role=order_role,
            )
            new_execution_recorded = (
                new_execution_recorded or captured_new_execution
            )
            self._recompute_execution_accounting(active_row)
            filled = self._filled_quantity(trade)
            if order_role == "ENTRY" and filled > 0:
                fill_time = self._latest_fill_time(trade, observed)
                active_row["entry_filled_quantity"] = max(
                    safe_int(active_row.get("entry_filled_quantity"), 0),
                    filled,
                )
                active_row["entry_average_fill_price"] = (
                    self._number(active_row.get("entry_average_fill_price"))
                    or self._average_fill_price(trade)
                )
                active_row["entry_last_fill_time"] = fill_time
                active_row["first_fill_time"] = active_row.get("first_fill_time") or fill_time
                active_row["final_fill_time"] = fill_time
                self._update_latency_fields(active_row)
            elif filled > 0:
                remaining_position = self._remaining_position_from_execution_ledger(
                    active_row
                )
                if remaining_position is not None:
                    active_row["current_position_quantity"] = min(
                        remaining_position,
                        safe_int(active_row.get("current_position_quantity"), 0),
                    )
                if order_role == "PROTECTIVE_STOP":
                    self._refresh_protective_stop_fill_lifecycle(
                        active_state,
                        active_row,
                        trade,
                        observed,
                    )
                    self._cancel_entry_during_stop_fill(active_state, active_row, observed)
                current_stop_trade = self._find_active_protective_trade(active_row)
                if (
                    current_stop_trade is not None
                    and self._working_protective_stop_quantity(
                        current_stop_trade, execution_filled=self._protective_stop_fill_total(active_row)
                    )
                    > safe_int(active_row.get("current_position_quantity"), 0)
                    and not self._protective_stop_terminal(
                        active_row,
                        current_stop_trade,
                    )
                    and not self._should_defer_protective_stop_correction(
                        active_row,
                        current_stop_trade,
                        observed,
                    )
                ):
                    self._emergency_cap_protective_stop(
                        active_state,
                        active_row,
                        current_stop_trade,
                        observed,
                        reason=(
                            "STOP_PARTIAL_FILL"
                            if order_role == "PROTECTIVE_STOP"
                            else (
                                "TARGET_FILL"
                                if order_role.startswith("TARGET_")
                                else "PARTIAL_EXIT"
                            )
                        ),
                    )
            if new_execution_recorded or order_role != "PROTECTIVE_STOP":
                self._event_from_trade(
                    active_state,
                    observed,
                    active_row,
                    trade,
                    event_type="FILL_UPDATE",
                    order_role=order_role,
                    message="IBKR fill update.",
                    broker_timestamp=(
                        getattr(fill, "time", None)
                        if fill is not None and fill is not trade
                        else None
                    ),
                )
            self._persist_active_state(observed)

        def commission_handler(*args: Any) -> None:
            observed = datetime.now(EASTERN)
            active_state, active_row = current_context()
            fill = args[-2] if len(args) >= 2 else None
            report = args[-1] if args else None
            self._apply_commission_report(
                active_state,
                active_row,
                fill,
                report,
                observed,
                order_role=order_role,
            )
            self._persist_active_state(observed)

        def cancelled_handler(*_args: Any) -> None:
            observed = datetime.now(EASTERN)
            active_state, active_row = current_context()
            bot_reason = str(
                (
                    active_row.get("protective_stop_cancel_reason")
                    if order_role == "PROTECTIVE_STOP"
                    else None
                )
                or active_row.get("_pending_bot_cancel_reason", "")
                or ""
            )
            if order_role != "PROTECTIVE_STOP":
                active_row.pop("_pending_bot_cancel_reason", None)
            self._event_from_trade(
                active_state,
                observed,
                active_row,
                trade,
                event_type="CANCELLED",
                order_role=order_role,
                message="IBKR order cancellation update.",
                cancel_source="BOT" if bot_reason else "BROKER_OR_UNKNOWN",
                cancel_reason=bot_reason or "UNKNOWN",
            )
            if order_role == "ENTRY" and self._filled_quantity(trade) <= 0:
                active_row["entry_status"] = self._trade_status(trade) or "Cancelled"
                self._mark_terminal_unfilled(
                    active_state,
                    active_row,
                    observed,
                    status="CANCELLED",
                    message="Cancelled entry had zero fills.",
                )
            elif order_role == "PROTECTIVE_STOP":
                self._clear_protective_stop_correction(active_row)
                if self._protective_stop_terminal(active_row, trade):
                    self._refresh_protective_stop_fill_lifecycle(
                        active_state,
                        active_row,
                        trade,
                        observed,
                    )
                elif self._expected_protective_stop_cancellation(
                    active_row,
                    order_id=self._order_id(trade),
                ):
                    self._complete_protective_stop_cancellation(
                        active_state,
                        active_row,
                        observed,
                        broker_status=self._trade_status(trade) or "Cancelled",
                        acknowledgement_source="CANCELLED_CALLBACK",
                    )
                elif active_row.get("_pending_bot_cancel_reason"):
                    active_row.update(
                        {
                            "protective_stop_status": "STOP_CANCELLED",
                            "protective_stop_broker_status": (
                                self._trade_status(trade) or "Cancelled"
                            ),
                            "broker_protection_active": False,
                        }
                    )
                    active_row.pop("_pending_bot_cancel_reason", None)
                else:
                    stop_price = self._number(
                        active_row.get("protective_stop_requested_price")
                        or active_row.get("runner_current_stop")
                    )
                    quantity = max(
                        safe_int(active_row.get("current_position_quantity"), 0),
                        safe_int(active_row.get("protective_stop_quantity"), 0),
                    )
                    action = (
                        "SELL" if active_row.get("direction") == "LONG" else "BUY"
                    )
                    signature = (
                        self._protective_stop_signature(action, quantity, stop_price)
                        if stop_price is not None and quantity > 0
                        else f"ORDER_ID|{self._order_id(trade)}"
                    )
                    self._record_protective_stop_failure(
                        active_state,
                        active_row,
                        observed,
                        error_code=None,
                        error_message=(
                            "IBKR cancelled the protective stop without a valid "
                            "flat-position cancellation intent."
                        ),
                        normalized_stop=stop_price,
                        quantity=quantity,
                        signature=signature,
                        status="STOP_CANCELLED",
                        protection_still_active=False,
                    )
            elif active_row.get("_pending_exit_ref") == getattr(trade.order, "orderRef", None):
                if self._trade_done(trade):
                    active_row.pop("_pending_exit_ref", None)
            self._persist_active_state(observed)

        self._connect_event(getattr(trade, "statusEvent", None), status_handler)
        self._connect_event(getattr(trade, "fillEvent", None), fill_handler)
        self._connect_event(
            getattr(trade, "commissionReportEvent", None),
            commission_handler,
        )
        self._connect_event(getattr(trade, "cancelledEvent", None), cancelled_handler)

    @staticmethod
    def _connect_event(event: Any, handler: Any) -> None:
        """Connect to either ib_async Event API shape without assuming one."""
        if event is None:
            return
        if hasattr(event, "connect"):
            event.connect(handler)
            return
        try:
            event += handler
        except (AttributeError, TypeError):
            return

    def _ensure_ib_event_handlers(self, ib: Any) -> None:
        """Capture IBKR API errors once for the currently connected client."""
        if ib is None or ib is self._event_bound_ib:
            return
        self._event_bound_ib = ib
        self._attached_trade_events.clear()
        self._connect_event(getattr(ib, "errorEvent", None), self._on_ib_error)

        def acknowledge_open_order(trade: Any) -> None:
            state = self._active_state
            if state is None:
                return
            row, role = self._find_trade_row_for_order(state, self._order_id(trade))
            if row is None or role != "PROTECTIVE_STOP":
                return
            pending = safe_int(row.get("_protective_stop_pending_generation"), 0)
            if pending and self._activate_protective_stop(
                state, row, trade, pending, datetime.now(EASTERN),
                acknowledgement_source="BROKER_OPEN_ORDER",
            ):
                self._persist_active_state(datetime.now(EASTERN))

        self._connect_event(getattr(ib, "openOrderEvent", None), acknowledge_open_order)

    def _is_benign_filled_order_race(
        self,
        row: dict[str, Any],
        order_id: int,
        code: int,
        message: str,
    ) -> bool:
        """Recognize late modify/cancel errors after a stop successfully filled."""
        if code not in {104, 10148}:
            return False
        if safe_int(row.get("protective_stop_order_id"), -1) != order_id:
            return False
        if safe_int(row.get("current_position_quantity"), 0) != 0:
            return False
        if self._protective_stop_external_exit_delta(row) > 0:
            return False
        broker_reports_filled = "filled" in message.lower()
        ledger_has_stop_fill = self._protective_stop_fill_total(row) > 0
        return bool(
            self._protective_stop_terminal(row)
            or (
                broker_reports_filled
                and (
                    ledger_has_stop_fill
                    or row.get("protective_stop_status")
                    in {"STOP_FILLING", "STOP_CANCEL_REQUESTED"}
                )
            )
        )

    def _record_benign_filled_order_race(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        observed: datetime,
        *,
        order_id: int,
        code: int,
        message: str,
    ) -> None:
        """Record one contextual race without invalidating a protected trade."""
        row["protective_stop_broker_status"] = "Filled"
        self._refresh_protective_stop_fill_lifecycle(
            state,
            row,
            None,
            observed,
        )
        handled = set(row.get("benign_filled_order_race_keys", []) or [])
        key = f"{order_id}|{code}|{message}"
        if key in handled:
            return
        handled.add(key)
        row["benign_filled_order_race_keys"] = sorted(handled)
        self._event(
            state,
            observed,
            str(row.get("trade_id", "")),
            str(row.get("symbol", "")),
            "BENIGN_FILLED_ORDER_RACE",
            order_id,
            row.get("protective_stop_cumulative_filled_quantity"),
            row.get("current_active_stop_price"),
            "STOP_FILLED",
            message,
            order_role="PROTECTIVE_STOP",
            error_code=code,
            error_message=message,
        )
        self.logger.info(
            "BENIGN FILLED-ORDER RACE: order_id=%s; error_code=%s; "
            "position_quantity=%s; stop_state=%s",
            order_id,
            code,
            row.get("current_position_quantity"),
            row.get("protective_stop_status"),
        )

    def _is_benign_stop_cancel_race(
        self,
        row: dict[str, Any],
        order_id: int,
        code: int,
        message: str,
    ) -> bool:
        """Classify 10148/202 only when durable state proves expected retirement."""
        if code not in {10148, 202}:
            return False
        if not self._expected_protective_stop_cancellation(
            row,
            order_id=order_id,
        ):
            return False
        normalized_message = self._normalized_status(message)
        if code == 202:
            return True
        return bool(
            "PENDINGCANCEL" in normalized_message
            or "CANCELLED" in normalized_message
            or row.get("protective_stop_status")
            in {"STOP_CANCEL_PENDING", "STOP_CANCELLED"}
        )

    def _record_benign_stop_cancel_race(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        observed: datetime,
        *,
        order_id: int,
        code: int,
        message: str,
    ) -> None:
        """Advance expected cancellation state without invalidating management."""
        normalized_message = self._normalized_status(message)
        broker_reports_cancelled = (
            "STATECANCELLED" in normalized_message
            and "STATEPENDINGCANCEL" not in normalized_message
        )
        if code == 202 or broker_reports_cancelled:
            self._complete_protective_stop_cancellation(
                state,
                row,
                observed,
                broker_status="Cancelled",
                acknowledgement_source=f"IBKR_ERROR_{code}",
            )
        else:
            self._mark_protective_stop_cancel_pending(
                state,
                row,
                observed,
                broker_status="PendingCancel",
            )
        handled = set(row.get("benign_stop_cancel_race_keys", []) or [])
        key = f"{order_id}|{code}|{normalized_message}"
        if key in handled:
            return
        handled.add(key)
        row["benign_stop_cancel_race_keys"] = sorted(handled)
        self._event(
            state,
            observed,
            str(row.get("trade_id", "")),
            str(row.get("symbol", "")),
            "BENIGN_STOP_CANCEL_RACE",
            order_id,
            0,
            row.get("current_active_stop_price"),
            str(row.get("protective_stop_status") or ""),
            message,
            order_role="PROTECTIVE_STOP",
            error_code=code,
            error_message=message,
            cancel_source="BOT",
            cancel_reason=row.get("protective_stop_cancel_reason"),
        )
        self.logger.info(
            "BENIGN STOP CANCEL RACE: order_id=%s; error_code=%s; "
            "broker_status=%s; position_quantity=0; cancel_reason=%s",
            order_id,
            code,
            row.get("protective_stop_broker_status"),
            row.get("protective_stop_cancel_reason"),
        )

    def _on_ib_error(
        self,
        req_id: Any,
        error_code: Any,
        error_string: Any,
        contract: Any = None,
        *_args: Any,
    ) -> None:
        """Associate an IBKR API error with an execution order when possible."""
        state = self._active_state
        if state is None:
            return
        order_id = safe_int(req_id, -1)
        row, role = self._find_trade_row_for_order(state, order_id)
        symbol = (
            str(row.get("symbol", ""))
            if row is not None
            else self._contract_symbol(contract)
        )
        margin_context = self._active_margin_context
        if margin_context and not symbol:
            symbol = str(margin_context.get("symbol", ""))
        if row is None and symbol not in self._allowed_symbols():
            return
        observed = datetime.now(EASTERN)
        code = safe_int(error_code, 0)
        message = str(error_string or "")
        if (
            row is not None
            and role == "PROTECTIVE_STOP"
            and self._is_benign_filled_order_race(
                row,
                order_id,
                code,
                message,
            )
        ):
            self._record_benign_filled_order_race(
                state,
                row,
                observed,
                order_id=order_id,
                code=code,
                message=message,
            )
            self._persist_active_state(observed)
            return
        if (
            row is not None
            and role == "PROTECTIVE_STOP"
            and self._is_benign_stop_cancel_race(
                row,
                order_id,
                code,
                message,
            )
        ):
            self._record_benign_stop_cancel_race(
                state,
                row,
                observed,
                order_id=order_id,
                code=code,
                message=message,
            )
            self._persist_active_state(observed)
            return
        if row is not None and role == "PROTECTIVE_STOP":
            error_key = f"{order_id}|{code}|{message}"
            handled_errors = set(
                row.get("protective_stop_handled_broker_error_keys", []) or []
            )
            if error_key in handled_errors:
                return
            handled_errors.add(error_key)
            row["protective_stop_handled_broker_error_keys"] = sorted(
                handled_errors
            )
        is_margin_event = bool(
            margin_context
            and symbol == str(margin_context.get("symbol", ""))
            and order_id >= 0
        )
        if is_margin_event:
            margin_context.setdefault("error_codes", []).append(code)
            margin_context.setdefault("error_messages", []).append(message)
        nonfatal_order_warning = code == 10349
        self._event(
            state,
            observed,
            (
                str(margin_context.get("trade_id", ""))
                if is_margin_event
                else str(row.get("trade_id", "")) if row else ""
            ),
            symbol,
            (
                "MARGIN_CHECK_WARNING"
                if is_margin_event and nonfatal_order_warning
                else "IBKR_ORDER_WARNING"
                if nonfatal_order_warning
                else "IBKR_ERROR"
            ),
            order_id if order_id >= 0 else None,
            margin_context.get("quantity") if is_margin_event else None,
            None,
            "NONFATAL_ORDER_WARNING" if nonfatal_order_warning else "ERROR",
            message,
            order_role=role,
            error_code=code,
            error_message=message,
            advanced_reject_message=(
                str(row.get("advanced_reject_message", "") or "") if row else ""
            ),
            candidate_metadata=(
                {
                    "order_action": margin_context.get("order_action"),
                    "order_type": margin_context.get("order_type"),
                    "time_in_force": margin_context.get("time_in_force"),
                }
                if is_margin_event
                else None
            ),
        )
        if row is not None and role == "ENTRY" and code in {201, 202, 321}:
            row["entry_status"] = "Cancelled" if code == 202 else "Rejected"
            if safe_int(row.get("entry_filled_quantity"), 0) <= 0:
                self._mark_terminal_unfilled(
                    state,
                    row,
                    observed,
                    status="CANCELLED" if code == 202 else "REJECTED",
                    message=message or "IBKR rejected or cancelled the entry.",
                )
        if (
            row is not None
            and role == "PROTECTIVE_STOP"
            and not nonfatal_order_warning
        ):
            stop_price = self._number(
                row.get("protective_stop_requested_price")
                or row.get("runner_current_stop")
            )
            quantity = safe_int(row.get("protective_stop_quantity"), 0)
            action = "SELL" if row.get("direction") == "LONG" else "BUY"
            signature = (
                self._protective_stop_signature(action, quantity, stop_price)
                if stop_price is not None and quantity > 0
                else f"ORDER_ID|{order_id}"
            )
            row["protective_stop_broker_status"] = "Rejected"
            self._record_protective_stop_failure(
                state,
                row,
                observed,
                error_code=code,
                error_message=message or "IBKR rejected the protective stop.",
                normalized_stop=stop_price,
                quantity=quantity,
                signature=signature,
                status="STOP_REJECTED",
                protection_still_active=False,
            )
        self._persist_active_state(observed)

    def _persist_active_state(self, observed: datetime) -> None:
        state = self._active_state
        if state is None or self._cycle_state_path is None:
            return
        self._normalize_execution_state(state)
        self._save_state(self._cycle_state_path, state)
        if self._active_output_dir is not None:
            output_timestamp = observed
            state_date = pd.to_datetime(state.get("date"), errors="coerce")
            if not pd.isna(state_date) and state_date.date() != observed.date():
                output_timestamp = datetime.combine(
                    state_date.date(),
                    observed.timetz(),
                )
            self._write_outputs(self._active_output_dir, output_timestamp, state)

    def _find_trade_row_for_order(
        self,
        state: dict[str, Any],
        order_id: int,
    ) -> tuple[dict[str, Any] | None, str | None]:
        mappings = (
            ("entry_order_id", "ENTRY"),
            ("protective_stop_order_id", "PROTECTIVE_STOP"),
            ("target_1_5R_order_id", "TARGET_1_5R"),
            ("target_2R_order_id", "TARGET_2R"),
            ("risk_reduction_order_id", "POST_FILL_RISK_REDUCTION"),
        )
        for row in state.get("trades", {}).values():
            for field_name, role in mappings:
                if safe_int(row.get(field_name), -2) == order_id:
                    return row, role
        return None, None

    @staticmethod
    def _order_role_for_ref(row: dict[str, Any], order_ref: str) -> str:
        if not order_ref:
            return "UNKNOWN"
        if order_ref == str(row.get("broker_entry_ref", "")):
            return "ENTRY"
        if order_ref == str(row.get("broker_stop_ref", "")):
            return "PROTECTIVE_STOP"
        for role, ref in (row.get("broker_exit_refs", {}) or {}).items():
            if order_ref == str(ref):
                return str(role)
        return "UNKNOWN"

    def _cancel_broker_order(
        self,
        ib: Any,
        state: dict[str, Any],
        row: dict[str, Any],
        trade: Any,
        *,
        order_role: str,
        reason: str,
        now: datetime,
    ) -> None:
        """Cancel an order and persist that the cancellation came from the bot."""
        if self._trade_done(trade) or self._normalized_status(self._trade_status(trade)) == "PENDINGCANCEL":
            return
        cancel_key = f"{order_role}|{self._order_id(trade)}"
        if row.get("_cancel_request_key") == cancel_key:
            return
        if (
            order_role == "PROTECTIVE_STOP"
            and self._protective_stop_terminal(row, trade)
        ):
            self._refresh_protective_stop_fill_lifecycle(
                state,
                row,
                trade,
                now,
            )
            return
        row["_pending_bot_cancel_reason"] = reason
        row["_cancel_request_key"] = cancel_key
        self._event_from_trade(
            state,
            now,
            row,
            trade,
            event_type="PENDING_CANCEL",
            order_role=order_role,
            message="Bot requested order cancellation.",
            cancel_source="BOT",
            cancel_reason=reason,
        )
        try:
            ib.cancelOrder(trade.order)
        except Exception as exc:
            row.pop("_pending_bot_cancel_reason", None)
            row.pop("_cancel_request_key", None)
            self.logger.warning("Could not cancel %s order: %s", order_role, exc)
            self._event(
                state,
                now,
                str(row.get("trade_id", "")),
                str(row.get("symbol", "")),
                "CANCEL_REQUEST_FAILED",
                self._order_id(trade),
                None,
                None,
                "ERROR",
                str(exc),
                order_role=order_role,
                error_message=str(exc),
                cancel_source="BOT",
                cancel_reason=reason,
            )

    def _mark_terminal_unfilled(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        now: datetime,
        *,
        status: str,
        message: str,
    ) -> None:
        """Represent a terminal zero-fill entry without stops, targets, or P/L."""
        was_terminal = row.get("status") == "ENTRY_TERMINAL_UNFILLED"
        row.update(
            {
                "entry_filled_quantity": 0,
                "current_position_quantity": 0,
                "initial_stop_order_id": None,
                "protective_stop_order_id": None,
                "protective_stop_quantity": 0,
                "protective_stop_status": None,
                "target_1_5R_price": None,
                "target_1_5R_quantity": 0,
                "target_1_5R_order_id": None,
                "target_2R_price": None,
                "target_2R_quantity": 0,
                "target_2R_order_id": None,
                "runner_quantity": 0,
                "active_risk_dollars": 0.0,
                "gross_realized_pnl": 0.0,
                "commission": safe_float(row.get("commission"), 0.0) or 0.0,
                "net_realized_pnl": 0.0,
                "execution_pnl": 0.0,
                "risk_released": True,
                "trade_allowed": False,
                "status": "ENTRY_TERMINAL_UNFILLED",
                "execution_status": "ENTRY_TERMINAL_UNFILLED",
                "skip_reason": "ENTRY_TERMINAL_UNFILLED",
                "last_updated": now.isoformat(),
            }
        )
        trade_id = str(row.get("trade_id", ""))
        if trade_id:
            state.setdefault("submitted_trade_ids", []).append(trade_id)
            state["submitted_trade_ids"] = sorted(set(state["submitted_trade_ids"]))
            state.setdefault("processed_trade_ids", []).append(trade_id)
            state["processed_trade_ids"] = sorted(set(state["processed_trade_ids"]))
        if not was_terminal:
            bot_cancel_reason = str(row.get("_pending_bot_cancel_reason", "") or "")
            self._event(
                state,
                now,
                trade_id,
                str(row.get("symbol", "")),
                "ENTRY_TERMINAL_UNFILLED",
                row.get("entry_order_id"),
                0,
                None,
                status,
                message,
                order_role="ENTRY",
                filled=0,
                remaining=safe_int(row.get("contracts_requested"), 0),
                cancel_source=(
                    "BOT"
                    if bot_cancel_reason
                    else (
                        "BROKER_OR_UNKNOWN"
                        if status in {"CANCELLED", "APICANCELLED"}
                        else None
                    )
                ),
                cancel_reason=(
                    bot_cancel_reason
                    or ("UNKNOWN" if status in {"CANCELLED", "APICANCELLED"} else None)
                ),
            )

    def _normalize_execution_state(self, state: dict[str, Any]) -> None:
        """Normalize all persisted numeric execution fields at the JSON boundary."""
        state.setdefault("trades", {})
        state.setdefault("events", [])
        state.setdefault("submitted_trade_ids", [])
        state.setdefault("processed_trade_ids", [])
        state.setdefault("blocked_symbols", [])
        integer_zero_fields = {
            "contracts_requested",
            "original_contracts_requested",
            "entry_filled_quantity",
            "original_entry_filled_quantity",
            "current_position_quantity",
            "protective_stop_quantity",
            "target_1_5R_quantity",
            "original_target_1_5R_quantity",
            "remaining_target_1_5R_quantity",
            "target_2R_quantity",
            "original_target_2R_quantity",
            "remaining_target_2R_quantity",
            "runner_quantity",
            "original_runner_quantity",
            "remaining_runner_quantity",
            "runner_stop_updates",
            "retry_count",
            "protective_stop_retry_count",
            "protective_stop_attempt_count",
            "protective_stop_cancel_retry_count",
            "protective_stop_generation",
            "protective_stop_acknowledged_generation",
            "protective_stop_original_quantity",
            "protective_stop_cumulative_filled_quantity",
            "protective_stop_remaining_expected_quantity",
            "protective_stop_external_exit_quantity_baseline",
            "commission_execution_count",
            "risk_compliant_retained_quantity",
            "risk_reduction_quantity",
            "management_allocation_quantity",
            "entry_execution_count",
            "exit_execution_count",
            "execution_fill_count",
            "simulation_quantity",
            "execution_requested_quantity",
            "execution_actual_filled_quantity",
            "execution_retained_quantity",
        }
        integer_optional_fields = {
            "contract_con_id",
            "entry_order_id",
            "entry_perm_id",
            "initial_stop_order_id",
            "protective_stop_order_id",
            "protective_stop_cancel_order_id",
            "target_1_5R_order_id",
            "target_2R_order_id",
            "risk_reduction_order_id",
        }
        float_zero_fields = {
            "gross_realized_pnl",
            "commission",
            "net_realized_pnl",
            "execution_pnl",
            "active_risk_dollars",
        }
        float_optional_fields = {
            "theoretical_signal_price",
            "entry_normalized",
            "stop_normalized",
            "risk_distance",
            "point_value",
            "account_net_liquidation_at_sizing",
            "calculated_trade_risk_budget",
            "calculated_max_open_risk_budget",
            "available_funds_at_sizing",
            "buying_power_at_sizing",
            "excess_liquidity_at_sizing",
            "risk_dollars_per_contract",
            "actual_initial_risk",
            "initial_actual_risk",
            "planned_initial_risk",
            "simulation_planned_entry",
            "simulation_stop",
            "simulation_risk_per_contract",
            "simulation_initial_risk",
            "actual_risk_per_contract",
            "actual_filled_risk_before_resize",
            "actual_retained_initial_risk",
            "execution_planned_entry",
            "execution_actual_weighted_entry",
            "execution_filled_risk_before_resize",
            "execution_actual_retained_initial_risk",
            "risk_reduction_exit_price",
            "entry_average_fill_price",
            "original_entry_fill_price",
            "initial_stop_price",
            "raw_strategy_stop_price",
            "minimum_tick",
            "initial_broker_stop_price",
            "current_active_stop_price",
            "runner_current_stop",
            "entry_slippage_points",
            "entry_slippage_dollars",
            "target_1_5R_price",
            "target_2R_price",
            "actual_risk_points",
            "weighted_average_exit_price",
            "simulation_gross_pnl",
            "simulation_net_pnl",
            "simulation_r",
            "execution_gross_pnl",
            "execution_net_pnl",
            "execution_r",
            "execution_minus_simulation_pnl",
            "execution_minus_simulation_r",
            "signal_detection_latency_seconds",
            "signal_to_first_seen_seconds",
            "first_seen_to_valid_seconds",
            "signal_to_valid_seconds",
            "signal_to_order_submit_seconds",
        }
        for trade_id, row in state["trades"].items():
            for key in integer_zero_fields:
                row[key] = self._normalized_int_field(row, key, 0, trade_id)
            for key in integer_optional_fields:
                value = row.get(key)
                row[key] = (
                    None
                    if not self._has_numeric_text(value) or safe_float(value, None) is None
                    else safe_int(value, 0)
                )
            for key in float_zero_fields:
                row[key] = self._normalized_float_field(row, key, 0.0, trade_id)
            for key in float_optional_fields:
                row[key] = self._normalized_float_field(row, key, None, trade_id)
            row["broker_protection_active"] = bool(
                row.get("broker_protection_active", False)
            )
            row["post_fill_risk_check_completed"] = bool(
                row.get("post_fill_risk_check_completed", False)
            )
            row["protective_stop_reconciliation_pending"] = bool(
                row.get("protective_stop_reconciliation_pending", False)
            )
            row["protective_stop_correction_pending"] = bool(
                row.get("protective_stop_correction_pending", False)
            )
            row["protective_stop_fill_exec_ids"] = sorted(
                {
                    str(value)
                    for value in (
                        row.get("protective_stop_fill_exec_ids", []) or []
                    )
                    if str(value)
                }
            )
            row["management_valid"] = row.get("management_valid") is not False
            if not row.get("execution_quality_status"):
                row["execution_quality_status"] = "EXECUTION_VALID"
            if row.get("management_invalid_reason") is None:
                row["management_invalid_reason"] = ""
            if not row.get("original_contracts_requested"):
                row["original_contracts_requested"] = row["contracts_requested"]
            if not row.get("original_entry_filled_quantity"):
                row["original_entry_filled_quantity"] = row[
                    "entry_filled_quantity"
                ]
            if row.get("initial_actual_risk") is None:
                row["initial_actual_risk"] = row.get("actual_initial_risk")
        self._recover_execution_history_from_events(state)
        self._classify_historical_protection_failures(state)
        for row in state["trades"].values():
            self._recompute_execution_accounting(row)
            self._initialize_actual_management(row)
            self._refresh_net_execution_pnl(row)

    def _classify_historical_protection_failures(
        self,
        state: dict[str, Any],
    ) -> None:
        """Recover immutable fills and quality flags from persisted broker events."""
        events_by_trade: dict[str, list[dict[str, Any]]] = {}
        for event in state.get("events", []):
            trade_id = str(event.get("trade_id", "") or "")
            if trade_id:
                events_by_trade.setdefault(trade_id, []).append(event)
        for trade_id, row in state.get("trades", {}).items():
            events = events_by_trade.get(str(trade_id), [])
            self._classify_legacy_entry_anomaly(row, events)
            if row.get("execution_anomaly_reasons"):
                self._mark_management_invalid(row, row["execution_anomaly_reasons"][-1])
            entry_filled = max(
                (
                    safe_int(event.get("filled"), 0)
                    for event in events
                    if event.get("order_role") == "ENTRY"
                ),
                default=0,
            )
            if entry_filled > safe_int(row.get("original_entry_filled_quantity"), 0):
                row["entry_filled_quantity"] = entry_filled
                row["original_entry_filled_quantity"] = entry_filled
                self._initialize_actual_management(row)
            cancel_event = next(
                (
                    event
                    for event in reversed(events)
                    if event.get("event_type")
                    in {"PENDING_CANCEL", "PROTECTIVE_STOP_CANCEL_REQUESTED"}
                    and event.get("order_role") == "PROTECTIVE_STOP"
                    and str(event.get("cancel_source", "") or "") == "BOT"
                    and str(event.get("cancel_reason", "") or "")
                ),
                None,
            )
            if (
                cancel_event is not None
                and safe_int(row.get("current_position_quantity"), 0) == 0
                and self._protective_stop_fill_total(row) == 0
                and safe_int(cancel_event.get("order_id"), -1)
                == safe_int(row.get("protective_stop_order_id"), -2)
            ):
                requested_at = pd.to_datetime(
                    cancel_event.get("timestamp"), errors="coerce"
                )
                deadline = None
                if not pd.isna(requested_at):
                    deadline = (
                        requested_at
                        + pd.Timedelta(
                            seconds=float(
                                self.config.futures_orb_protective_stop_cancel_ack_timeout_seconds
                            )
                        )
                    ).isoformat()
                row.update(
                    {
                        "protective_stop_cancel_order_id": safe_int(
                            cancel_event.get("order_id"), -1
                        ),
                        "protective_stop_cancel_reason": cancel_event.get(
                            "cancel_reason"
                        ),
                        "protective_stop_cancel_source": "BOT",
                        "protective_stop_cancel_requested_at": cancel_event.get(
                            "timestamp"
                        ),
                        "protective_stop_cancel_deadline": (
                            row.get("protective_stop_cancel_deadline") or deadline
                        ),
                        "protective_stop_cancel_retry_count": max(
                            1,
                            safe_int(
                                row.get("protective_stop_cancel_retry_count"), 0
                            ),
                        ),
                    }
                )
                if (
                    self._normalized_status(row.get("protective_stop_status"))
                    == "STOPCANCELREQUESTED"
                    or self._normalized_status(
                        row.get("protective_stop_broker_status")
                    )
                    in PROTECTIVE_STOP_CANCEL_PENDING_BROKER_STATUSES
                ):
                    row["protective_stop_status"] = "STOP_CANCEL_PENDING"
            protection_failed = any(
                (
                    event.get("order_role") == "PROTECTIVE_STOP"
                    and safe_int(event.get("error_code"), 0) == 110
                )
                or event.get("event_type")
                == "CRITICAL_PROTECTIVE_STOP_FAILURE"
                for event in events
            )
            explicit_rejection = any(
                event.get("order_role") == "PROTECTIVE_STOP"
                and safe_int(event.get("error_code"), 0)
                in {110, 201, 202, 321}
                for event in events
            )
            successful_stop_exit = self._historical_successful_protective_exit(
                row
            )
            successful_stop_retirement = (
                self._historical_successful_protective_retirement(row, events)
            )
            if successful_stop_retirement:
                cancel_event = next(
                    (
                        event
                        for event in events
                        if event.get("event_type")
                        in {"PENDING_CANCEL", "PROTECTIVE_STOP_CANCEL_REQUESTED"}
                        and str(event.get("cancel_source", "") or "") == "BOT"
                    ),
                    {},
                )
                terminal_event = next(
                    (
                        event
                        for event in events
                        if (
                            event.get("event_type")
                            in {"CANCELLED", "PROTECTIVE_STOP_CANCELLED"}
                            or safe_int(event.get("error_code"), 0) == 202
                            or self._normalized_status(event.get("status"))
                            in PROTECTIVE_STOP_CANCELLED_BROKER_STATUSES
                        )
                    ),
                    {},
                )
                row.update(
                    {
                        "protective_stop_status": "STOP_CANCELLED",
                        "protective_stop_broker_status": "Cancelled",
                        "protective_stop_quantity": 0,
                        "protective_stop_remaining_expected_quantity": 0,
                        "broker_protection_active": False,
                        "protective_stop_reconciliation_pending": False,
                        "protective_stop_reconciliation_required": False,
                        "protective_stop_cancel_order_id": row.get(
                            "protective_stop_order_id"
                        ),
                        "protective_stop_cancel_reason": (
                            cancel_event.get("cancel_reason")
                            or "POSITION_ALREADY_FLAT"
                        ),
                        "protective_stop_cancel_source": "BOT",
                        "protective_stop_cancel_requested_at": cancel_event.get(
                            "timestamp"
                        ),
                        "protective_stop_cancelled_at": terminal_event.get(
                            "timestamp"
                        ),
                        "protective_stop_cancel_ack_source": (
                            "HISTORICAL_EVENT_RECONSTRUCTION"
                        ),
                        "protective_stop_cancel_retry_count": max(
                            1,
                            safe_int(
                                row.get("protective_stop_cancel_retry_count"), 0
                            ),
                        ),
                    }
                )
                if self._historical_target_exit_closed_trade(row):
                    row["status"] = "CLOSED_BY_TARGET"
                    row["execution_status"] = "CLOSED_BY_TARGET"
                if row.get("management_invalid_reason") in {
                    "PROTECTIVE_STOP_FAILURE",
                    "ORPHAN_STOP_CANCEL_FAILURE",
                }:
                    row["management_valid"] = True
                    row["management_invalid_reason"] = ""
                    row["execution_quality_status"] = "EXECUTION_VALID"
                protection_failed = False
            elif successful_stop_exit and not explicit_rejection:
                stop_fills = self._protective_stop_fill_records(row)
                stop_fill_quantity = sum(
                    safe_int(record.get("quantity"), 0)
                    for record in stop_fills.values()
                )
                row.update(
                    {
                        "protective_stop_status": "STOP_FILLED",
                        "protective_stop_broker_status": "Filled",
                        "protective_stop_original_quantity": max(
                            safe_int(
                                row.get("protective_stop_original_quantity"), 0
                            ),
                            stop_fill_quantity,
                        ),
                        "protective_stop_cumulative_filled_quantity": (
                            stop_fill_quantity
                        ),
                        "protective_stop_remaining_expected_quantity": 0,
                        "protective_stop_fill_exec_ids": sorted(stop_fills),
                        "protective_stop_quantity": 0,
                        "broker_protection_active": False,
                        "protective_stop_reconciliation_pending": False,
                        "protective_stop_reconciliation_required": False,
                    }
                )
                if row.get("management_invalid_reason") == "PROTECTIVE_STOP_FAILURE":
                    row["management_valid"] = True
                    row["management_invalid_reason"] = ""
                    row["execution_quality_status"] = "EXECUTION_VALID"
                protection_failed = False
            if protection_failed:
                self._mark_management_invalid(row, "PROTECTIVE_STOP_FAILURE")
            if row.get("execution_anomaly_reasons"):
                self._mark_management_invalid(row, row["execution_anomaly_reasons"][-1])

    def _classify_legacy_entry_anomaly(
        self, row: dict[str, Any], events: list[dict[str, Any]],
    ) -> None:
        """Derive legacy false-ack failures only when the audit proves the race."""
        if not events or safe_int(row.get("current_position_quantity"), 0) != 0:
            return
        recorded = row.get("execution_fills_by_exec_id") or {}
        emergency = sum(
            safe_int(fill.get("quantity"), 0) for fill in recorded.values()
            if fill.get("order_role") == "UNPROTECTED_ENTRY_EXIT"
        )
        if not emergency:
            return
        confirmed = any(
            event.get("event_type") == "PROTECTIVE_STOP_UNCONFIRMED"
            and (match := re.search(
                r"requested_quantity=(\d+); requested_stop=([\d.]+); "
                r"broker_quantity=(\d+); broker_stop=([\d.]+); "
                r"broker_status=(PreSubmitted|Submitted); reconciliation_error=NONE",
                str(event.get("message", "")),
            ))
            and match[1] == match[3] and float(match[2]) == float(match[4])
            and int(match[1]) < safe_int(row.get("original_entry_filled_quantity"), 0)
            for event in events
        )
        if not confirmed:
            return
        reasons = list(row.get("execution_anomaly_reasons") or ())
        for reason in (
            "PARTIAL_ENTRY_PROTECTION_SYNC_FAILURE",
            *(
                ["PROTECTIVE_STOP_OVERCOVERAGE"] if any(
                    event.get("event_type") == "CRITICAL_POSITION_STOP_MISMATCH"
                    and any(tag in str(event.get("message", "")) for tag in (
                        "reason=BROKER_RECONCILIATION;", "reason=PARTIAL_EXIT;",
                    ))
                    for event in events
                ) else []
            ),
        ):
            if reason not in reasons:
                reasons.append(reason)
        row["execution_anomaly_reasons"] = reasons
        reduction = sum(
            safe_int(fill.get("quantity"), 0) for fill in recorded.values()
            if str(fill.get("order_role", "")).startswith("POST_FILL_RISK")
        )
        retained = max(
            0, safe_int(row.get("original_entry_filled_quantity"), 0) - emergency - reduction
        )
        row["risk_compliant_retained_quantity"] = retained
        row["post_fill_risk_check_completed"] = True
        if row.get("management_invalid_reason") == "POST_FILL_NO_COMPLIANT_QUANTITY":
            row["management_invalid_reason"] = "PARTIAL_ENTRY_PROTECTION_SYNC_FAILURE"

    def _historical_successful_protective_retirement(
        self,
        row: dict[str, Any],
        events: list[dict[str, Any]],
    ) -> bool:
        """Prove target/other exit closure followed by expected stop retirement."""
        records = list(
            (row.get("execution_fills_by_exec_id", {}) or {}).values()
        )
        entry_quantity = sum(
            safe_int(record.get("quantity"), 0)
            for record in records
            if str(record.get("order_role", "")) == "ENTRY"
        )
        non_stop_exit_quantity = sum(
            safe_int(record.get("quantity"), 0)
            for record in records
            if str(record.get("order_role", "")) not in {
                "",
                "ENTRY",
                "PROTECTIVE_STOP",
            }
        )
        stop_quantity = sum(
            safe_int(record.get("quantity"), 0)
            for record in records
            if str(record.get("order_role", "")) == "PROTECTIVE_STOP"
        )
        expected_entry = max(
            entry_quantity,
            safe_int(row.get("original_entry_filled_quantity"), 0),
            safe_int(row.get("entry_filled_quantity"), 0),
        )
        cancel_index = next(
            (
                index
                for index, event in enumerate(events)
                if event.get("event_type")
                in {"PENDING_CANCEL", "PROTECTIVE_STOP_CANCEL_REQUESTED"}
                and event.get("order_role") == "PROTECTIVE_STOP"
                and str(event.get("cancel_source", "") or "") == "BOT"
                and str(event.get("cancel_reason", "") or "")
            ),
            None,
        )
        if cancel_index is None:
            return False
        stop_was_active = any(
            index < cancel_index
            and event.get("event_type") == "PROTECTIVE_STOP_ACTIVE"
            for index, event in enumerate(events)
        )
        cancellation_confirmed = any(
            index >= cancel_index
            and event.get("order_role") == "PROTECTIVE_STOP"
            and (
                event.get("event_type")
                in {"CANCELLED", "PROTECTIVE_STOP_CANCELLED"}
                or safe_int(event.get("error_code"), 0) == 202
                or self._normalized_status(event.get("status"))
                in PROTECTIVE_STOP_CANCELLED_BROKER_STATUSES
            )
            for index, event in enumerate(events)
        )
        real_failure = any(
            event.get("order_role") == "PROTECTIVE_STOP"
            and index < cancel_index
            and (
                safe_int(event.get("error_code"), 0) in {110, 201, 202, 321}
                or event.get("event_type")
                == "CRITICAL_PROTECTIVE_STOP_FAILURE"
            )
            for index, event in enumerate(events)
        ) or any(
            event.get("order_role") == "PROTECTIVE_STOP"
            and index >= cancel_index
            and safe_int(event.get("error_code"), 0) not in {0, 10148, 202}
            for index, event in enumerate(events)
        )
        return bool(
            expected_entry > 0
            and non_stop_exit_quantity == expected_entry
            and stop_quantity == 0
            and safe_int(row.get("current_position_quantity"), 0) == 0
            and stop_was_active
            and cancellation_confirmed
            and not real_failure
        )

    @staticmethod
    def _historical_target_exit_closed_trade(row: dict[str, Any]) -> bool:
        """Return whether immutable fills prove the entire exit came from targets."""
        records = list(
            (row.get("execution_fills_by_exec_id", {}) or {}).values()
        )
        entry_quantity = sum(
            safe_int(record.get("quantity"), 0)
            for record in records
            if str(record.get("order_role", "")) == "ENTRY"
        )
        target_quantity = sum(
            safe_int(record.get("quantity"), 0)
            for record in records
            if str(record.get("order_role", "")).startswith("TARGET_")
        )
        other_exit_quantity = sum(
            safe_int(record.get("quantity"), 0)
            for record in records
            if str(record.get("order_role", "")) not in {"", "ENTRY"}
            and not str(record.get("order_role", "")).startswith("TARGET_")
        )
        return bool(
            entry_quantity > 0
            and target_quantity == entry_quantity
            and other_exit_quantity == 0
        )

    @staticmethod
    def _historical_successful_protective_exit(row: dict[str, Any]) -> bool:
        """Prove a flat protective exit from immutable execution records."""
        records = list(
            (row.get("execution_fills_by_exec_id", {}) or {}).values()
        )
        entry_quantity = sum(
            safe_int(record.get("quantity"), 0)
            for record in records
            if str(record.get("order_role", "")) == "ENTRY"
        )
        exit_quantity = sum(
            safe_int(record.get("quantity"), 0)
            for record in records
            if str(record.get("order_role", "")) not in {"", "ENTRY"}
        )
        stop_quantity = sum(
            safe_int(record.get("quantity"), 0)
            for record in records
            if str(record.get("order_role", "")) == "PROTECTIVE_STOP"
        )
        expected_entry = max(
            entry_quantity,
            safe_int(row.get("original_entry_filled_quantity"), 0),
            safe_int(row.get("entry_filled_quantity"), 0),
        )
        return bool(
            expected_entry > 0
            and stop_quantity > 0
            and exit_quantity == expected_entry
            and safe_int(row.get("current_position_quantity"), 0) == 0
            and str(row.get("status", "")).startswith("CLOSED_STOP_FILLED")
        )

    def _recover_execution_history_from_events(
        self,
        state: dict[str, Any],
    ) -> None:
        """Recover derived fill and commission state from persisted raw events once."""
        if state.get("execution_history_recovered_from_events"):
            return
        trades = state.get("trades", {})
        for event in state.get("events", []):
            if event.get("event_type") != "COMMISSION_REPORT":
                continue
            trade_id = str(event.get("trade_id", "") or "")
            row = trades.get(trade_id)
            if row is None:
                continue
            exec_id = str(event.get("exec_id", "") or "").strip()
            if not exec_id:
                message = str(event.get("message", "") or "")
                match = re.search(r"execution\s+(.+?)\.?$", message)
                exec_id = match.group(1).rstrip(".") if match else ""
            quantity = safe_int(event.get("quantity"), 0)
            price = safe_float(event.get("price"), None)
            if exec_id and quantity > 0 and price is not None:
                records = dict(row.get("execution_fills_by_exec_id", {}) or {})
                records[exec_id] = {
                    "exec_id": exec_id,
                    "order_id": safe_int(event.get("order_id"), 0),
                    "perm_id": safe_int(event.get("perm_id"), 0),
                    "order_ref": "",
                    "order_role": str(event.get("order_role", "") or ""),
                    "side": "",
                    "quantity": quantity,
                    "price": price,
                    "timestamp": str(event.get("timestamp", "") or ""),
                    "source": "RECOVERED_RAW_EVENT",
                }
                row["execution_fills_by_exec_id"] = records
            commission = safe_float(event.get("commission"), None)
            if not exec_id or commission is None or commission < 0:
                continue
            reports = dict(row.get("commission_reports_by_exec_id", {}) or {})
            prior = safe_float(reports.get(exec_id), None)
            if (
                prior is not None
                and prior > 0
                and math.isclose(commission, 0.0, abs_tol=1e-9)
            ):
                continue
            if prior is None or not math.isclose(prior, commission, abs_tol=1e-9):
                reports[exec_id] = commission
                row["commission_reports_by_exec_id"] = reports
        for row in trades.values():
            reports = dict(row.get("commission_reports_by_exec_id", {}) or {})
            row["commission"] = sum(
                safe_float(value, 0.0) or 0.0 for value in reports.values()
            )
            row["commission_execution_count"] = len(reports)
        state["execution_history_recovered_from_events"] = True

    def _normalized_int_field(
        self,
        row: dict[str, Any],
        key: str,
        default: int,
        trade_id: str,
    ) -> int:
        raw = row.get(key)
        normalized = safe_int(raw, default)
        if self._has_numeric_text(raw) and safe_float(raw, None) is None:
            self.logger.warning(
                "Normalized malformed execution integer %s=%r for %s.",
                key,
                raw,
                trade_id,
            )
        return normalized

    def _normalized_float_field(
        self,
        row: dict[str, Any],
        key: str,
        default: float | None,
        trade_id: str,
    ) -> float | None:
        raw = row.get(key)
        normalized = safe_float(raw, default)
        if self._has_numeric_text(raw) and safe_float(raw, None) is None:
            self.logger.warning(
                "Normalized malformed execution number %s=%r for %s.",
                key,
                raw,
                trade_id,
            )
        return normalized

    def _update_latency_fields(self, row: dict[str, Any]) -> None:
        row["signal_detection_latency_seconds"] = self._seconds_between(
            row.get("signal_confirmed_time"), row.get("signal_detected_time")
        )
        row["signal_to_first_seen_seconds"] = self._seconds_between(
            row.get("signal_confirmed_time"), row.get("candidate_first_seen_time")
        )
        row["first_seen_to_valid_seconds"] = self._seconds_between(
            row.get("candidate_first_seen_time"), row.get("candidate_first_valid_time")
        )
        row["signal_to_valid_seconds"] = self._seconds_between(
            row.get("signal_confirmed_time"), row.get("candidate_first_valid_time")
        )
        row["signal_to_order_submit_seconds"] = self._seconds_between(
            row.get("signal_confirmed_time"),
            row.get("entry_submission_time") or row.get("order_submit_time"),
        )
        row["pre_order_processing_seconds"] = self._seconds_between(
            row.get("execution_evaluated_time"), row.get("order_submit_time")
        )
        row["entry_submission_delay_seconds"] = self._seconds_between(
            row.get("signal_confirmed_time"), row.get("order_submit_time")
        )
        row["time_to_first_fill_seconds"] = self._seconds_between(
            row.get("order_submit_time"), row.get("first_fill_time")
        )
        row["time_to_final_fill_seconds"] = self._seconds_between(
            row.get("order_submit_time"), row.get("final_fill_time")
        )

    @staticmethod
    def _seconds_between(start: Any, end: Any) -> float | None:
        start_time = pd.to_datetime(start, errors="coerce")
        end_time = pd.to_datetime(end, errors="coerce")
        if pd.isna(start_time) or pd.isna(end_time):
            return None
        if start_time.tzinfo is None:
            start_time = start_time.tz_localize(EASTERN)
        if end_time.tzinfo is None:
            end_time = end_time.tz_localize(EASTERN)
        return (end_time.tz_convert(EASTERN) - start_time.tz_convert(EASTERN)).total_seconds()

    @staticmethod
    def _timestamp_text(value: Any) -> str | None:
        if value is None or value is pd.NA or (isinstance(value, str) and not value.strip()):
            return None
        timestamp = pd.to_datetime(value, errors="coerce")
        if pd.isna(timestamp):
            return None
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(EASTERN)
        else:
            timestamp = timestamp.tz_convert(EASTERN)
        return timestamp.isoformat()

    @staticmethod
    def _normalized_status(value: Any) -> str:
        if value is None or value is pd.NA:
            return ""
        return str(value).replace("_", "").replace(" ", "").upper()

    @staticmethod
    def _has_numeric_text(value: Any) -> bool:
        if value is None or value is pd.NA:
            return False
        return not isinstance(value, str) or bool(value.strip())

    def _load_state(self, path: Path, now: datetime) -> dict[str, Any]:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                self.logger.error("Execution state could not be loaded safely: %s", exc)
        return {
            "date": now.date().isoformat(),
            "trades": {},
            "submitted_trade_ids": [],
            "processed_trade_ids": [],
            "blocked_symbols": [],
            "events": [],
            "reconciliation_ok": False,
        }

    def _restore_prior_session_positions(
        self, state: dict[str, Any], orders: list[Any], positions: list[Any], now: datetime,
    ) -> None:
        """Recover a prior trade only when an exact broker identity is still open."""
        if self._cycle_state_path is None:
            return
        account = self.config.expected_ibkr_paper_account
        refs = {
            str(getattr(item.order, "orderRef", "") or "")
            for item in orders if getattr(item.order, "account", None) == account
        } - {""}
        identities = {
            (safe_int(getattr(item.contract, "conId", None), 0), item.position > 0)
            for item in positions if item.account == account and item.position
        } - {(0, True), (0, False)}
        if not refs and not identities:
            return
        output_dir = self._cycle_state_path.parent
        prefix = self.config.daily_output_folder_prefix
        folders = (
            output_dir.parent.glob(f"{prefix}_????????")
            if self.config.use_daily_output_folders else (output_dir,)
        )
        previous = max(
            (path for day in folders
             for path in day.glob("futures_orb_execution_state_????????.json")
             if path.stem.rsplit("_", 1)[-1] < f"{now:%Y%m%d}"),
            key=lambda path: path.name, default=None,
        )
        if previous is None:
            return
        prior = self._load_state(previous, now)
        for trade_id, row in prior.get("trades", {}).items():
            if trade_id in state["trades"] or not row.get("entry_submitted"):
                continue
            managed_refs = {
                row.get("broker_stop_ref"), row.get("broker_entry_ref"),
                *(row.get("broker_exit_refs") or {}).values(),
            }
            expected = (safe_int(row.get("contract_con_id"), 0), row.get("direction") == "LONG")
            if not (refs & managed_refs or (
                expected in identities and safe_int(row.get("current_position_quantity"), 0) > 0
            )):
                continue
            row["carried_from_session"] = row.get("date") or prior.get("date")
            row["_carry_in_gross"] = safe_float(row.get("gross_realized_pnl"), 0.0)
            row["_carry_in_commission"] = safe_float(row.get("commission"), 0.0)
            state["trades"][trade_id] = row

    def _save_state(self, path: Path, state: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
        os.replace(temporary, path)

    def _save_state_for_cycle(self, state: dict[str, Any], now: datetime) -> None:
        path = self._cycle_state_path
        if path is None:
            output_dir = dated_output_dir(self.config.output_dir, now)
            path = output_dir / f"futures_orb_execution_state_{now:%Y%m%d}.json"
        self._save_state(path, state)

    def _apply_realized_pnl(self, row: dict[str, Any], quantity: int, price: float) -> None:
        """Legacy fallback for state that has no execution-level fill records."""
        entry = safe_float(row.get("entry_average_fill_price"), 0.0) or 0.0
        point_value = safe_float(row.get("point_value"), 0.0) or 0.0
        points = price - entry if row["direction"] == "LONG" else entry - price
        row["gross_realized_pnl"] = (
            safe_float(row.get("gross_realized_pnl"), 0.0) or 0.0
        ) + points * point_value * quantity
        self._refresh_net_execution_pnl(row)
        simulation = self._number(row.get("simulation_pnl"))
        row["execution_minus_simulation"] = row["execution_pnl"] - simulation if simulation is not None else None

    def _record_execution_fill(
        self,
        row: dict[str, Any],
        fill: Any,
        *,
        order_role: str,
    ) -> bool:
        """Store one real broker execution exactly once by IBKR execId."""
        execution = getattr(fill, "execution", None)
        exec_id = str(getattr(execution, "execId", "") or "").strip()
        quantity = safe_int(getattr(execution, "shares", None), 0)
        price = safe_float(getattr(execution, "price", None), None)
        if not exec_id or quantity <= 0 or price is None:
            return False
        fill_contract = getattr(fill, "contract", None)
        if fill_contract is not None and not self._matches_contract(row, fill_contract):
            return False
        order_id = safe_int(getattr(execution, "orderId", None), 0)
        records = dict(row.get("execution_fills_by_exec_id", {}) or {})
        for key, record in list(records.items()):
            if (
                str(record.get("source", "")) == "ORDER_STATUS_FALLBACK"
                and safe_int(record.get("order_id"), -1) == order_id
                and str(record.get("order_role", "")) == order_role
            ):
                records.pop(key, None)
        record = {
            "exec_id": exec_id,
            "order_id": order_id,
            "perm_id": safe_int(getattr(execution, "permId", None), 0),
            "order_ref": str(getattr(execution, "orderRef", "") or ""),
            "order_role": order_role,
            "side": str(getattr(execution, "side", "") or ""),
            "quantity": quantity,
            "price": price,
            "timestamp": self._fill_time_text(fill),
            "source": "IBKR_EXECUTION",
        }
        if records.get(exec_id) == record:
            return False
        records[exec_id] = record
        row["execution_fills_by_exec_id"] = records
        return True

    def _capture_trade_execution_fills(
        self,
        row: dict[str, Any],
        trade: Any,
        *,
        order_role: str,
    ) -> bool:
        """Capture real fills, with one replaceable order-level test fallback."""
        before = dict(row.get("execution_fills_by_exec_id", {}) or {})
        fills = list(getattr(trade, "fills", []) or [])
        for fill in fills:
            self._record_execution_fill(row, fill, order_role=order_role)
        order_id = self._order_id(trade)
        total_filled = self._filled_quantity(trade)
        records = dict(row.get("execution_fills_by_exec_id", {}) or {})
        real_quantity = sum(
            safe_int(record.get("quantity"), 0)
            for record in records.values()
            if str(record.get("source", "")) == "IBKR_EXECUTION"
            and safe_int(record.get("order_id"), -1) == safe_int(order_id, -2)
            and str(record.get("order_role", "")) == order_role
        )
        synthetic_id = f"ORDER_STATUS_FALLBACK|{order_id}|{order_role}"
        missing_quantity = max(0, total_filled - real_quantity)
        if missing_quantity <= 0:
            records.pop(synthetic_id, None)
        else:
            average_price = self._average_fill_price(trade)
            if average_price is not None:
                records[synthetic_id] = {
                    "exec_id": synthetic_id,
                    "order_id": order_id,
                    "perm_id": self._perm_id(trade),
                    "order_ref": str(
                        getattr(getattr(trade, "order", None), "orderRef", "")
                        or ""
                    ),
                    "order_role": order_role,
                    "side": str(
                        getattr(getattr(trade, "order", None), "action", "")
                        or ""
                    ),
                    "quantity": missing_quantity,
                    "price": average_price,
                    "timestamp": self._latest_fill_time(trade, datetime.now(EASTERN)),
                    "source": "ORDER_STATUS_FALLBACK",
                }
        row["execution_fills_by_exec_id"] = records
        return records != before

    @staticmethod
    def _remaining_position_from_execution_ledger(
        row: dict[str, Any],
    ) -> int | None:
        """Derive open quantity from immutable entry and exit execution records."""
        records = list((row.get("execution_fills_by_exec_id", {}) or {}).values())
        entry_quantity = sum(
            safe_int(record.get("quantity"), 0)
            for record in records
            if str(record.get("order_role", "")) == "ENTRY"
        )
        original_quantity = max(
            safe_int(row.get("original_entry_filled_quantity"), 0),
            safe_int(row.get("entry_filled_quantity"), 0),
            entry_quantity,
        )
        if original_quantity <= 0:
            return None
        entry_sides = {"BOT", "BUY"} if row.get("direction") == "LONG" else {"SLD", "SELL"}
        exit_quantity = sum(
            safe_int(record.get("quantity"), 0)
            * (-1 if str(record.get("side", "")).upper() in entry_sides else 1)
            for record in records
            if str(record.get("order_role", "")) not in {"", "ENTRY"}
        )
        return max(0, original_quantity - exit_quantity)

    def _recompute_execution_accounting(self, row: dict[str, Any]) -> None:
        """Rebuild aggregate entry price and realized P&L from execution fills."""
        records = list((row.get("execution_fills_by_exec_id", {}) or {}).values())
        valid_records = [
            record
            for record in records
            if safe_int(record.get("quantity"), 0) > 0
            and safe_float(record.get("price"), None) is not None
        ]
        entries = [
            record
            for record in valid_records
            if str(record.get("order_role", "")) == "ENTRY"
        ]
        exits = [
            record
            for record in valid_records
            if str(record.get("order_role", "")) not in {"", "ENTRY"}
        ]
        entry_quantity = sum(safe_int(record.get("quantity"), 0) for record in entries)
        if entry_quantity > 0:
            weighted_entry = sum(
                (safe_float(record.get("price"), 0.0) or 0.0)
                * safe_int(record.get("quantity"), 0)
                for record in entries
            ) / entry_quantity
            row["entry_average_fill_price"] = weighted_entry
            row["execution_actual_weighted_entry"] = weighted_entry
            row["original_entry_fill_price"] = weighted_entry
            row["entry_filled_quantity"] = max(
                safe_int(row.get("entry_filled_quantity"), 0),
                entry_quantity,
            )
            row["execution_actual_filled_quantity"] = max(
                safe_int(row.get("execution_actual_filled_quantity"), 0),
                entry_quantity,
            )
            row["original_entry_filled_quantity"] = max(
                safe_int(row.get("original_entry_filled_quantity"), 0),
                entry_quantity,
            )
        else:
            weighted_entry = self._number(row.get("entry_average_fill_price"))

        exit_quantity = sum(safe_int(record.get("quantity"), 0) for record in exits)
        weighted_exit = (
            sum(
                (safe_float(record.get("price"), 0.0) or 0.0)
                * safe_int(record.get("quantity"), 0)
                for record in exits
            )
            / exit_quantity
            if exit_quantity > 0
            else None
        )
        point_value = safe_float(row.get("point_value"), 0.0) or 0.0
        gross = safe_float(row.get("gross_realized_pnl"), 0.0) or 0.0
        if exits:
            gross = 0.0
        if exits and weighted_entry is not None and point_value > 0:
            for record in exits:
                price = safe_float(record.get("price"), 0.0) or 0.0
                quantity = safe_int(record.get("quantity"), 0)
                points = (
                    price - weighted_entry
                    if row.get("direction") == "LONG"
                    else weighted_entry - price
                )
                gross += points * point_value * quantity
        row.update(
            {
                "entry_execution_count": len(entries),
                "exit_execution_count": len(exits),
                "execution_fill_count": len(valid_records),
                "weighted_average_exit_price": weighted_exit,
                "gross_realized_pnl": gross,
                "execution_gross_pnl": gross,
            }
        )
        self._refresh_net_execution_pnl(row)

        signature = (
            len(entries),
            len(exits),
            round(gross, 8),
            round(safe_float(row.get("commission"), 0.0) or 0.0, 8),
        )
        if tuple(row.get("_last_execution_reconciliation_signature", ())) != signature:
            row["_last_execution_reconciliation_signature"] = list(signature)
            self.logger.info(
                "TRADE EXECUTION RECONCILIATION: entry_execution_count=%s; "
                "exit_execution_count=%s; weighted_average_entry=%s; "
                "gross_realized_pnl=%s; commission=%s; net_realized_pnl=%s; "
                "actual_initial_risk=%s; execution_r=%s",
                len(entries),
                len(exits),
                weighted_entry,
                row.get("gross_realized_pnl"),
                row.get("commission"),
                row.get("net_realized_pnl"),
                row.get("actual_retained_initial_risk"),
                row.get("execution_r"),
            )

    @staticmethod
    def _weighted_execution_price_for_order(
        row: dict[str, Any],
        order_id: Any,
        order_role: str,
    ) -> float | None:
        records = [
            record
            for record in (row.get("execution_fills_by_exec_id", {}) or {}).values()
            if safe_int(record.get("order_id"), -1) == safe_int(order_id, -2)
            and str(record.get("order_role", "")) == order_role
        ]
        quantity = sum(safe_int(record.get("quantity"), 0) for record in records)
        if quantity <= 0:
            return None
        return sum(
            (safe_float(record.get("price"), 0.0) or 0.0)
            * safe_int(record.get("quantity"), 0)
            for record in records
        ) / quantity

    def _apply_commission_report(
        self,
        state: dict[str, Any],
        row: dict[str, Any],
        fill: Any,
        report: Any,
        now: datetime,
        *,
        order_role: str,
    ) -> None:
        """Associate one asynchronous IBKR commission with its execution ID."""
        if not row or fill is None or report is None:
            return
        execution = getattr(fill, "execution", None)
        exec_id = str(getattr(execution, "execId", "") or "").strip()
        commission = parse_ibkr_margin_value(getattr(report, "commission", None))
        if not exec_id or commission is None or commission < 0:
            return
        self._record_execution_fill(row, fill, order_role=order_role)
        reports = dict(row.get("commission_reports_by_exec_id", {}) or {})
        prior = safe_float(reports.get(exec_id), None)
        if prior is not None and prior > 0 and math.isclose(commission, 0.0, abs_tol=1e-9):
            self._recompute_execution_accounting(row)
            return
        if prior is not None and math.isclose(prior, commission, abs_tol=1e-9):
            self._recompute_execution_accounting(row)
            return
        reports[exec_id] = commission
        row["commission_reports_by_exec_id"] = reports
        row["commission"] = sum(
            safe_float(value, 0.0) or 0.0 for value in reports.values()
        )
        row["commission_execution_count"] = len(reports)
        row["commission_currency"] = str(
            getattr(report, "currency", "") or row.get("commission_currency") or ""
        )
        self._recompute_execution_accounting(row)
        if math.isclose(commission, 0.0, abs_tol=1e-9):
            return
        self._event(
            state,
            now,
            str(row.get("trade_id", "")),
            str(row.get("symbol", "")),
            "COMMISSION_REPORT",
            getattr(execution, "orderId", None),
            getattr(execution, "shares", None),
            getattr(execution, "price", None),
            "RECORDED" if prior is None else "UPDATED",
            f"Commission {commission} recorded for execution {exec_id}.",
            order_role=order_role,
            perm_id=getattr(execution, "permId", None),
            exec_id=exec_id,
            commission=commission,
            broker_timestamp=getattr(fill, "time", None),
        )

    @staticmethod
    def _refresh_net_execution_pnl(row: dict[str, Any]) -> None:
        gross = safe_float(row.get("gross_realized_pnl"), 0.0) or 0.0
        commission = safe_float(row.get("commission"), 0.0) or 0.0
        row["net_realized_pnl"] = gross - commission
        row["execution_pnl"] = row["net_realized_pnl"]
        row["execution_gross_pnl"] = gross
        row["execution_net_pnl"] = row["net_realized_pnl"]
        initial_risk = safe_float(row.get("execution_actual_retained_initial_risk"), None)
        if initial_risk is None:
            initial_risk = safe_float(row.get("actual_retained_initial_risk"), None)
        if initial_risk is None:
            initial_risk = safe_float(row.get("actual_initial_risk"), None)
        row["execution_actual_retained_initial_risk"] = initial_risk
        row["execution_r_comparable"] = bool(
            initial_risk is not None and initial_risk > 0
            and row.get("management_valid") is not False
        )
        row["execution_r"] = (
            row["net_realized_pnl"] / initial_risk
            if row["execution_r_comparable"]
            else None
        )
        simulation_net = safe_float(
            row.get("simulation_net_pnl"), None
        )
        if simulation_net is None:
            simulation_net = safe_float(row.get("simulation_pnl"), None)
        simulation_initial_risk = safe_float(
            row.get("simulation_initial_risk"), None
        )
        simulation_r = (
            simulation_net / simulation_initial_risk
            if simulation_net is not None
            and simulation_initial_risk is not None
            and simulation_initial_risk > 0
            else safe_float(row.get("simulation_r"), None)
        )
        row["simulation_r"] = simulation_r
        row["execution_minus_simulation_pnl"] = (
            row["execution_net_pnl"] - simulation_net
            if simulation_net is not None
            else None
        )
        row["execution_minus_simulation"] = row[
            "execution_minus_simulation_pnl"
        ]
        row["execution_minus_simulation_r"] = (
            row["execution_r"] - simulation_r
            if row.get("execution_r") is not None and simulation_r is not None
            else None
        )

    def _cancel_protective_stop(
        self,
        data_manager: IBDataManager,
        state: dict[str, Any],
        row: dict[str, Any],
        now: datetime,
        *,
        reason: str,
    ) -> None:
        trade = self._find_current_protective_trade(row)
        if trade is None:
            trade = self._find_active_protective_trade(row)
        if self._protective_stop_terminal(row, trade):
            self._refresh_protective_stop_fill_lifecycle(
                state,
                row,
                trade,
                now,
            )
            return
        if self._should_defer_protective_stop_correction(row, trade, now):
            return
        if trade is not None:
            if safe_int(row.get("current_position_quantity"), 0) <= 0:
                broker_status = self._normalized_status(self._trade_status(trade))
                if broker_status in PROTECTIVE_STOP_CANCEL_PENDING_BROKER_STATUSES:
                    self._mark_protective_stop_cancel_pending(
                        state,
                        row,
                        now,
                        broker_status=self._trade_status(trade),
                    )
                    return
                retry = bool(
                    self._expected_protective_stop_cancellation(row)
                    and self._protective_stop_cancel_deadline_expired(row, now)
                )
                self._request_protective_stop_cancellation(
                    data_manager.ib,
                    state,
                    row,
                    trade,
                    now,
                    reason=reason,
                    retry=retry,
                )
                return
            signature = "|".join(
                (
                    str(self._order_id(trade)),
                    "CANCEL",
                    "0",
                    str(getattr(getattr(trade, "order", None), "auxPrice", "")),
                    reason,
                    self._normalized_status(self._trade_status(trade)),
                )
            )
            if not self._claim_protective_stop_correction(row, signature, now):
                return
            row["protective_stop_status"] = "STOP_CANCEL_REQUESTED"
            self._cancel_broker_order(
                data_manager.ib,
                state,
                row,
                trade,
                order_role="PROTECTIVE_STOP",
                reason=reason,
                now=now,
            )
        elif self._expected_protective_stop_cancellation(row):
            self._log_protective_stop_cancel_wait(
                state,
                row,
                now,
                broker_status=str(row.get("protective_stop_broker_status") or ""),
            )
        else:
            row["broker_protection_active"] = False
            if row.get("protective_stop_status") not in {
                "STOP_REJECTED",
                "STOP_ACK_TIMEOUT",
            }:
                row["protective_stop_status"] = "STOP_NOT_SUBMITTED"

    async def _wait_until_done(self, trade: Any) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + float(self.config.futures_orb_execution_fill_timeout_seconds)
        while not self._trade_done(trade) and loop.time() < deadline:
            await asyncio.sleep(float(self.config.futures_orb_execution_poll_interval_seconds))

    def _build_futures_orb_entry_order(
        self,
        plan: dict[str, Any],
        snapshot: IBKRAccountSnapshot,
        risk: DynamicRiskDecision,
    ) -> Any:
        """Build the one canonical DAY market entry used by What-If and submit."""
        direction = str(plan.get("direction", "")).strip().upper()
        action = "BUY" if direction == "LONG" else "SELL"
        return self._market_order(
            action,
            risk.contracts,
            account=snapshot.account,
            order_ref=self._broker_ref(plan, "ENTRY"),
            tif="DAY",
            outside_rth=False,
        )

    def _market_order(
        self,
        action: str,
        quantity: int,
        *,
        account: str,
        order_ref: str,
        tif: str | None = None,
        outside_rth: bool | None = None,
    ) -> Any:
        if self.order_factory is not None:
            order = self.order_factory.market(
                action,
                quantity,
                account=account,
                order_ref=order_ref,
            )
        else:
            from ib_async import MarketOrder

            order = MarketOrder(action, quantity, account=account, orderRef=order_ref)
        if tif is not None:
            order.tif = tif
        if outside_rth is not None:
            order.outsideRth = outside_rth
        return order

    def _stop_order(
        self,
        action: str,
        quantity: int,
        price: float,
        *,
        account: str,
        order_ref: str,
        tif: str = "DAY",
        outside_rth: bool = False,
    ) -> Any:
        if self.order_factory is not None:
            order = self.order_factory.stop(
                action,
                quantity,
                price,
                account=account,
                order_ref=order_ref,
            )
        else:
            from ib_async import StopOrder

            order = StopOrder(
                action,
                quantity,
                price,
                account=account,
                orderRef=order_ref,
            )
        order.tif = tif
        order.outsideRth = outside_rth
        return order

    @staticmethod
    def _trade_id(plan: dict[str, Any]) -> str:
        return make_official_orb_trade_id(
            date_text=str(plan.get("date", "") or ""),
            symbol=str(plan.get("symbol", "") or ""),
            local_symbol=str(plan.get("local_symbol", "") or ""),
            contract_month=str(plan.get("contract_month", "") or ""),
            window_minutes=safe_int(plan.get("orb_window_minutes"), 0) or None,
            direction=str(plan.get("direction", "") or ""),
            signal_time=str(plan.get("selected_signal_time_et", "") or ""),
        )

    @staticmethod
    def _broker_ref(plan: dict[str, Any], event: str) -> str:
        signal_time = pd.to_datetime(
            plan.get("selected_signal_time_et") or plan.get("signal_time"), errors="coerce"
        )
        hhmm = signal_time.strftime("%H%M") if not pd.isna(signal_time) else "NA"
        return "|".join(
            (
                "ORB",
                str(plan.get("date", "")).replace("-", ""),
                str(plan.get("symbol", "")),
                str(plan.get("orb_window") or plan.get("orb_window_minutes", "")),
                str(plan.get("direction", "")),
                hhmm,
                event,
            )
        )

    def _allowed_symbols(self) -> set[str]:
        return {symbol.upper() for symbol in self.config.broker_execution_allowed_symbols}

    @staticmethod
    def _contract_object(value: Any) -> Any | None:
        return getattr(value, "contract", value) if value is not None else None

    @staticmethod
    def _matches_contract(row: dict[str, Any], contract: Any) -> bool:
        if contract is None:
            return False
        expected_id = safe_int(row.get("contract_con_id"), 0)
        observed_id = safe_int(getattr(contract, "conId", None), 0)
        if expected_id:
            return expected_id == observed_id and (
                not row.get("symbol") or str(row["symbol"]).upper()
                == FuturesORBExecutionService._contract_symbol(contract)
            )
        expected_symbol = str(row.get("local_symbol") or "")
        observed_symbol = str(getattr(contract, "localSymbol", "") or "")
        expected_month = str(row.get("contract_month") or "")
        observed_month = str(getattr(contract, "lastTradeDateOrContractMonth", "") or "").split()
        if not observed_symbol and not observed_month:
            return not getattr(contract, "secType", "")
        return bool(
            expected_symbol and expected_symbol == observed_symbol
            and expected_month and observed_month
            and expected_month[:6] == observed_month[0][:6]
        )

    def _management_contract(self, row: dict[str, Any], qualified: dict[str, Any]) -> Any:
        con_id = safe_int(row.get("contract_con_id"), 0)
        selected = self._contract_object(qualified.get(row.get("symbol")))
        if selected is not None and self._matches_contract(row, selected):
            return selected
        for trade in self._broker_open_trades:
            contract = getattr(trade, "contract", None)
            if contract is not None and self._is_current_protective_trade(row, trade):
                if self._matches_contract(row, contract):
                    return contract
        position_contract = self._position_contracts.get(con_id)
        if position_contract is not None and not getattr(position_contract, "exchange", ""):
            exchange = row.get("contract_exchange") or self.config.futures_exchange_by_symbol.get(
                row.get("symbol")
            )
            if not exchange:
                return None
            position_contract = copy(position_contract)
            position_contract.exchange = exchange
        return position_contract

    @staticmethod
    def _contract_symbol(contract: Any) -> str:
        return str(getattr(contract, "symbol", "") or "").strip().upper()

    def _minimum_tick(
        self,
        qualified_value: Any,
        contract: Any,
        symbol: str,
    ) -> float | None:
        """Resolve IBKR minTick first, then the configured contract fallback."""
        for raw_value in (
            getattr(qualified_value, "minimum_tick", None),
            getattr(qualified_value, "minTick", None),
            getattr(contract, "minTick", None),
        ):
            value = safe_float(raw_value, None)
            if value is not None and value > 0:
                return value
        fallback = safe_float(
            self.config.futures_min_tick_by_symbol.get(str(symbol).upper()),
            None,
        )
        return fallback if fallback is not None and fallback > 0 else None

    @staticmethod
    def _number(value: Any) -> float | None:
        numeric = pd.to_numeric(value, errors="coerce")
        return None if pd.isna(numeric) else float(numeric)

    @staticmethod
    def _filled_quantity(trade: Any) -> int:
        status = getattr(trade, "orderStatus", None)
        filled = getattr(status, "filled", None)
        executions = {
            str(fill.execution.execId): safe_int(fill.execution.shares, 0)
            for fill in (getattr(trade, "fills", None) or ())
            if getattr(getattr(fill, "execution", None), "execId", None)
        }
        return max(safe_int(filled, 0), sum(executions.values()))

    @staticmethod
    def _average_fill_price(trade: Any) -> float | None:
        value = getattr(getattr(trade, "orderStatus", None), "avgFillPrice", None)
        numeric = safe_float(value, None)
        if numeric not in (None, 0.0):
            return numeric
        fills = getattr(trade, "fills", []) or []
        if fills:
            average = safe_float(getattr(fills[-1].execution, "avgPrice", None), None)
            return average or safe_float(
                getattr(fills[-1].execution, "price", None), None
            )
        return None

    @staticmethod
    def _trade_status(trade: Any) -> str:
        return str(getattr(getattr(trade, "orderStatus", None), "status", "") or "")

    @staticmethod
    def _trade_done(trade: Any) -> bool:
        if hasattr(trade, "isDone"):
            return bool(trade.isDone())
        return FuturesORBExecutionService._trade_status(trade) in {
            "Filled", "Cancelled", "ApiCancelled", "Inactive", "ValidationError", "Rejected"
        }

    @staticmethod
    def _order_transition_event_type(trade: Any) -> str:
        filled = FuturesORBExecutionService._filled_quantity(trade)
        requested = safe_int(
            getattr(getattr(trade, "order", None), "totalQuantity", None), 0
        )
        if filled > 0:
            return "FILLED" if requested > 0 and filled >= requested else "PARTIALLY_FILLED"
        normalized = FuturesORBExecutionService._normalized_status(
            FuturesORBExecutionService._trade_status(trade)
        )
        return normalized or "ORDER_STATUS"

    @staticmethod
    def _order_id(trade: Any) -> int | None:
        value = getattr(getattr(trade, "order", None), "orderId", None)
        return safe_int(value, 0) if safe_float(value, None) is not None else None

    @staticmethod
    def _perm_id(trade: Any) -> int | None:
        value = getattr(getattr(trade, "orderStatus", None), "permId", None)
        return safe_int(value, 0) if safe_float(value, None) is not None else None

    @staticmethod
    def _latest_fill_time(trade: Any, fallback: datetime) -> str:
        fills = getattr(trade, "fills", []) or []
        value = getattr(fills[-1], "time", None) if fills else None
        return pd.Timestamp(value or fallback).isoformat()

    @staticmethod
    def _matching_fill(fills: list[Any], order_ref: str | None) -> Any | None:
        if not order_ref:
            return None
        return next(
            (
                fill
                for fill in fills
                if str(getattr(getattr(fill, "execution", None), "orderRef", ""))
                == order_ref
            ),
            None,
        )

    @staticmethod
    def _matching_fills(fills: list[Any], order_ref: str | None) -> list[Any]:
        if not order_ref:
            return []
        return [
            fill
            for fill in fills
            if str(getattr(getattr(fill, "execution", None), "orderRef", ""))
            == order_ref
        ]

    @staticmethod
    def _weighted_fill_price(fills: list[Any]) -> float | None:
        total_quantity = 0
        total_value = 0.0
        for fill in fills:
            execution = getattr(fill, "execution", None)
            quantity = safe_int(getattr(execution, "shares", None), 0)
            price = safe_float(getattr(execution, "price", None), None)
            if quantity <= 0 or price is None:
                continue
            total_quantity += quantity
            total_value += price * quantity
        return total_value / total_quantity if total_quantity > 0 else None

    @staticmethod
    def _fill_price(fill: Any) -> float | None:
        value = getattr(getattr(fill, "execution", None), "price", None)
        return safe_float(value, None)

    @staticmethod
    def _fill_time_text(fill: Any) -> str:
        return pd.Timestamp(getattr(fill, "time", None)).isoformat()

    def _find_open_trade(self, order_id: Any) -> Any | None:
        if order_id in (None, ""):
            return None
        return next(
            (
                trade
                for trade in self._broker_open_trades
                if self._order_id(trade) == int(order_id)
            ),
            None,
        )

    @staticmethod
    def _touches_target(row: dict[str, Any], bar: pd.Series, target: Any) -> bool:
        target_value = FuturesORBExecutionService._number(target)
        if target_value is None:
            return False
        if row["direction"] == "LONG":
            return float(bar["high"]) >= target_value
        return float(bar["low"]) <= target_value

    @staticmethod
    def _active_risk(state: dict[str, Any]) -> float:
        return sum(
            safe_float(trade.get("active_risk_dollars"), 0.0) or 0.0
            for trade in state.get("trades", {}).values()
            if trade.get("entry_submitted")
            and not trade.get("risk_released")
            and trade.get("status") in {"ACTIVE", "ENTRY_SUBMITTED"}
        )

    @staticmethod
    def _submitted_trade_count(state: dict[str, Any]) -> int:
        return sum(
            bool(trade.get("entry_submitted") and not trade.get("carried_from_session"))
            for trade in state.get("trades", {}).values()
        )

    @staticmethod
    def _as_et(value: datetime) -> datetime:
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(EASTERN)
        else:
            timestamp = timestamp.tz_convert(EASTERN)
        return timestamp.to_pydatetime()

    @staticmethod
    def _bar_minutes(value: str) -> int:
        """Extract the positive minute count from an IBKR bar-size string."""
        try:
            return max(1, int(str(value).strip().split()[0]))
        except (TypeError, ValueError, IndexError):
            return 2
