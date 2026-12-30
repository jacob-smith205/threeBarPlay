"""Canonical Futures ORB execution-candidate construction and validation.

Both the theoretical official planner and the broker PAPER execution path use
this module. It does not detect signals or choose a different ORB window; it
only converts the already-selected 15/20/25-minute signal into one normalized,
diagnosable candidate.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import pandas as pd


EASTERN = ZoneInfo("America/New_York")

STOP_MODEL_BY_WINDOW = {
    15: "1_5_atr",
    20: "2_0_atr",
    25: "2_0_atr",
}

STOP_PRICE_COLUMN_BY_MODEL = {
    "1_5_atr": "stop_1_5_atr",
    "2_0_atr": "stop_2_0_atr",
}

STOP_MODEL_LABELS = {
    "1_5_atr": "1.5_ATR",
    "2_0_atr": "2.0_ATR",
}

VALID_CANDIDATE = "VALID"
TRANSIENT_CANDIDATE_INCOMPLETE = "TRANSIENT_CANDIDATE_INCOMPLETE"
PERMANENT_INVALID_CANDIDATE = "PERMANENT_INVALID_CANDIDATE"


@dataclass(frozen=True, slots=True)
class OfficialORBExecutionCandidate:
    """Fully normalized representation of one selected official ORB signal."""

    trade_id: str
    date: str
    symbol: str
    local_symbol: str
    contract_month: str
    strategy_name: str
    window_minutes: int | None
    direction: str
    signal_id: str
    signal_bar_start_time: str | None
    signal_confirmed_time: str | None
    signal_detected_time: str | None
    entry_raw: Any
    entry_price: float | None
    selected_stop_model_key: str | None
    selected_stop_model: str | None
    stop_raw: Any
    selected_stop_price: float | None
    risk_distance: float | None
    point_value: float | None
    risk_per_contract: float | None
    candidate_source: str
    signal_row_identifier: str
    quality_score: float | None
    candidate_status: str
    validation_result: str
    validation_reason: str
    retryable: bool
    contract: Any = field(default=None, repr=False, compare=False)

    def as_plan_dict(self) -> dict[str, Any]:
        """Return the stable CSV/execution-plan form without the contract object."""
        values = asdict(self)
        values.pop("contract", None)
        values.update(
            {
                "orb_window_minutes": self.window_minutes,
                "selected_signal_time_et": self.signal_bar_start_time,
                "entry_price": self.entry_price,
                "stop_price": self.selected_stop_price,
                "final_total_pnl_simulated": None,
            }
        )
        return values


def build_official_orb_execution_candidate(
    signal: Mapping[str, Any],
    *,
    point_values: Mapping[str, Any],
    contract: Any = None,
    candidate_source: str = "SELECTED_ORB_SIGNAL",
    detected_at: datetime | str | None = None,
    bar_minutes: int = 2,
) -> OfficialORBExecutionCandidate:
    """Build and validate one already-selected official Futures ORB candidate.

    Missing entry/stop data is retryable because a fast poll can observe a row
    while its derived values are still being enriched. Contradictory direction,
    stop-model, or numeric data is permanent and fails closed immediately.
    """
    symbol = str(signal.get("symbol", "") or "").strip().upper()
    local_symbol = str(signal.get("local_symbol", symbol) or symbol).strip()
    contract_month = str(signal.get("contract_month", "") or "").strip()
    strategy_name = str(signal.get("strategy_name", "FUTURES_ORB") or "").strip()
    direction = str(signal.get("direction", "") or "").strip().upper()
    signal_id = str(signal.get("signal_id", "") or "").strip()
    signal_time_raw = (
        signal.get("selected_signal_time_et")
        or signal.get("breakout_candle_time")
        or signal.get("signal_time")
    )
    signal_time = _timestamp_text(signal_time_raw)
    confirmed_time = _timestamp_text(signal.get("signal_confirmed_time"))
    if confirmed_time is None:
        confirmed_time = _confirmed_time(signal_time_raw, bar_minutes)
    detected_time = _timestamp_text(
        detected_at
        or signal.get("signal_detected_time")
        or signal.get("plan_created_time_et")
    )
    date_text = str(signal.get("date", "") or "").strip()
    if not date_text and signal_time:
        date_text = signal_time[:10]

    window = _whole_number(signal.get("orb_window_minutes"))
    expected_model = STOP_MODEL_BY_WINDOW.get(window) if window is not None else None
    supplied_model = _normalize_stop_model(signal.get("selected_stop_model"))

    entry_raw = signal.get("entry_price")
    entry = _finite_number(entry_raw)
    stop_column = STOP_PRICE_COLUMN_BY_MODEL.get(expected_model or "")
    direct_stop = signal.get("stop_price")
    stop_raw = direct_stop if not _is_missing(direct_stop) else signal.get(stop_column or "")
    stop = _finite_number(stop_raw)

    point_value_raw = signal.get("point_value")
    point_value = _finite_number(point_value_raw)
    if point_value is None and _is_missing(point_value_raw):
        point_value = _finite_number(point_values.get(symbol))

    status = VALID_CANDIDATE
    reason = ""
    retryable = False

    if not symbol or not local_symbol or not signal_id or not signal_time:
        status, reason = PERMANENT_INVALID_CANDIDATE, "CORRUPTED_SIGNAL_STRUCTURE"
    elif strategy_name != "FUTURES_ORB":
        status, reason = PERMANENT_INVALID_CANDIDATE, "UNSUPPORTED_STRATEGY"
    elif direction not in {"LONG", "SHORT"}:
        status, reason = PERMANENT_INVALID_CANDIDATE, "INVALID_DIRECTION"
    elif window is None or expected_model is None:
        status, reason = PERMANENT_INVALID_CANDIDATE, "UNSUPPORTED_ORB_WINDOW"
    elif supplied_model is not None and supplied_model != expected_model:
        status, reason = (
            PERMANENT_INVALID_CANDIDATE,
            "SELECTED_STOP_MODEL_WINDOW_MISMATCH",
        )
    elif not _is_missing(signal.get("selected_stop_model")) and supplied_model is None:
        status, reason = PERMANENT_INVALID_CANDIDATE, "UNSUPPORTED_SELECTED_STOP_MODEL"
    elif _is_missing(entry_raw):
        status, reason, retryable = (
            TRANSIENT_CANDIDATE_INCOMPLETE,
            "MISSING_ENTRY_PRICE",
            True,
        )
    elif entry is None:
        status, reason = PERMANENT_INVALID_CANDIDATE, "NONFINITE_ENTRY"
    elif entry <= 0:
        status, reason = PERMANENT_INVALID_CANDIDATE, "NONPOSITIVE_ENTRY"
    elif _is_missing(stop_raw):
        status, reason, retryable = (
            TRANSIENT_CANDIDATE_INCOMPLETE,
            "MISSING_SELECTED_STOP",
            True,
        )
    elif stop is None:
        status, reason = PERMANENT_INVALID_CANDIDATE, "NONFINITE_STOP"
    elif stop <= 0:
        status, reason = PERMANENT_INVALID_CANDIDATE, "NONPOSITIVE_STOP"
    elif point_value is None or point_value <= 0:
        status, reason = PERMANENT_INVALID_CANDIDATE, "INVALID_POINT_VALUE"
    elif math.isclose(entry, stop, rel_tol=0.0, abs_tol=1e-12):
        status, reason = PERMANENT_INVALID_CANDIDATE, "ZERO_RISK_DISTANCE"
    elif direction == "LONG" and stop >= entry:
        status, reason = PERMANENT_INVALID_CANDIDATE, "LONG_STOP_NOT_BELOW_ENTRY"
    elif direction == "SHORT" and stop <= entry:
        status, reason = PERMANENT_INVALID_CANDIDATE, "SHORT_STOP_NOT_ABOVE_ENTRY"

    risk_distance = (
        abs(entry - stop)
        if entry is not None and stop is not None and math.isfinite(abs(entry - stop))
        else None
    )
    risk_per_contract = (
        risk_distance * point_value
        if risk_distance is not None and point_value is not None
        else None
    )
    if status == VALID_CANDIDATE and (
        risk_distance is None
        or risk_distance <= 0
        or risk_per_contract is None
        or not math.isfinite(risk_per_contract)
        or risk_per_contract <= 0
    ):
        status, reason = PERMANENT_INVALID_CANDIDATE, "INVALID_RISK_DISTANCE"

    trade_id = make_official_orb_trade_id(
        date_text=date_text,
        symbol=symbol,
        local_symbol=local_symbol,
        contract_month=contract_month,
        window_minutes=window,
        direction=direction,
        signal_time=signal_time,
    )
    return OfficialORBExecutionCandidate(
        trade_id=trade_id,
        date=date_text,
        symbol=symbol,
        local_symbol=local_symbol,
        contract_month=contract_month,
        strategy_name=strategy_name,
        window_minutes=window,
        direction=direction,
        signal_id=signal_id,
        signal_bar_start_time=signal_time,
        signal_confirmed_time=confirmed_time,
        signal_detected_time=detected_time,
        entry_raw=_log_value(entry_raw),
        entry_price=entry,
        selected_stop_model_key=expected_model,
        selected_stop_model=STOP_MODEL_LABELS.get(expected_model or ""),
        stop_raw=_log_value(stop_raw),
        selected_stop_price=stop,
        risk_distance=risk_distance,
        point_value=point_value,
        risk_per_contract=risk_per_contract,
        candidate_source=str(candidate_source or "SELECTED_ORB_SIGNAL"),
        signal_row_identifier=signal_id,
        quality_score=_finite_number(signal.get("orb_quality_score")),
        candidate_status=status,
        validation_result=status,
        validation_reason=reason,
        retryable=retryable,
        contract=contract,
    )


def make_official_orb_trade_id(
    *,
    date_text: str,
    symbol: str,
    local_symbol: str,
    contract_month: str,
    window_minutes: int | None,
    direction: str,
    signal_time: str | None,
) -> str:
    """Return the deterministic persistent ID shared across every poll."""
    return "|".join(
        str(value or "")
        for value in (
            date_text,
            symbol,
            local_symbol,
            contract_month,
            window_minutes,
            direction,
            signal_time,
        )
    )


def _normalize_stop_model(value: Any) -> str | None:
    if _is_missing(value):
        return None
    text = str(value).strip().upper().replace(".", "_").replace("-", "_")
    text = text.replace("__", "_")
    aliases = {
        "1_5_ATR": "1_5_atr",
        "1_5ATR": "1_5_atr",
        "2_0_ATR": "2_0_atr",
        "2_ATR": "2_0_atr",
        "2_0ATR": "2_0_atr",
    }
    return aliases.get(text)


def _whole_number(value: Any) -> int | None:
    number = _finite_number(value)
    if number is None or not math.isclose(number, round(number), abs_tol=1e-9):
        return None
    return int(round(number))


def _finite_number(value: Any) -> float | None:
    if _is_missing(value):
        return None
    try:
        number = float(str(value).replace(",", ""))
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    if isinstance(value, str):
        return not value.strip() or value.strip().lower() in {"nan", "none", "<na>"}
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _timestamp_text(value: Any) -> str | None:
    if _is_missing(value):
        return None
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(EASTERN)
    else:
        timestamp = timestamp.tz_convert(EASTERN)
    return timestamp.isoformat()


def _confirmed_time(value: Any, bar_minutes: int) -> str | None:
    timestamp = _timestamp_text(value)
    if timestamp is None:
        return None
    return (pd.Timestamp(timestamp) + pd.Timedelta(minutes=bar_minutes)).isoformat()


def _log_value(value: Any) -> Any:
    if value is pd.NA:
        return "<NA>"
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    return value
