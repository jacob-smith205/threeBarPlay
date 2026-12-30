"""Offline ThreeBarPlay research. Run with --help for input and output options."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
from statistics import mean, median
from zoneinfo import ZoneInfo

from research_data_loader import first_number as num, load, read_value as get, truth
from research_metrics import THRESHOLDS, bootstrap, displacement, measure, ratio, thresholds
from research_quotes import finite, timestamp

SCHEMA = "1.0"
COSTS = (0, .01, .025, .05, .10)
INPUT_NAMES = {
    "actual": "futures_orb_executed_trades", "state": "futures_orb_execution_state",
    "events": "futures_orb_execution_events", "sim": "futures_orb_paper_trade_plans",
    "signal": "futures_orb_signals", "orb_outcomes": "futures_orb_outcomes",
    "candidate": "futures_orb_execution_candidates", "shadow": "futures_orb_shadow_trade_plans",
}
OFFICIAL = {"MES", "M2K"}
SHADOW = {"MNQ", "MYM"}
EPOCH = datetime.min.replace(tzinfo=timezone.utc)
ET = ZoneInfo("America/New_York")


def _time(row, *fields):
    return next((stamp for field in fields if (stamp := timestamp(row.get(field))) is not None), None)


def _base(row, domain, *, model=None, result=None, pnl=None, close=None, entered=None):
    score = num(row, "orb_quality_score", "quality_score_at_confirmation", "quality_score")
    return dict(
        domain=domain, date=row["date"], symbol=get(row, "symbol", "ticker"),
        contract=get(row, "local_symbol", "contract_local_symbol"), con_id=num(row, "contract_con_id"),
        contract_month=get(row, "contract_month"), direction=get(row, "direction", "setup_direction"),
        timeframe=num(row, "orb_window_minutes", "orb_window"), setup_type=row.get("setup_type"),
        model=model, r=result, pnl=pnl, commission=None, exit_reason=get(
            row, "trade_exit_reason", "trade_close_reason_simulated", "outcome", "final_trade_status"
        ),
        signal_id=get(row, "signal_id", "futures_signal_id", "flag_setup_id"),
        trade_id=get(row, "trade_id", "paper_plan_id", "outcome_id"),
        entered=entered.isoformat() if entered else None, closed=close.isoformat() if close else None,
        quality_score=score, quality_bucket=get(row, "orb_quality_bucket"),
        mfe=num(row, "max_favorable_R", "max_favorable_R_before_loss"),
        mae=num(row, "max_adverse_R", "max_adverse_R_before_close"),
        strategy_version=get(row, "strategy_version") or "UNKNOWN",
        execution_version=get(row, "execution_version", "execution_implementation_version") or "UNKNOWN",
        source_file=row.get("source_file"),
    )


def ordered(rows):
    return sorted(rows, key=lambda row: (row["date"], timestamp(row.get("entered")) or EPOCH,
                                        row.get("selection_rank") or float("inf"),
                                        str(row.get("trade_id") or row.get("signal_id") or "")))


def _distribution(values, prefix):
    seq = sorted(n for item in values if (n := finite(item)) is not None)
    def percentile(q):
        pos = q * (len(seq)-1)
        lo = int(pos)
        return seq[lo] + (seq[min(lo+1, len(seq)-1)] - seq[lo]) * (pos-lo)
    return {f"{prefix}_{key}": val for key, val in {
        "n": len(seq), "mean": mean(seq) if seq else None, "median": median(seq) if seq else None,
        "p75": percentile(.75) if seq else None, "p90": percentile(.90) if seq else None,
        "largest": max(seq) if seq else None,
    }.items()}


def summary(rows, sessions=None):
    """Trade statistics operate in entry order, including separate dollar metrics."""
    rows = ordered(rows)
    rv = measure(row["r"] for row in rows)
    money = measure(row.get("pnl") for row in rows)
    resolved_days = defaultdict(float)
    for row in rows:
        if row["r"] is not None:
            resolved_days[row["date"]] += row["r"]
    trade_days = {row["date"] for row in rows}
    sessions = set(sessions) if sessions is not None else trade_days
    days_with_unknown_result = {row["date"] for row in rows if row["r"] is None}
    comparable_days = sessions - days_with_unknown_result
    commissions = [row["commission"] for row in rows if row.get("commission") is not None]
    return dict(
        start_date=min(sessions | trade_days, default=None), end_date=max(sessions | trade_days, default=None),
        observed_sessions=len(sessions), sessions_with_trades=len(trade_days),
        signals_per_observed_session=ratio(sum(row["date"] in sessions for row in rows), len(sessions)),
        observed_sessions_without_signals=len(sessions-trade_days),
        complete_result_sessions=len(comparable_days),
        profitable_session_rate=ratio(sum(resolved_days[day] > 0 for day in comparable_days), len(comparable_days)),
        average_r_per_observed_session=(
            ratio(sum(resolved_days[day] for day in comparable_days), len(comparable_days)) if rv["resolved"] else None
        ),
        net_pnl=money["total_r"], gross_profit_dollars=money["gross_winning_r"],
        gross_loss_dollars=money["gross_losing_r"], profit_factor_dollars=money["profit_factor"],
        max_drawdown_dollars=money["max_drawdown_r"], total_commissions=sum(commissions) if commissions else None,
        average_commission=mean(commissions) if commissions else None,
        gross_realized_pnl=(sum(gross) if (gross := [r["gross_pnl"] for r in rows
            if r.get("gross_pnl") is not None]) else None),
        **_distribution((row.get("mfe") for row in rows), "mfe"),
        **_distribution((row.get("mae") for row in rows), "mae"),
        **rv,
    )


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row)
    return sorted(groups.items(), key=lambda item: str(item[0]))


def _performance(rows, keys):
    return [dict(zip(keys, values), **summary(part)) for values, part in grouped(rows, keys)]


def plans(raw, context, domain, symbols):
    result = []
    for row in raw:
        if row.get("symbol") not in symbols or not truth(row.get("trade_allowed")):
            continue
        info = {**context.get((row["date"], row.get("signal_id")), {}), **row}
        entered = _time(info, "selected_signal_time_et", "signal_time_et", "signal_time")
        closed = _time(info, "final_trade_close_time_et", "trade_close_time_simulated_et")
        unresolved = (any(truth(info.get(key)) for key in ("is_open_after_eod", "unresolved_after_eod", "is_open_at_final_check"))
                      or "UNRESOLVED" in str(info.get("final_trade_status", "")).upper())
        pnl = None if unresolved else num(info, "final_total_pnl_simulated", "final_realized_pnl_simulated")
        risk = num(info, "simulation_initial_risk", "actual_risk_dollars")
        r = None if unresolved else (ratio(pnl, risk) if risk is not None else num(info, "trade_R"))
        normalized = _base(info, domain, model=get(info, "selected_stop_model") or "UNKNOWN",
                           result=r, pnl=pnl, close=closed, entered=entered)
        normalized.update(
            selection_rank=num(info, "chronological_rank"),
            selection_time=(_time(info, "signal_confirmed_time") or None),
            risk=risk, compatible=(truth(info["official_execution_comparable"])
                                   if get(info, "official_execution_comparable") is not None else None),
            hit_1_5r_at=get(info, "target_1_5R_hit_time_et"), hit_2r_at=get(info, "target_2R_hit_time_et"),
            runner_contracts=num(info, "runner_contracts"), risk_percent=num(info, "risk_percent_per_trade"),
            stop_price=num(info, "simulation_stop", "stop_price"),
            target_1_5r=num(info, "target_1_5R"), target_2r=num(info, "target_2R"),
            contract_policy=get(info, "contract_selection_policy"),
            risk_source=get(info, "official_sizing_source", "sizing_source"),
        )
        # Recorded simulated event times are bar starts. Require a known upper
        # bound on bar length before using a simulated result at a decision.
        parts = str(info.get("management_bar_size", "")).split()
        span = int(parts[0]) if len(parts) == 2 and parts[0].isdigit() and parts[1] in {"min", "mins"} else 0
        if span:
            for key, stamp in (("causal_closed", closed), ("causal_hit_1_5r_at", timestamp(normalized["hit_1_5r_at"]))):
                if stamp:
                    normalized[key] = (stamp + timedelta(minutes=span)).isoformat()
        if normalized["selection_time"]:
            normalized["selection_time"] = normalized["selection_time"].isoformat()
        result.append(normalized)
    return ordered(result)


def _fills(row):
    ledger = row.get("execution_fills_by_exec_id")
    if isinstance(ledger, dict):
        records = ledger.values()
    else:
        try:
            records = json.loads(row.get("execution_fills_json") or "[]")
        except (TypeError, ValueError):
            return []
    return list({str(fill["exec_id"]): fill for fill in records if fill.get("exec_id")}.values())


def _weighted(fills):
    valid = [(num(f, "quantity"), num(f, "price")) for f in fills]
    valid = [(q, p) for q, p in valid if q is not None and q > 0 and p is not None]
    return ratio(sum(q*p for q, p in valid), sum(q for q, _ in valid))


def _quote(row, direction, theoretical, stop, submitted):
    proxy = num(row, "pre_submission_price")
    stamp = _time(row, "quote_timestamp")
    sample = _time(row, "quote_sampled_at")
    age = num(row, "quote_age_seconds")
    valid_time = bool(stamp and sample and submitted and stamp <= sample <= submitted and
                      (submitted-stamp).total_seconds() <= 5 and age is not None and 0 <= age <= 5)
    kind = row.get("quote_status")
    bid, ask = num(row, "quote_bid"), num(row, "quote_ask")
    if valid_time and kind == "VALID_BID_ASK":
        stamps = [_time(row, f"quote_{side}_timestamp") for side in ("bid", "ask")]
        sides_fresh = all(t is not None and t <= sample and (submitted-t).total_seconds() <= 5 for t in stamps)
        valid = (bid is not None and ask is not None and 0 < bid <= ask and
                 direction in {"LONG", "SHORT"} and sides_fresh and
                 proxy == (ask if direction == "LONG" else bid) and num(row, "quote_market_data_type") == 1)
        if valid:
            _, points, r = displacement(direction, theoretical, proxy, stop)
            return proxy, points, r, None, kind
    if valid_time and kind == "LAST_ONLY" and proxy == num(row, "quote_last") and num(row, "quote_market_data_type") == 1:
        _, _, r = displacement(direction, theoretical, proxy, stop)
        return None, None, None, r, kind
    return None, None, None, None, "INVALID_CAUSAL_TIMESTAMP" if proxy is not None else kind or "NOT_OBSERVED"


def _latency(row, events, entry_fills):
    confirm = _time(row, "signal_confirmed_time")
    detect = _time(row, "signal_detected_time", "candidate_first_seen_time")
    submit = _time(row, "quote_order_boundary_at", "entry_submission_time", "entry_submit_time")
    fill_times = sorted(stamp for fill in entry_fills if (stamp := _time(fill, "timestamp")))
    first = fill_times[0] if fill_times else None
    last = fill_times[-1] if fill_times else None
    receipt = sorted(t for e in events if e.get("order_role") == "ENTRY" and e.get("event_type") == "FILL_UPDATE"
                     and (num(e, "filled") or 0) > 0 and (t := _time(e, "event_timestamp", "timestamp")))
    ack = next((_time(e, "event_timestamp", "timestamp") for e in events
                if e.get("event_type") == "PROTECTIVE_STOP_ACTIVE"), None)
    settle = next((_time(e, "event_timestamp", "timestamp") for e in events
                   if e.get("order_role") == "ENTRY" and str(e.get("status", "")).upper() in
                   {"FILLED", "CANCELLED", "APICANCELLED"}), None)
    risk = _time(row, "post_fill_risk_check_time")
    intervals = {
        "confirmation_to_detection": (confirm, detect, "LOCAL"),
        "detection_to_submission": (detect, submit, "LOCAL"),
        "confirmation_to_submission": (confirm, submit, "LOCAL"),
        "submission_to_first_fill": (submit, first, "CROSS_CLOCK"),
        "submission_to_final_fill": (submit, last, "CROSS_CLOCK"),
        "submission_to_first_observed_fill": (submit, receipt[0] if receipt else None, "LOCAL"),
        "confirmation_to_final_fill": (confirm, last, "CROSS_CLOCK"),
        "first_fill_receipt_to_stop_ack": (receipt[0] if receipt else None, ack, "LOCAL"),
        "entry_terminal_to_risk_check": (settle, risk, "LOCAL"),
    }
    measurements, detail = {}, []
    for name, (a, b, clock) in intervals.items():
        raw = (b-a).total_seconds() if a and b else None
        status = ("MISSING" if raw is None else "INCONSISTENT_CLOCK" if raw < 0 else
                  "CROSS_CLOCK_OUTLIER" if clock == "CROSS_CLOCK" and raw > 3600 else "OBSERVED")
        measurements[name] = raw if status == "OBSERVED" else None
        detail.append(dict(interval=name, clock_basis=clock, seconds=measurements[name], raw_seconds=raw, status=status))
    return measurements, detail


def _execution(tables, context, issues):
    records = {}
    for kind in ("actual", "state"):
        for row in tables[kind]:
            identity = row["date"], row["trade_id"]
            if kind == "state" and identity in records:
                older = records[identity]
                changed = [key for key in ("net_realized_pnl", "management_valid", "execution_retained_quantity")
                           if get(row, key) is not None and get(older, key) is not None and
                           str(row[key]).lower() != str(older[key]).lower() and
                           not (num(row, key) is not None and num(row, key) == num(older, key))]
                if changed:
                    issues.append(dict(date=row["date"], kind="actual", issue="STATE_CSV_DISAGREEMENT",
                                       source=row["source_file"], other_source=older["source_file"],
                                       fields="|".join(changed), identity=row["trade_id"]))
            records[identity] = {**records.get(identity, {}), **row}
    event_groups = defaultdict(list)
    by_exec = {}
    for event in tables["events"]:
        event_groups[event["date"], event.get("trade_id")].append(event)
        if event.get("event_type") == "COMMISSION_REPORT" and event.get("exec_id") and num(event, "commission") is not None:
            key = event["date"], event["exec_id"]
            stamp = _time(event, "event_timestamp", "timestamp")
            if stamp and stamp > by_exec.get(key, EPOCH):
                by_exec[key] = stamp
    actual, displacement_rows, latency, exits = [], [], [], []
    for (day, trade_id), row in records.items():
        symbol = row.get("symbol")
        if symbol not in OFFICIAL:
            continue
        row = {**context.get((day, row.get("signal_id")), {}), **row}
        fills = _fills(row)
        entries = [f for f in fills if f.get("order_role") == "ENTRY" and
                   f.get("source") != "ORDER_STATUS_FALLBACK"]
        qty = num(row, "entry_filled_quantity", "execution_actual_filled_quantity")
        ledger_entry = _weighted(entries) if entries and sum(num(f, "quantity") or 0 for f in entries) == qty else None
        actual_entry = ledger_entry
        actual_entry = actual_entry if actual_entry is not None else num(
            row, "execution_actual_weighted_entry", "entry_average_fill_price",
        )
        direction = row.get("direction")
        sign = 1 if direction == "LONG" else -1
        theoretical = num(row, "theoretical_signal_price", "entry_normalized", "entry_raw")
        stop = num(row, "initial_broker_stop_price", "stop_normalized", "initial_stop_price")
        distance, points, move = displacement(direction, theoretical, actual_entry, stop)
        submission = _time(row, "quote_order_boundary_at", "entry_submission_time", "entry_submit_time")
        proxy, pre_points, pre_r, last_r, quote_status = _quote(row, direction, theoretical, stop, submission)
        observed = (qty or 0) > 0
        retained_risk = num(row, "execution_actual_retained_initial_risk", "actual_retained_initial_risk")
        management_valid = truth(row.get("management_valid"))
        comparable = management_valid and not (
            get(row, "execution_r_comparable") is not None and not truth(row["execution_r_comparable"])
        )
        pnl = num(row, "net_realized_pnl", "execution_net_pnl") if observed else None
        is_closed = str(get(row, "status", "execution_status") or "").startswith("CLOSED")
        events = sorted(event_groups[day, trade_id], key=lambda e: _time(e, "event_timestamp", "timestamp") or EPOCH)
        close_fills = [f for f in fills if f.get("order_role") not in {"ENTRY", "", None}]
        latest_broker_exit = max((stamp for f in close_fills if (stamp := _time(f, "timestamp"))), default=None)
        financial_fills = entries + close_fills
        # Do not infer a known first-trade closure from an exit's broker clock.
        close = max(by_exec[day, f["exec_id"]] for f in financial_fills) if is_closed and close_fills and entries and all(
            (day, f["exec_id"]) in by_exec for f in financial_fills
        ) else None
        result = ratio(pnl, retained_risk) if comparable and is_closed else None
        base = _base(row, "ACTUAL_PAPER", model="BROKER", result=result, pnl=pnl, close=close,
                     entered=submission)
        multiplier, tick = num(row, "point_value"), num(row, "minimum_tick")
        first_fill = min((t for f in entries if (t := _time(f, "timestamp"))), default=None)
        last_fill = max((t for f in entries if (t := _time(f, "timestamp"))), default=None)
        detail = dict(
            base, observed_execution=observed, position_closed=is_closed, management_valid=management_valid,
            management_validity=("VALID" if management_valid else "INVALID" if get(row, "management_valid") is not None else "UNKNOWN"),
            anomaly=get(row, "management_invalid_reason"), anomaly_history=row.get("execution_anomaly_reasons"),
            retained_risk=retained_risk, commission=num(row, "commission") if observed else None,
            gross_pnl=num(row, "gross_realized_pnl"), min_tick=tick, multiplier=multiplier,
            planned_initial_risk=num(row, "planned_initial_risk"),
            filled_risk=num(row, "actual_filled_risk_before_resize", "execution_filled_risk_before_resize"),
            requested_quantity=num(row, "original_contracts_requested", "contracts_requested"), filled_quantity=qty,
            retained_quantity=num(row, "execution_retained_quantity", "risk_compliant_retained_quantity"),
            target_1_5r=num(row, "target_1_5R_price"), target_2r=num(row, "target_2R_price"),
            broker_last_exit=latest_broker_exit.isoformat() if latest_broker_exit else None,
            risk_reduction_quantity=num(row, "risk_reduction_quantity"),
            theoretical_entry=theoretical, actual_entry=actual_entry, normalized_initial_stop=stop,
            raw_strategy_stop=num(row, "raw_strategy_stop_price", "stop_raw"),
            planned_stop_distance=distance, signed_entry_displacement_points=points,
            absolute_entry_displacement_points=abs(points) if points is not None else None,
            signed_entry_displacement_r=move, absolute_entry_displacement_r=abs(move) if move is not None else None,
            entry_displacement_ticks=ratio(points, tick),
            entry_displacement_dollars_per_contract=points*multiplier if points is not None and multiplier is not None else None,
            entry_displacement_pct=100*pct if (pct := ratio(points, theoretical)) is not None else None,
            entry_displacement_opening_range=ratio(points, num(row, "opening_range_size")),
            actual_to_planned_stop_distance=ratio(abs(actual_entry-stop), distance) if actual_entry is not None and stop is not None else None,
            quote_evidence=quote_status, executable_price_proxy=proxy, pre_submission_signed_displacement_points=pre_points,
            pre_submission_absolute_displacement_points=abs(pre_points) if pre_points is not None else None,
            pre_submission_signed_displacement_r=pre_r, pre_submission_absolute_displacement_r=abs(pre_r) if pre_r is not None else None,
            last_price_displacement_r=last_r,
            post_submission_displacement_points=sign*(actual_entry-proxy) if actual_entry is not None and proxy is not None else None,
            signal_bar_time=get(row, "signal_bar_start_time", "signal_time"), signal_confirmed_time=get(row, "signal_confirmed_time"),
            candidate_detection_time=get(row, "signal_detected_time"),
            first_fill_broker_time=first_fill.isoformat() if first_fill else None,
            final_fill_broker_time=last_fill.isoformat() if last_fill else None,
            fill_quantity_source="EXECUTION_LEDGER" if ledger_entry is not None else
            "PERSISTED_AGGREGATE" if actual_entry is not None else "UNAVAILABLE",
            **{k: v for k, v in row.items() if k.startswith("quote_")},
        )
        detail["filled_to_planned_risk"] = ratio(detail["filled_risk"], detail["planned_initial_risk"])
        detail["retained_to_requested_quantity"] = ratio(detail["retained_quantity"], detail["requested_quantity"])
        if observed or submission is not None:
            displacement_rows.append(detail)
        if not observed:
            continue
        actual.append(detail)
        intervals, times = _latency(row, events, entries)
        latency.extend(dict(date=day, symbol=symbol, trade_id=trade_id, **item) for item in times)
        detail["confirmation_to_submission_seconds"] = intervals["confirmation_to_submission"]
        exits.extend(_exit_rows(detail, close_fills, events))
    return ordered(actual), ordered(displacement_rows), latency, exits


def _exit_rows(row, fills, events):
    result = []
    sign = 1 if row["direction"] == "LONG" else -1
    for fill in fills:
        role = str(fill["order_role"])
        fill_time = _time(fill, "timestamp")
        qty, price, order = (num(fill, key) for key in ("quantity", "price", "order_id"))
        trigger = None
        matched_revision = None
        if role == "PROTECTIVE_STOP" and fill_time is not None and fill.get("source") != "ORDER_STATUS_FALLBACK":
            relevant = [e for e in events if order is not None and num(e, "order_id") == order
                        and e.get("order_role") == "PROTECTIVE_STOP"]
            confirmed = [e for e in relevant if e.get("event_type") in {"PROTECTIVE_STOP_ACTIVE", "PROTECTION_SYNC_REQUIRED"}
                         and (t := _time(e, "event_timestamp", "timestamp")) and t < fill_time and num(e, "price") is not None]
            if confirmed:
                matched_revision = confirmed[-1]
                ack = _time(matched_revision, "event_timestamp", "timestamp")
                unsettled = any(e.get("event_type") in {
                    "PROTECTIVE_STOP_REPLACE_SUBMITTED", "PROTECTIVE_STOP_SUBMITTED",
                    "PROTECTIVE_STOP_UNCONFIRMED", "PROTECTIVE_STOP_ACK_TIMEOUT",
                } and (t := _time(e, "event_timestamp", "timestamp")) and ack < t <= fill_time
                    for e in relevant)
                if not unsettled:
                    trigger = num(matched_revision, "price")
        slippage = sign*(trigger-price) if trigger is not None and price is not None else None
        multiplier = row["multiplier"]
        dollars = slippage*qty*multiplier if slippage is not None and qty is not None and multiplier is not None else None
        exit_category = ("POST_FILL_RISK_REDUCTION" if role.startswith("POST_FILL_RISK") else
                         "EMERGENCY_EXIT" if "UNPROTECTED" in role or "EMERGENCY" in role else
                         "EOD" if "EOD" in role else "TARGET" if role.startswith("TARGET") else
                         "PROTECTIVE_STOP" if role == "PROTECTIVE_STOP" else "OTHER")
        if trigger is not None and row.get("actual_entry") is not None:
            offset = sign*(trigger-row["actual_entry"])
            if abs(offset) <= (row["min_tick"] or 0)/2:
                exit_category = "BREAKEVEN_STOP"
            elif offset > 0:
                exit_category = "PROFIT_PROTECTING_STOP"
        result.append(dict(
            date=row["date"], symbol=row["symbol"], direction=row["direction"], timeframe=row["timeframe"],
            trade_id=row["trade_id"], exec_id=fill["exec_id"], order_id=order, role=role, exit_category=exit_category,
            quantity=qty, exit_price=price, fill_time=fill.get("timestamp"), intended_stop=trigger,
            multiplier=multiplier, minimum_tick=row["min_tick"],
            stop_revision_evidence="ACK_BEFORE_BROKER_FILL_CROSS_CLOCK" if trigger is not None else None,
            stop_ack_event_id=matched_revision.get("event_id") if trigger is not None else None,
            signed_slippage_points=slippage, signed_slippage_ticks=ratio(slippage, row["min_tick"]),
            signed_slippage_dollars=dollars, slippage_planned_r=ratio(slippage, row["planned_stop_distance"]),
            slippage_retained_r=ratio(dollars, row["retained_risk"]) if row["r"] is not None else None,
            gross_pnl=(sign*(price-row["actual_entry"])*qty*multiplier if None not in
                       (price,row["actual_entry"],qty,multiplier) else None),
        ))
    return result


REPORT_SECTIONS = {
    "entry-displacement": {"entry_displacement_trades", "entry_displacement_thresholds"},
    "execution-quality": {"actual_execution_performance", "execution_quality_summary", "execution_latency_summary",
                          "execution_latency_trades", "stop_slippage_summary", "exit_executions",
                          "management_anomaly_summary", "matched_execution_comparison", "matched_reference_cohorts",
                          "unmatched_simulation"},
    "first-vs-second": {"first_vs_second_orb", "daily_orb_sequence", "conditional_second_trade_analysis",
                        "conditional_second_trade_rows", "orb_selection_scenario_comparison", "orb_selection_daily"},
    "etf": {"etf_strategy_performance", "etf_outlier_sensitivity", "etf_cost_sensitivity", "etf_futures_common_sessions"},
}
DOMAIN_COVERAGE = {
    "OFFICIAL_SIMULATION": "FUTURES_ORB", "ACTUAL_PAPER": "ACTUAL_PAPER",
    "MANAGEMENT_VALID_PAPER": "ACTUAL_PAPER", "MANAGEMENT_INVALID_PAPER": "ACTUAL_PAPER",
    "SHADOW_FUTURES": "SHADOW", "ETF_RESEARCH": "ETF",
    "ETF_LEGACY_FULL_DAY_MARK": "ETF", "STOCK_SETUP": "STOCK", "FLAG_RESEARCH": "FLAG",
    "FUTURES_SETUP": "FUTURES_SETUP",
}
HEALTHY = {"COMPLETE_HEALTHY_SESSION", "COMPLETE_NO_SIGNAL_SESSION", "SHADOW_ONLY_SESSION",
           "OFFICIAL_SIGNAL_EXECUTION_SKIPPED"}


def _scenario_reports(source):
    result = []
    for (scenario,), part in grouped(source, ("scenario_name",)):
        rows = [dict(date=r["date"], r=num(r, "total_R"), pnl=num(r, "total_pnl")) for r in part]
        rows.sort(key=lambda r: r["date"])
        outcomes = summary(rows)
        trade_count = sum(int(num(r, "selected_trade_count") or 0) for r in part)
        wins = sum(int(num(r, "wins") or 0) for r in part)
        losses = sum(int(num(r, "losses") or 0) for r in part)
        breakevens = sum(int(num(r, "breakeven_trades") or 0) for r in part)
        result.append(dict(
            scenario=scenario, evidence="HINDSIGHT_ORACLE" if scenario == "HIGHEST_QUALITY_ORB_ONLY" else "EXISTING_DAILY_RESEARCH",
            trade_count=trade_count, observed_sessions=len(part),
            trading_days=sum((num(r, "selected_trade_count") or 0) > 0 for r in part),
            wins=wins, losses=losses, breakevens=breakevens, win_rate=ratio(wins,wins+losses+breakevens),
            total_r=outcomes["total_r"], average_r_per_trade=ratio(outcomes["total_r"], trade_count),
            average_r_per_observed_session=outcomes["average_r"], profitable_session_rate=outcomes["win_rate"],
            daily_r_profit_factor=outcomes["profit_factor"], daily_r_max_drawdown=outcomes["max_drawdown_r"],
            daily_losing_streak=outcomes["max_consecutive_losses"],
            trade_level_profit_factor=None, trade_level_drawdown=None,
        ))
    return result


def build_reports(raw, issues, coverage, *, costs=COSTS, seed=17, draws=1000):
    inp = {alias: raw.get(name, []) for alias,name in INPUT_NAMES.items()}
    context = {(r["date"], r[rkey]): r for source,rkey in (
        (inp["signal"], "signal_id"), (raw.get("etf_orb_signals", []), "signal_id"),
    ) for r in source}
    for candidate in inp["candidate"]:
        key = candidate["date"], candidate.get("signal_id")
        if key[1]:
            context[key] = {**candidate, **context.get(key, {})}
    for outcome in inp["orb_outcomes"]:
        key = outcome["date"], outcome.get("signal_id")
        context[key] = {**outcome, **context.get(key, {})}
    sim = plans(inp["sim"], context, "OFFICIAL_SIMULATION", OFFICIAL)
    shadow = plans(inp["shadow"], context, "SHADOW_FUTURES", SHADOW)
    actual, entry, latency, exits = _execution(inp, context, issues)
    matched, unmatched_sim = match_execution(sim, actual, issues)
    for row in matched:
        parts = [e for e in exits if e["date"] == row["date"] and e["trade_id"] == row["trade_id"]]
        observed_slippage = [p for p in parts if p["signed_slippage_points"] is not None and p["quantity"]]
        row["weighted_stop_slippage_points"] = ratio(
            sum(p["signed_slippage_points"]*p["quantity"] for p in observed_slippage),
            sum(p["quantity"] for p in observed_slippage),
        )
        for field, role in (("risk_reduction_gross_pnl", "POST_FILL_RISK_REDUCTION"), ("emergency_exit_gross_pnl", "EMERGENCY_EXIT")):
            points = [p["gross_pnl"] for p in parts if p["exit_category"] == role]
            row[field] = sum(points) if points and all(x is not None for x in points) else None
        row["unattributed_difference_pnl"] = row["execution_minus_simulation_pnl"]
        sim_close, broker_close = timestamp(row["simulation_close"]), timestamp(row["broker_last_exit"])
        row["broker_vs_simulation_exit_seconds_cross_clock"] = (
            (broker_close-sim_close).total_seconds() if sim_close and broker_close else None
        )
    existing = {(row["date"], row["trade_id"]) for row in entry}
    for candidate in inp["candidate"]:
        if candidate.get("symbol") not in OFFICIAL or (candidate["date"], candidate["trade_id"]) in existing:
            continue
        entry.append(dict(_base(candidate, "CANDIDATE", entered=_time(candidate, "signal_confirmed_time")),
                          quote_evidence="NO_SUBMISSION_OBSERVED",
                          theoretical_entry=num(candidate, "entry_normalized", "entry_price"),
                          normalized_initial_stop=num(candidate, "stop_normalized"),
                          raw_strategy_stop=num(candidate, "stop_raw")))
    rank_sim, cond_sim = sequence(sim, "SIMULATION")
    rank_actual, cond_actual = sequence(actual, "ACTUAL")
    ranked, conditions = rank_sim+rank_actual, cond_sim+cond_actual
    rank_counts = []
    for (basis, position), part in grouped(ranked, ("basis", "position")):
        stats = summary(part)
        basis_total = measure(r["r"] for r in ranked if r["basis"] == basis)["total_r"]
        rank_counts.append(dict(basis=basis, position=position, **stats,
            incremental_second_trade_r=stats["total_r"] if position == 2 else None,
            second_share_of_total_r=(stats["total_r"]/basis_total if position == 2 and basis_total
                                     and stats["total_r"] is not None else None),
            improved_daily=sum((p["r"] or 0) > 0 for p in part) if position == 2 else None,
            worsened_daily=sum((p["r"] or 0) < 0 for p in part) if position == 2 else None,
            **_distribution((p.get("execution_minus_simulation_pnl") for p in part), "matched_difference"),
        ))
    others = _other_domains(raw)
    etf = others["ETF_RESEARCH"]
    for row in etf:
        signal = context.get((row["date"], row["signal_id"]), {})
        if not row["entered"] and (stamp := _time(signal, "breakout_candle_time")):
            row["entered"] = stamp.isoformat()
    all_trades = sim + actual + shadow + [row for part in others.values() for row in part]
    all_trades += [dict(row, domain="MANAGEMENT_VALID_PAPER" if row["management_valid"] else
                        "MANAGEMENT_INVALID_PAPER") for row in actual]
    summaries = []
    for (domain, model, symbol), part in grouped(all_trades, ("domain", "model", "symbol")):
        domain_coverage = [r for r in coverage if r["domain"] == DOMAIN_COVERAGE[domain]]
        sessions = {r["date"] for r in domain_coverage if r["status"] in HEALTHY}
        summaries.append(dict(
            domain=domain, model=model, symbol=symbol, **summary(part, sessions),
            complete_healthy_sessions=len(sessions),
            no_signal_sessions=sum(r["status"] == "COMPLETE_NO_SIGNAL_SESSION" for r in domain_coverage),
            incomplete_sessions=sum(r["status"] not in HEALTHY | {"BOT_NOT_STARTED"} for r in domain_coverage),
            **bootstrap(ordered(part), seed, draws),
        ))
    for (domain,), part in grouped(sim + actual, ("domain",)):
        healthy = {r["date"] for r in coverage if r["domain"] == DOMAIN_COVERAGE[domain] and r["status"] in HEALTHY}
        summaries.append(dict(domain=domain, model="AS_RECORDED", symbol="ALL_OFFICIAL",
                              **summary(part, healthy), **bootstrap(ordered(part), seed, draws)))
    cohorts = []
    for cohort, eligible in (
        ("ALL_AVAILABLE", lambda r: True),
        ("RECENT_REFERENCE_2026_11_23_TO_12_22", lambda r: "2026-11-23" <= r["date"] <= "2026-12-22"),
    ):
        for symbol in ("ALL_OFFICIAL", *sorted(OFFICIAL)):
            pair = [r for r in matched if eligible(r) and (r["symbol"] == symbol or symbol == "ALL_OFFICIAL")
                    and r["execution_minus_simulation_pnl"] is not None]
            if pair:
                cohorts.append(dict(
                    cohort=cohort, symbol=symbol, trades=len(pair), management_valid=sum(r["management_valid"] for r in pair),
                    actual_net_pnl=sum(r["pnl"] for r in pair),
                    simulated_pnl=sum(r["simulation_pnl"] for r in pair),
                    execution_minus_simulation_pnl=sum(r["execution_minus_simulation_pnl"] for r in pair),
                    simulated_r=measure(r["simulation_r"] for r in pair)["total_r"],
                    actual_comparable_r=measure(r["r"] for r in pair)["total_r"],
                ))

    def period(row, scale):
        day = date.fromisoformat(row["date"])
        year, week, _ = day.isocalendar()
        return row["date"] if scale == "daily" else f"{year}-W{week:02d}" if scale == "weekly" else row["date"][:7]

    outliers, etf_costs = _etf_sensitivities(etf, costs)
    runner = paired_runners(raw.get("futures_orb_runner_comparison", []), sim)
    runner_funnel = [
        dict(symbol=symbol, selected=len(part),
             reached_1_5_r=sum(bool(r["hit_1_5r_at"]) for r in part),
             reached_2_r=sum(bool(r["hit_2r_at"]) for r in part),
             runner_allocated=sum((r["runner_contracts"] or 0)>0 for r in part),
             paired_runner_underlying_trades=len({(r["date"], r["trade_id"]) for r in runner if r["symbol"] == symbol}))
        for (symbol,), part in grouped(sim, ("symbol",))
    ]
    comparable_etf = []
    by_domain = defaultdict(set)
    for row in coverage:
        if row["status"] in HEALTHY:
            by_domain[row["domain"]].add(row["date"])
    common = by_domain["ETF"] & by_domain["FUTURES_ORB"]
    for (domain, model, symbol), part in grouped(
        [r for r in etf+sim if r["date"] in common], ("domain", "model", "symbol")
    ):
        comparable_etf.append(dict(domain=domain, model=model, symbol=symbol, **summary(part, common)))
    stock = others["STOCK_SETUP"]
    overlap = []
    for (day, symbol, direction), part in grouped(stock, ("date", "symbol", "direction")):
        for i, a in enumerate(ordered(part)):
            for b in ordered(part)[i+1:]:
                t1, t2 = timestamp(a["entered"]), timestamp(b["entered"])
                if a["model"] != b["model"] and t1 and t2 and abs((t2-t1).total_seconds()) <= 15*60:
                    overlap.append(dict(date=day, symbol=symbol, direction=direction,
                                        signal_a=a["signal_id"], signal_b=b["signal_id"],
                                        seconds_apart=abs((t2-t1).total_seconds())))
    for r in all_trades:
        t = timestamp(r["entered"])
        if t:
            t = t.astimezone(ET)
        r["entry_half_hour_et"] = f"{t.hour:02d}:{'00' if t.minute < 30 else '30'}" if t else None
    execution_quality = _execution_groups(actual, exits)
    score_stats = []
    for key in ("quality_score", "quality_bucket"):
        for (domain, symbol, value), part in grouped(sim+actual, ("domain", "symbol", key)):
            score_stats.append(dict(domain=domain, symbol=symbol, grouping=key, value=value, **summary(part),
                                    **_distribution((r.get("signed_entry_displacement_r") for r in part), "entry_displacement"),
                                    **_distribution((r.get("execution_minus_simulation_pnl") for r in part), "matched_difference")))
    score_correlation = []
    for (domain, symbol), part in grouped(sim+actual, ("domain", "symbol")):
        values = [(r["quality_score"], r["r"]) for r in part if None not in (r["quality_score"],r["r"])]
        if len(values) >= 3:
            xs, ys = zip(*values)
            center_x, center_y = mean(xs), mean(ys)
            vx, vy = sum((x-center_x)**2 for x in xs), sum((y-center_y)**2 for y in ys)
            cov = sum((x-center_x)*(y-center_y) for x,y in values)
            correlation = ratio(cov, (vx*vy)**.5)
        else:
            correlation = None
        score_correlation.append(dict(domain=domain, symbol=symbol, paired_observations=len(values),
                                      pearson_r=correlation, small_sample=len(values) < 30))
    return {
        "cumulative_performance_summary": summaries,
        **{f"{scale}_performance": _performance(
            [dict(row, period=period(row, scale)) for row in all_trades],
            ("domain", "model", "symbol", "period"),
        ) for scale in ("daily", "weekly", "monthly")},
        "version_performance": _performance(all_trades, ("domain", "strategy_version", "execution_version", "model", "symbol")),
        "official_simulation_performance": sim,
        "actual_execution_performance": actual, "management_anomaly_summary": [r for r in actual if not r["management_valid"]],
        "matched_execution_comparison": matched, "unmatched_simulation": unmatched_sim,
        "matched_reference_cohorts": cohorts,
        "entry_displacement_trades": ordered(entry),
        "entry_displacement_thresholds": [
            item for label, field in (
                ("PRE_SUBMISSION_BID_ASK", "pre_submission_signed_displacement_r"),
                ("LOW_CONFIDENCE_LAST_PROXY", "last_price_displacement_r"),
                ("RETROSPECTIVE_FILL_DISPLACEMENT_ANALYSIS", "signed_entry_displacement_r"),
            ) for item in thresholds(ordered(entry), label, field)
        ],
        "execution_quality_summary": execution_quality,
        "execution_latency_trades": latency,
        "execution_latency_summary": [
            dict(interval=interval, clock_basis=clock, total_rows=len(part),
                 missing=sum(r["status"]=="MISSING" for r in part),
                 inconsistent_clock=sum(r["status"]=="INCONSISTENT_CLOCK" for r in part),
                 cross_clock_outliers=sum(r["status"]=="CROSS_CLOCK_OUTLIER" for r in part),
                 **_distribution((r["seconds"] for r in part), "seconds"))
            for (interval,clock),part in grouped(latency, ("interval","clock_basis"))
        ],
        "exit_executions": exits,
        "stop_slippage_summary": [
            dict(symbol=symbol, stop_fills=len(part),
                 missing_applicable_stop=sum(r["intended_stop"] is None for r in part),
                 weighted_exit_price=ratio(sum((r["exit_price"] or 0)*(r["quantity"] or 0) for r in part),
                                           sum((r["quantity"] or 0) for r in part if r["exit_price"] is not None)),
                 **{key: value for field in ("points", "ticks", "dollars")
                    for key, value in _distribution((r[f"signed_slippage_{field}"] for r in part), f"slippage_{field}").items()},
                 **_distribution((r["slippage_planned_r"] for r in part), "slippage_planned_r"),
                 **_distribution((r["slippage_retained_r"] for r in part), "slippage_retained_r"))
            for (symbol,),part in grouped([r for r in exits if r["role"]=="PROTECTIVE_STOP"], ("symbol",))
        ],
        "first_vs_second_orb": rank_counts,
        "daily_orb_sequence": ranked,
        "conditional_second_trade_rows": conditions,
        "conditional_second_trade_analysis": _performance(conditions, ("basis","condition_type","condition")),
        "orb_selection_scenario_comparison": _scenario_reports(raw.get("futures_orb_alternative_scenarios", [])),
        "orb_selection_daily": raw.get("futures_orb_alternative_scenarios", []),
        "symbol_performance": _performance(sim+actual+shadow, ("domain","symbol","model")),
        "orb_timeframe_performance": _performance(sim+actual+shadow, ("domain","timeframe","direction","symbol")),
        "time_of_day_performance": _performance(all_trades, ("domain","model","entry_half_hour_et","direction")),
        "quality_score_performance": score_stats, "quality_score_correlation": score_correlation,
        "runner_management_pairs": runner, "runner_sample_coverage": runner_funnel,
        "runner_management_comparison": [
            dict(model=model, hindsight="MAX_FAVORABLE" in model, **summary(part),
                 official_r_on_same_trades=sum(r["official_r"] for r in part),
                 paired_incremental_r=sum(r["incremental_r"] for r in part),
                 **_distribution((r["runner_r"] for r in part), "runner_r"))
            for (model,),part in grouped(runner, ("model",))
        ],
        "runner_monthly_performance": [
            dict(model=model, month=month, **summary(part), paired_incremental_r=sum(r["incremental_r"] for r in part))
            for (model, month), part in grouped(runner, ("model", "month"))
        ],
        "shadow_strategy_performance": _performance(shadow, ("symbol","model")),
        "shadow_selection_counts": [
            dict(symbol=symbol, detected_signals=sum(r["symbol"]==symbol for r in inp["signal"]),
                 eligible=sum(truth(r.get("trade_allowed")) for r in part), skipped=sum(not truth(r.get("trade_allowed")) for r in part),
                 skip_reasons=dict((str(reason), len(gr)) for (reason,),gr in grouped(
                     [r for r in part if not truth(r.get("trade_allowed"))],("skip_reason",))))
            for (symbol,),part in grouped(inp["shadow"], ("symbol",))
        ],
        "etf_strategy_performance": [
            dict(symbol=symbol, stop_model=model, **summary(part, by_domain["ETF"]),
                 stop_exits=sum("STOP" in str(r["exit_reason"]) for r in part),
                 eod_exits=sum(r["eod_exit"] for r in part))
            for (symbol,model),part in grouped(etf, ("symbol","model"))
        ],
        "etf_outlier_sensitivity": outliers, "etf_cost_sensitivity": etf_costs,
        "etf_futures_common_sessions": comparable_etf,
        "stock_strategy_performance": [
            dict(model=model, direction=direction, **summary(part, by_domain["STOCK"]))
            for (model, direction), part in grouped(stock, ("model", "direction"))
        ],
        "stock_symbol_performance": _performance(stock, ("symbol","model","direction")),
        "stock_setup_overlap": overlap,
        "flag_strategy_performance": [
            dict(model=model, direction=direction, **summary(part, by_domain["FLAG"]))
            for (model, direction), part in grouped(others["FLAG_RESEARCH"], ("model", "direction"))
        ],
        "futures_setup_performance": _performance(others["FUTURES_SETUP"], ("model","direction","symbol")),
        "research_trade_rows": all_trades,
    }


EMPTY_COLUMNS = {
    "research_data_manifest": ("date", "kind", "source", "sha256", "bytes", "status", "rows"),
    "research_data_quality_report": ("date", "kind", "issue", "identity", "source", "details"),
    "research_session_coverage": ("date", "domain", "status", "missing_file_types", "evidence_rows"),
    "entry_displacement_trades": ("date", "symbol", "trade_id", "signed_entry_displacement_r", "quote_evidence"),
    "execution_latency_trades": ("date", "symbol", "trade_id", "interval", "clock_basis", "seconds", "status"),
    "exit_executions": ("date", "symbol", "trade_id", "exec_id", "exit_category", "intended_stop", "signed_slippage_points"),
    "matched_execution_comparison": ("date", "symbol", "trade_id", "simulation_trade_id", "match_status",
                                     "simulation_risk", "retained_risk", "execution_minus_simulation_pnl"),
    "conditional_second_trade_rows": ("date", "basis", "trade_id", "first_trade_id", "condition_type", "condition", "r"),
}


def _write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    if not keys:
        keys = list(EMPTY_COLUMNS.get(path.stem, ("date", "symbol", "model", "trades", "resolved", "total_r")))
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True, default=str) if isinstance(v, (list,dict,tuple)) else v
                             for k,v in row.items()})
    return keys


def _markdown(report, meta):
    def show(value):
        return "unavailable" if value is None else f"{value:,.3f}" if isinstance(value,float) else str(value)
    md = ["# ThreeBarPlay historical research", "",
          f"Schema {SCHEMA}. {meta['sample_label']}. Source range: {meta['earliest_source']} to {meta['latest_source']}.",
          "Offline descriptive research only. No model is promoted to order selection.",
          "", "## Coverage", "",
          f"{meta['source_files']} input files; {meta['data_quality_issues']} ingestion issues. "
          "See the manifest and strategy-specific coverage tables. Missing files are not zero-signal days.",
          "", "## Main results", "",
          "| Domain | Model | Symbol | Trades | Comparable R | Total R | Net $ |",
          "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for row in report["cumulative_performance_summary"]:
        if row["domain"] in {"STOCK_SETUP","FLAG_RESEARCH","FUTURES_SETUP"} and row["symbol"] not in {"ALL_OFFICIAL"}:
            continue
        md.append("| " + " | ".join(show(row.get(k)) for k in (
            "domain","model","symbol","trades","resolved","total_r","net_pnl",
        )) + " |")
    md.extend(["", "## Execution and sequencing", ""])
    matched = [r for r in report["matched_execution_comparison"] if r["execution_minus_simulation_pnl"] is not None]
    md.append(f"- {len(matched)} verified dollar matches; aggregate execution minus simulation: "
              + show(sum(r["execution_minus_simulation_pnl"] for r in matched) if matched else None))
    recent = next((row for row in report["matched_reference_cohorts"] if row["cohort"].startswith("RECENT")
                   and row["symbol"] == "ALL_OFFICIAL"), None)
    if recent:
        md.append(f"- Nov 23-Dec 22, 2026 matched reference: {recent['trades']} trades; PAPER "
                  f"{show(recent['actual_net_pnl'])} USD vs simulated {show(recent['simulated_pnl'])} USD; "
                  f"difference {show(recent['execution_minus_simulation_pnl'])} USD.")
    invalid = report["management_anomaly_summary"]
    md.append(f"- {len(invalid)} invalid or not explicitly validated executions; actual net: "
              + show(sum(r["pnl"] for r in invalid if r["pnl"] is not None) if invalid else None))
    md.extend(f"- {row['basis']} trade #{row['position']}: {row['trades']} rows; total R {show(row['total_r'])}."
              for row in report["first_vs_second_orb"] if row["position"] in {1,2})
    entry = report["entry_displacement_trades"]
    stop = [r for r in report["exit_executions"] if r["role"] == "PROTECTIVE_STOP"]
    md.extend(["", "## Displacement and outcomes", "",
               f"- Primary causal quote R available for {sum(r.get('pre_submission_signed_displacement_r') is not None for r in entry)} candidates.",
               f"- Fill R available for {sum(r.get('signed_entry_displacement_r') is not None for r in entry)} candidates, retrospective only.",
               f"- Confirmed stop trigger matched to {sum(r['intended_stop'] is not None for r in stop)} of {len(stop)} stop fills.",
               f"- {len(report['runner_management_pairs'])} runner-method/official pairs on "
               f"{sum(row['paired_runner_underlying_trades'] for row in report['runner_sample_coverage'])} "
               "underlying trades. Maximum favorable exit is a hindsight benchmark.",
               f"- {sum(r['trades'] for r in report['stock_strategy_performance'])} stock signals; "
               f"{len(report['stock_setup_overlap'])} nearby 3-Bar/4-Bar pairs. These are not independent executable trades.",
               f"- {meta['unique_flag_signals']} distinct flag signals. Stop A and Stop B are separate; "
               "older records without event order remain unresolved.",
               "", "## Research checks", ""])
    for row in report["quality_score_correlation"]:
        if row["domain"] == "OFFICIAL_SIMULATION":
            md.append(f"- {row['symbol']} simulated score-to-R correlation: {show(row['pearson_r'])} "
                      f"on {row['paired_observations']} observations.")
    for row in report["etf_outlier_sensitivity"]:
        if row["symbol"] == "SPY" and row["model"] == "1_5_ATR" and row["requested_exclusions"] == 5:
            md.append(f"- SPY 1.5 ATR after removing its {row['excluded']} largest winners: {show(row['total_r'])}R.")
    stressed = [row for row in report["etf_cost_sensitivity"] if row["symbol"] == "SPY" and row["model"] == "1_5_ATR"]
    if stressed:
        high_cost = max(stressed, key=lambda r: r["hypothetical_cost_r"])
        md.append(f"- SPY 1.5 ATR at {show(high_cost['hypothetical_cost_r'])}R hypothetical cost per trade: "
                  f"{show(high_cost['total_r'])}R. Costs and outlier removal are separate stress tests.")
    md.extend([
               "", "## Limitations", "",
               "Use the timeframe, quality, runner, shadow, ETF cost and outlier tables for subgroup detail. "
               "Subsets do not replay account equity, trade slots or exposure. Legacy schemas and clocks limit causal comparisons. "
               "Unknown strategy versions and different stop models should not be interpreted as a single frozen build. "
               "Small samples, correlated observations and multiple comparisons require chronological holdout or forward validation.",
               "", "## Output files", ""])
    md.extend(f"- [{name}.csv]({name}.csv): {count} rows" for name,count in meta["csv_rows"].items())
    return "\n".join(md) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, action="append", required=True, help="Source folder or ZIP; repeat for archives.")
    parser.add_argument("--output-dir", type=Path, default=Path("research_output"))
    parser.add_argument("--start-date", type=date.fromisoformat)
    parser.add_argument("--end-date", type=date.fromisoformat)
    parser.add_argument("--report", choices=["all", *REPORT_SECTIONS], default="all")
    parser.add_argument("--sample-label", choices=["historical", "in-sample", "out-of-sample", "forward-shadow"], default="historical")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--etf-cost-r", type=float, action="append", help="Repeat to override hypothetical round-trip costs.")
    options = parser.parse_args(argv)
    if options.start_date and options.end_date and options.start_date > options.end_date:
        parser.error("start date must not follow end date")
    if any(not path.exists() for path in options.data_dir):
        parser.error("one or more source paths do not exist")
    costs = options.etf_cost_r if options.etf_cost_r is not None else COSTS
    if any(not isfinite(v) or v < 0 for v in costs) or options.bootstrap_draws < 0:
        parser.error("costs and draw count must be finite and nonnegative")
    start, end = (value.isoformat() if value else None for value in (options.start_date, options.end_date))
    raw, manifest, issues, coverage = load([path.resolve() for path in options.data_dir], start, end)
    report = build_reports(raw, issues, coverage, costs=costs, seed=options.seed, draws=options.bootstrap_draws)
    selected = report if options.report == "all" else {key: report[key] for key in sorted(REPORT_SECTIONS[options.report])}
    selected = dict(selected, research_data_manifest=manifest, research_data_quality_report=issues,
                    research_session_coverage=coverage)
    destination = options.output_dir.resolve()
    # Output names are never source names, and symlink redirects are refused.
    destination.mkdir(parents=True, exist_ok=True)
    filenames = [f"{key}.csv" for key in selected] + ["research_summary.json", "research_report.md"]
    if any((destination / name).exists() or (destination / name).is_symlink() for name in filenames):
        parser.error("choose an unused output directory; reports are never overwritten")
    files = {}
    for key, rows in selected.items():
        files[key] = _write_csv(destination / f"{key}.csv", rows)
    meta = dict(
        schema_version=SCHEMA, generated_at_utc=datetime.now(timezone.utc).isoformat(), start_date=start, end_date=end,
        earliest_source=min((r["date"] for r in manifest), default=None), latest_source=max((r["date"] for r in manifest), default=None),
        source_files=len(manifest), data_quality_issues=len(issues), sample_label=options.sample_label,
        research_only=True, seed=options.seed, bootstrap_draws=options.bootstrap_draws,
        displacement_thresholds=THRESHOLDS, etf_cost_r=costs, displacement_scenarios_per_evidence=1+2*len(THRESHOLDS),
        csv_rows={key:len(rows) for key,rows in selected.items()}, csv_columns=files,
        unique_flag_signals=len(raw.get("flag_setup_signals", [])),
    )
    (destination / "research_summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    (destination / "research_report.md").write_text(_markdown(report, meta), encoding="utf-8")
    print(f"Offline research saved to {destination} ({len(files)} CSV reports).")
    return meta


def _same_signal(a, b):
    if any(a.get(key) != b.get(key) for key in ("symbol", "direction", "timeframe")):
        return False
    if a.get("con_id") is not None and b.get("con_id") is not None:
        return a["con_id"] == b["con_id"]
    a_month, b_month = a.get("contract_month"), b.get("contract_month")
    month_matches = (not a_month or not b_month or a_month == b_month or
                     (a.get("contract") and a.get("contract") == b.get("contract") and
                      min(len(str(a_month)), len(str(b_month))) == 6 and str(a_month)[:6] == str(b_month)[:6]))
    return month_matches and not (a.get("contract") and b.get("contract") and a["contract"] != b["contract"])


def match_execution(sim, actual, issues):
    by_signal = defaultdict(list)
    for row in sim:
        if row.get("signal_id"):
            by_signal[row["date"], row["signal_id"]].append(row)
    matched, used = [], set()
    for row in actual:
        choices = [p for p in by_signal[row["date"], row.get("signal_id")] if _same_signal(row, p)]
        plan = choices[0] if len(choices) == 1 else None
        if len(choices) > 1:
            issues.append(dict(date=row["date"], kind="matched", issue="AMBIGUOUS_SIGNAL_MATCH",
                               identity=row["trade_id"]))
        if plan:
            used.add((plan["date"], plan["trade_id"]))
        comparable = plan is not None and plan["compatible"] is not False
        delta = row["pnl"]-plan["pnl"] if comparable and row["pnl"] is not None and plan["pnl"] is not None else None
        delta_r = row["r"]-plan["r"] if comparable and row["r"] is not None and plan["r"] is not None else None
        row["execution_minus_simulation_pnl"] = delta
        row["execution_minus_simulation_r"] = delta_r
        matched.append(dict(
            row, simulation_trade_id=plan["trade_id"] if plan else None,
            match_status=("NO_VERIFIED_SIMULATION" if plan is None else
                          "MATCHED_NONCOMPARABLE" if not comparable else "MATCHED"),
            simulation_pnl=plan["pnl"] if plan else None,
            simulation_r=plan["r"] if plan else None, simulation_risk=plan["risk"] if plan else None,
            simulation_close=plan.get("closed") if plan else None,
            simulation_stop=plan.get("stop_price") if plan else None,
            simulation_target_1_5r=plan.get("target_1_5r") if plan else None,
            simulation_target_2r=plan.get("target_2r") if plan else None,
            simulation_execution_comparable=plan["compatible"] if plan else None,
        ))
    return matched, [p for p in sim if (p["date"], p["trade_id"]) not in used]


def sequence(rows, mode):
    """Preserve the recorded hierarchy; tied/missing input without rank is unknown."""
    ranked, conditions = [], []
    for (_,), day in grouped(rows, ("date",)):
        rank_key = "selection_rank"
        chronology = [timestamp(row.get("entered")) for row in day]
        ranks = [row.get(rank_key) for row in day]
        ranks_present = mode == "SIMULATION" and all(r is not None for r in ranks) and len(set(ranks)) == len(ranks)
        tied = len(set(chronology)) < len(day)
        if len(day) > 1 and not ranks_present and (None in chronology or tied):
            ranked.extend(dict(row, basis=mode, position=None, order_status="ORDER_UNAVAILABLE") for row in day)
            continue
        day = sorted(day, key=lambda row: row[rank_key]) if ranks_present else ordered(day)
        ranked.extend(dict(row, basis=mode, position=i, order_status="OBSERVED") for i,row in enumerate(day, 1))
        if len(day) < 2:
            continue
        first, second = day[:2]
        closed = timestamp(first.get("causal_closed") if mode == "SIMULATION" else first.get("closed"))
        second_time = timestamp(second.get("selection_time" if mode == "SIMULATION" else "entered"))
        result = first["r"]
        final_group = "UNKNOWN" if result is None else "WIN" if result > 0 else "LOSS" if result < 0 else "BREAKEVEN"
        causal = "STATE_UNAVAILABLE"
        if closed and second_time and closed < second_time:
            # Commission receipt is the actual closure evidence used here.
            causal = "CLOSED_" + final_group if final_group != "UNKNOWN" else "CLOSED_RESULT_UNAVAILABLE"
        elif closed and second_time and closed > second_time:
            partial = timestamp(first.get("causal_hit_1_5r_at" if mode == "SIMULATION" else "hit_1_5r_at"))
            causal = "OPEN_AFTER_1_5R" if partial and partial < second_time else "STILL_OPEN"
        if mode == "SIMULATION" and second_time and timestamp(first["closed"]) and closed:
            if timestamp(first["closed"]) <= second_time <= closed:
                causal = "STATE_UNAVAILABLE"
        conditions.extend(dict(second, basis=mode, condition=group, condition_type=kind,
                               first_trade_id=first["trade_id"], first_closed_at=first["closed"],
                               second_decision_time=second_time.isoformat() if second_time else None)
                          for kind, group in (("CAUSAL_AT_DECISION", causal), ("RETROSPECTIVE_FINAL_RESULT", final_group)))
    return ranked, conditions


def _other_domains(raw):
    result = defaultdict(list)
    for row in raw.get("etf_orb_outcomes", []):
        if row.get("symbol") not in {"SPY", "QQQ"}:
            continue
        reason = str(row.get("trade_result_classification", "")).upper()
        legacy = get(row, "trade_result_classification") is None
        outcome = num(row, "trade_result_R") if reason in {"WIN", "LOSS", "BREAKEVEN"} else None
        if legacy:
            # Older full-day marks do not establish an executable trade outcome.
            domain, outcome = "ETF_LEGACY_FULL_DAY_MARK", num(row, "full_day_result_R")
        else:
            domain = "ETF_RESEARCH"
        result[domain].append(dict(_base(
            row, domain, model=row["stop_model"], result=outcome,
            entered=_time(row, "breakout_candle_time"), close=_time(row, "trade_exit_time"),
        ), stop_hit=truth(row.get("stop_hit")), eod_exit=str(row.get("trade_exit_reason", "")).startswith("EOD"),
            risk=num(row, "risk_points")))

    for signals, outcomes, key, domain in (
        ("setup_signals", "setup_outcomes", "signal_id", "STOCK_SETUP"),
        ("futures_setup_signals", "futures_setup_outcomes", "futures_signal_id", "FUTURES_SETUP"),
        ("flag_setup_signals", "flag_setup_outcomes", "flag_setup_id", "FLAG_RESEARCH"),
    ):
        by_id = {(r["date"], r[key]): r for r in raw.get(outcomes, [])}
        for signal in raw.get(signals, []):
            row = {**signal, **by_id.get((signal["date"], signal[key]), {})}
            entered = _time(row, "trigger_timestamp", "breakout_time", "detection_time")
            if domain == "FLAG_RESEARCH":
                for model in ("a", "b"):
                    for level, target_r in (("1_5", 1.5), ("2", 2.0)):
                        evidence = row.get(f"stop_{model}_result_{level}r")
                        data_status = row.get(f"stop_{model}_data_status")
                        if not evidence:
                            first = str(row.get("first_outcome", ""))
                            if first == f"STOP_{model.upper()}_HIT":
                                evidence = "STOP_HIT"
                            elif first == f"TARGET_{level}R_STOP_{model.upper()}_HIT":
                                evidence = "TARGET_HIT"
                            else:
                                evidence = "LEGACY_ORDER_UNKNOWN"
                        result[domain].append(dict(_base(
                            row, domain, model=f"STOP_{model.upper()}_TARGET_{target_r:g}R",
                            result=-1.0 if evidence == "STOP_HIT" else target_r if evidence == "TARGET_HIT" else None,
                            entered=entered, close=_time(row, f"stop_{model}_terminal_time" if level == "2" else f"stop_{model}_1_5r_time"),
                        ), exit_reason=evidence, data_status=data_status, mfe=num(row, f"max_favorable_R_stop_{model}"),
                            mae=num(row, f"max_adverse_R_stop_{model}"), risk=num(row, f"risk_{model}")))
            else:
                outcome = get(row, "outcome")
                entry, target = num(row, "entry_trigger"), num(row, "target_price")
                risk = num(row, "risk_per_share", "risk_points")
                signed = -1.0 if outcome == "STOP_HIT" else (
                    ratio(abs(target-entry), risk) if outcome == "TARGET_HIT" and None not in (entry, target) else None)
                result[domain].append(_base(row, domain, model=row.get("setup_type"), result=signed,
                                            entered=entered, close=_time(row, "outcome_timestamp")))
    return result


def paired_runners(raw, sim):
    allowed = {(row["date"], row["trade_id"]): row for row in sim if (row["runner_contracts"] or 0) > 0}
    outcomes = defaultdict(dict)
    for row in raw:
        key = (row["date"], row["paper_plan_id"])
        if (key in allowed and "NO ACTIVE RUNNER" not in str(row.get("method_notes", "")).upper()
                and (r := num(row, "total_trade_R_with_method")) is not None):
            outcomes[key][row["method_name"]] = (r,row)
    pairs = []
    for key, methods in outcomes.items():
        official = methods.get("OFFICIAL_1_0_ATR_TRAIL")
        if not official:
            continue
        for name, (value, row) in methods.items():
            pairs.append(dict(allowed[key], model=name, r=value, pnl=num(row, "total_trade_pnl_with_method"), official_r=official[0],
                              incremental_r=value-official[0], runner_r=num(row, "runner_R"),
                              hindsight="MAX_FAVORABLE" in name, month=key[0][:7],
                              runner_mfe=num(row, "max_favorable_R")))
    return pairs


def _etf_sensitivities(rows, costs):
    outliers, sensitivity = [], []
    for (symbol, model), part in grouped(rows, ("symbol", "model")):
        values = [r["r"] for r in ordered(part) if r["r"] is not None]
        wins = sorted((v for v in values if v > 0), reverse=True)
        for drop in (0, 1, 3, 5):
            removed = wins[:drop]
            remaining = values.copy()
            for value in removed:
                remaining.remove(value)
            outliers.append(dict(symbol=symbol, model=model, requested_exclusions=drop, excluded=len(removed),
                                 largest_winner=max(wins, default=None), five_largest_winners=wins[:5],
                                 share_gross_wins_top_1=ratio(sum(wins[:1]), sum(wins)),
                                 share_gross_wins_top_5=ratio(sum(wins[:5]), sum(wins)), **measure(remaining)))
        for cost in costs:
            sensitivity.append(dict(symbol=symbol, model=model, hypothetical_cost_r=cost,
                                    **measure(v-cost for v in values)))
    return outliers, sensitivity


def _bucket(value, thresholds, labels):
    return "UNKNOWN" if value is None else next((label for cap,label in zip(thresholds, labels) if value < cap), labels[-1])


def _execution_groups(actual, exits):
    stop_by_trade = defaultdict(list)
    exit_categories = defaultdict(set)
    by_key = {(row["date"], row["trade_id"]): row for row in actual}
    for row in exits:
        key = row["date"], row["trade_id"]
        exit_categories[key].add(row["exit_category"])
        if row["signed_slippage_points"] is not None and row["quantity"]:
            stop_by_trade[key].append(row)
    for row in actual:
        key = row["date"], row["trade_id"]
        stop = stop_by_trade[key]
        row["weighted_stop_slippage_points"] = ratio(
            sum(e["signed_slippage_points"]*e["quantity"] for e in stop), sum(e["quantity"] for e in stop))
        row["exit_categories"] = "|".join(sorted(exit_categories[key])) or "UNKNOWN"
        row["entry_displacement_bucket"] = _bucket(row["signed_entry_displacement_r"], (-.30, 0, .30, .50),
                                                   ("FAVORABLE_GE_0.30", "FAVORABLE_LT_0.30", "ADVERSE_LT_0.30", "0.30_TO_0.50", "ADVERSE_GE_0.50"))
        row["latency_bucket"] = _bucket(row.get("confirmation_to_submission_seconds"), (5, 15, 30),
                                         ("LT_5S", "5_TO_15S", "15_TO_30S", "GE_30S"))
    for row in exits:
        trade = by_key[row["date"], row["trade_id"]]
        for field in ("management_valid", "quality_score"):
            row[field] = trade[field]
    result = []
    for key in ("symbol", "direction", "timeframe", "quality_score", "quality_bucket", "exit_categories",
                "entry_displacement_bucket", "latency_bucket", "management_valid"):
        for (value,), part in grouped(actual, (key,)):
            result.append(dict(
                group=key, value=value, **summary(part),
                resized=sum((row["risk_reduction_quantity"] or 0) > 0 for row in part),
                management_anomalies=sum(not row["management_valid"] for row in part),
                **_distribution((r["risk_reduction_quantity"] for r in part), "quantity_reduction"),
                **_distribution((r["retained_quantity"] for r in part), "retained_quantity"),
                **_distribution((r["signed_entry_displacement_r"] for r in part), "entry_displacement_r"),
                **_distribution((r["weighted_stop_slippage_points"] for r in part), "adverse_stop_slippage_points"),
                **_distribution((r["execution_minus_simulation_pnl"] for r in part), "matched_difference_dollars"),
            ))
    return result


if __name__ == "__main__":
    main()
