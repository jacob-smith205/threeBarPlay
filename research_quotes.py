"""Optional top-of-book telemetry. No order APIs or strategy dependencies."""

from datetime import datetime, timezone
from math import isfinite

QUOTE_FIELDS = (
    "quote_bid", "quote_ask", "quote_last", "quote_bid_size", "quote_ask_size",
    "quote_timestamp", "quote_age_seconds", "quote_source", "quote_market_data_type",
    "quote_status", "quote_bid_ask_valid", "pre_submission_price", "quote_sampled_at",
    "quote_order_boundary_at", "quote_bid_timestamp", "quote_ask_timestamp", "quote_last_timestamp",
)


def finite(value):
    try:
        result = float(value)
        return result if isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def timestamp(value):
    """Only accept explicitly zoned evidence for causal research."""
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo is not None else None


def quote_snapshot(values, times, now, direction, max_age=5.0):
    """Select the correct side of a fresh, real-time two-sided quote."""
    row = {f"quote_{field}": finite(values.get(field))
           for field in ("bid", "ask", "last", "bid_size", "ask_size")}
    row.update(quote_sampled_at=now.isoformat(), quote_status="NO_FRESH_QUOTE",
               quote_market_data_type=values.get("market_data_type"), quote_bid_ask_valid=False)
    row.update({f"quote_{side}_timestamp": times.get(side) for side in ("bid", "ask", "last")})
    ages = {key: (now - stamp).total_seconds() for key, value in times.items()
            if (stamp := timestamp(value)) is not None}
    fresh = lambda key: 0 <= ages.get(key, float("inf")) <= max_age
    live = values.get("market_data_type") == 1
    bid, ask, last = (row[f"quote_{side}"] for side in ("bid", "ask", "last"))
    valid = bool(bid and ask and 0 < bid <= ask and fresh("bid") and fresh("ask"))
    row["quote_bid_ask_valid"] = live and valid
    if not live:
        row["quote_status"] = "DELAYED_FROZEN_OR_UNKNOWN"
    elif valid and direction in {"LONG", "SHORT"}:
        side = "ask" if direction == "LONG" else "bid"
        row.update(quote_status="VALID_BID_ASK", quote_source="IBKR_TOP_OF_BOOK_RECEIPT",
                   quote_timestamp=times[side], quote_age_seconds=max(ages["bid"], ages["ask"]),
                   pre_submission_price=row[f"quote_{side}"])
    elif last is not None and last > 0 and fresh("last"):
        row.update(quote_status="LAST_ONLY", quote_source="IBKR_LAST_RECEIPT",
                   quote_timestamp=times["last"], quote_age_seconds=ages["last"],
                   pre_submission_price=last)
    elif times:
        row["quote_status"] = "STALE_OR_INVALID"
    if "quote_timestamp" not in row and ages:
        newest = min(ages, key=ages.get)
        row.update(quote_timestamp=times[newest], quote_age_seconds=ages[newest])
    return row


class QuoteCache:
    """Track individual price tick receipt times, not unrelated ticker updates."""

    def __init__(self):
        self.values = {}
        self.times = {}

    def update(self, ticker):
        market_type = getattr(ticker, "marketDataType", None)
        if self.values.get("market_data_type") != market_type:
            self.values.clear()
            self.times.clear()
        self.values["market_data_type"] = market_type
        mapping = {1: "bid", 2: "ask", 4: "last", 66: "bid", 67: "ask", 68: "last"}
        for tick in getattr(ticker, "ticks", ()):
            field = mapping.get(tick.tickType)
            if field is not None:
                self.values[field] = tick.price
                stamp = timestamp(tick.time)
                if stamp is not None:
                    self.times[field] = stamp.isoformat()
                else:
                    self.times.pop(field, None)
        if any(tick.tickType in {66, 67, 68} for tick in getattr(ticker, "ticks", ())):
            self.values["market_data_type"] = 3
        self.values["bid_size"] = getattr(ticker, "bidSize", None)
        self.values["ask_size"] = getattr(ticker, "askSize", None)

    def snapshot(self, direction, now=None):
        return quote_snapshot(self.values, self.times, now or datetime.now(timezone.utc), direction)
