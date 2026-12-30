"""Simple data objects passed between scanner, display, and CSV code."""

from dataclasses import asdict, dataclass
from datetime import datetime


@dataclass(slots=True)
class ScannerCandidate:
    """A stock that passed all enabled filters and is ready for the watchlist.

    Direction is a scanner bias, not an order. A future strategy layer can use
    these values for 3-Bar / 4-Bar Play detection, option-versus-stock selection,
    and trade logging without changing how candidates are discovered.
    """

    ticker: str
    direction: str
    current_price: float
    previous_close: float
    gap_percent: float
    latest_volume: float
    ten_bar_avg_volume: float
    relative_volume: float
    scanner_score: float
    market_filter_passed: bool
    data_quality_flag: str = "OK"
    data_quality_notes: str = ""
    current_price_timestamp: datetime | None = None
    previous_close_timestamp: datetime | None = None
    contract_conId: int | None = None
    contract_localSymbol: str = ""
    contract_primaryExchange: str = ""
    watchlist_rank: int = 0

    def as_dict(self) -> dict:
        """Convert the candidate into a row-shaped mapping for pandas/CSV."""
        row = asdict(self)
        for field_name in ("current_price_timestamp", "previous_close_timestamp"):
            value = row[field_name]
            row[field_name] = value.isoformat() if value is not None else None
        return row
