"""Save and load the morning candidate pool and finalized watchlist.

The scanner decides which stocks qualify. This module only owns the CSV files
that move candidates from the broad 8:30 AM scan into the 9:25 AM final
watchlist and then into post-open monitoring.
"""

from __future__ import annotations

import logging
from dataclasses import fields
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig, dated_output_dir
from models import ScannerCandidate


WATCHLIST_CSV_COLUMNS = [field.name for field in fields(ScannerCandidate)]


class WatchlistManager:
    """Handle CSV persistence for candidate pools and final watchlists."""

    def __init__(
        self,
        scanner_config: ScannerConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        """Use scanner output settings so all generated files live together."""
        self.scanner_config = scanner_config
        self.output_dir = scanner_config.output_dir
        self.market_timezone = scanner_config.market_timezone
        self.logger = logger or logging.getLogger(__name__)

    def save_candidate_pool(
        self,
        candidates: list[ScannerCandidate],
        scan_time: datetime,
    ) -> Path:
        """Save the broad 8:30 AM scan to ``candidate_pool_YYYYMMDD_0830.csv``."""
        timestamp = self._as_market_time(scan_time)
        csv_path = self._dated_output_dir(timestamp) / (
            f"candidate_pool_{timestamp.strftime('%Y%m%d_%H%M')}.csv"
        )
        self._save_candidates(candidates, csv_path)
        return csv_path

    def load_candidate_pool_tickers(self, scan_date: date) -> tuple[list[str], Path]:
        """Load ticker symbols from today's 8:30 AM candidate pool if it exists."""
        csv_path = self.candidate_pool_path(scan_date)
        return self._load_tickers_from_csv(csv_path), csv_path

    def save_final_watchlist(
        self,
        candidates: list[ScannerCandidate],
        scan_date: date,
        limit: int,
    ) -> Path:
        """Save the top ranked 9:25 AM candidates to ``final_watchlist_YYYYMMDD.csv``."""
        final_candidates = list(candidates[:limit])
        for rank, candidate in enumerate(final_candidates, start=1):
            candidate.watchlist_rank = rank

        csv_path = self.final_watchlist_path(scan_date)
        self._save_candidates(final_candidates, csv_path)
        return csv_path

    def load_final_watchlist_tickers(self, scan_date: date) -> tuple[list[str], Path]:
        """Load ticker symbols from today's finalized watchlist."""
        csv_path = self.final_watchlist_path(scan_date)
        return self._load_tickers_from_csv(csv_path), csv_path

    def load_final_watchlist_directions(
        self,
        scan_date: date,
    ) -> tuple[dict[str, str], Path]:
        """Load each finalized ticker's LONG/SHORT scanner direction."""
        csv_path = self.final_watchlist_path(scan_date)
        if not csv_path.exists():
            self.logger.info("Watchlist file does not exist yet: %s", csv_path)
            return {}, csv_path

        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            self.logger.warning("Watchlist file is empty: %s", csv_path)
            return {}, csv_path

        required_columns = {"ticker", "direction"}
        if not required_columns.issubset(dataframe.columns):
            self.logger.warning(
                "Watchlist file is missing ticker/direction columns: %s",
                csv_path,
            )
            return {}, csv_path

        directions: dict[str, str] = {}
        for row in dataframe.loc[:, ["ticker", "direction"]].dropna().itertuples(
            index=False
        ):
            ticker = str(row.ticker).strip().upper()
            direction = str(row.direction).strip().upper()
            if ticker and direction in {"LONG", "SHORT"}:
                directions[ticker] = direction
        return directions, csv_path

    def candidate_pool_path(self, scan_date: date) -> Path:
        """Return the expected 8:30 AM candidate-pool filename for a date."""
        return self._dated_output_dir(scan_date) / (
            f"candidate_pool_{scan_date.strftime('%Y%m%d')}_0830.csv"
        )

    def final_watchlist_path(self, scan_date: date) -> Path:
        """Return the finalized watchlist filename for a date."""
        return self._dated_output_dir(scan_date) / (
            f"final_watchlist_{scan_date.strftime('%Y%m%d')}.csv"
        )

    def _save_candidates(self, candidates: list[ScannerCandidate], csv_path: Path) -> None:
        """Write candidates with stable headers, even when the list is empty."""
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        dataframe = pd.DataFrame(
            [candidate.as_dict() for candidate in candidates],
            columns=WATCHLIST_CSV_COLUMNS,
        )
        dataframe.to_csv(csv_path, index=False)
        self.logger.info("Saved %s rows to %s.", len(candidates), csv_path)

    def _load_tickers_from_csv(self, csv_path: Path) -> list[str]:
        """Read a CSV's ``ticker`` column into unique uppercase symbols."""
        if not csv_path.exists():
            self.logger.info("Watchlist file does not exist yet: %s", csv_path)
            return []

        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            self.logger.warning("Watchlist file is empty: %s", csv_path)
            return []

        if "ticker" not in dataframe.columns:
            self.logger.warning("Watchlist file has no ticker column: %s", csv_path)
            return []

        tickers = (
            dataframe["ticker"]
            .dropna()
            .astype(str)
            .str.strip()
            .str.upper()
        )
        return list(dict.fromkeys(symbol for symbol in tickers if symbol))

    def _as_market_time(self, value: datetime) -> datetime:
        """Normalize timestamps so filenames always use Eastern market time."""
        market_tz = ZoneInfo(self.market_timezone)
        if value.tzinfo is None:
            return value.replace(tzinfo=market_tz)
        return value.astimezone(market_tz)

    def _dated_output_dir(self, value: date | datetime) -> Path:
        """Return the output folder for one scanner/watchlist date."""
        return dated_output_dir(
            self.output_dir,
            value,
            use_daily_output_folders=self.scanner_config.use_daily_output_folders,
            daily_output_folder_prefix=self.scanner_config.daily_output_folder_prefix,
        )
