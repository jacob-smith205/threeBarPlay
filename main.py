"""Command-line entry point for one-time scanning and scheduled bot modes.

This module coordinates configuration, connection lifetime, output, and exit
codes. Trading calculations remain in ``scanner.py`` and scheduling remains in
``scheduler.py`` so neither concern is mixed into the other.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Sequence
from zoneinfo import ZoneInfo

from config import IBKRConfig, ScannerConfig
from data_manager import IBDataManager
from scanner import (
    MomentumScanner,
    format_candidates_table,
    load_tickers,
    save_candidates_to_csv,
)
from scheduler import run_scheduler


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Define command-line options and return the user's selections."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the scanner once, or run the scheduled research workflow with "
            "tightly gated MES/M2K IBKR PAPER execution."
        )
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--once", action="store_true", help="Run one scan and exit (default).")
    mode_group.add_argument(
        "--schedule",
        action="store_true",
        help="Wait for configured weekday scan times and run continuously.",
    )

    parser.add_argument("--tickers", type=Path, help="Path to tickers.txt.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Base output directory; CSVs are grouped under data_YYYYMMDD folders.",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        help="Minimum score for a manual scan. Scheduled jobs use configured thresholds.",
    )
    parser.add_argument(
        "--no-market-filter",
        action="store_true",
        help="Ignore SPY/QQQ VWAP alignment.",
    )
    parser.add_argument("--host", default=None, help="IBKR host.")
    parser.add_argument("--port", type=int, default=None, help="IBKR port.")
    parser.add_argument("--client-id", type=int, default=None, help="IBKR client ID.")
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="DEBUG, INFO, WARNING, ERROR, or CRITICAL.",
    )
    return parser.parse_args(argv)


def configure_logging(log_level: str) -> None:
    """Configure consistent console logs for every project module."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def build_configs(args: argparse.Namespace) -> tuple[IBKRConfig, ScannerConfig]:
    """Apply optional command-line overrides to immutable default settings."""
    ibkr_config = IBKRConfig()
    scanner_config = ScannerConfig()

    # A one-time stock scan never needs write access to the IBKR session. Only
    # scheduled mode can reach the dedicated Futures ORB PAPER executor.
    if not args.schedule:
        ibkr_config = replace(ibkr_config, readonly=True)

    if args.host is not None:
        ibkr_config = replace(ibkr_config, host=args.host)
    if args.port is not None:
        ibkr_config = replace(ibkr_config, port=args.port)
    if args.client_id is not None:
        ibkr_config = replace(ibkr_config, client_id=args.client_id)

    if args.tickers is not None:
        scanner_config = replace(scanner_config, tickers_file=args.tickers)
    if args.output_dir is not None:
        scanner_config = replace(scanner_config, output_dir=args.output_dir)
    if args.score_threshold is not None:
        scanner_config = replace(scanner_config, score_threshold=args.score_threshold)
    if args.no_market_filter:
        scanner_config = replace(scanner_config, use_market_filter=False)

    return ibkr_config, scanner_config


async def run_once(ibkr_config: IBKRConfig, scanner_config: ScannerConfig) -> int:
    """Connect, perform one scan, write its CSV, and then disconnect."""
    logger = logging.getLogger(__name__)
    market_tz = ZoneInfo(scanner_config.market_timezone)
    scan_started_at = datetime.now(market_tz)
    candidates = []

    try:
        ticker_count = len(load_tickers(scanner_config.tickers_file))
    except Exception as exc:
        logger.error("Could not load ticker universe: %s", exc)
        print(f"Could not load ticker universe: {exc}")
        return 1

    print(f"Scan start time: {scan_started_at.strftime('%Y-%m-%d %I:%M:%S %p %Z')}")
    print(
        "Threshold settings: "
        f"min_gap_percent={scanner_config.min_abs_gap_percent}, "
        f"min_relative_volume={scanner_config.min_relative_volume}, "
        f"score_threshold={scanner_config.score_threshold}"
    )
    print(f"Number of tickers scanned: {ticker_count}")

    # One-time mode owns one connection for the complete scan and always closes
    # it in the finally block below.
    data_manager = IBDataManager(ibkr_config, scanner_config)
    try:
        await data_manager.connect()
    except Exception as exc:
        logger.error("IBKR connection failed: %s", exc)
        print(f"IBKR connection failed: {exc}")
        print("Check that TWS / IB Gateway is running and that API connections are enabled.")
        return 1

    try:
        scanner = MomentumScanner(data_manager, scanner_config)
        candidates = await scanner.scan()

        if candidates:
            print(format_candidates_table(candidates, scanner_config.use_market_filter))
        else:
            print("No candidates met scanner criteria.")

        csv_path = save_candidates_to_csv(
            candidates,
            scanner_config.output_dir,
            scanner_config.market_timezone,
            scan_time=scan_started_at,
            use_daily_output_folders=scanner_config.use_daily_output_folders,
            daily_output_folder_prefix=scanner_config.daily_output_folder_prefix,
        )
        print(f"Number of candidates found: {len(candidates)}")
        print(f"CSV filename saved: {csv_path.name}")
        print(f"CSV path: {csv_path}")
        return 0
    except Exception as exc:
        logger.exception("Manual scanner run failed.")
        print(f"Scanner failed: {exc}")
        return 1
    finally:
        data_manager.disconnect()
        scan_ended_at = datetime.now(market_tz)
        print(f"Scan end time: {scan_ended_at.strftime('%Y-%m-%d %I:%M:%S %p %Z')}")


async def run(args: argparse.Namespace) -> int:
    """Dispatch to scheduled mode or the default one-time scan."""
    ibkr_config, scanner_config = build_configs(args)

    if args.schedule:
        print("Scheduled mode safety profile:")
        print("  Broker execution whitelist: Futures ORB MES/M2K only")
        print("  IBKR PAPER order placement: enabled")
        print("  IBKR live order placement: disabled")
        print(
            "  Expected PAPER account lock configured: "
            f"{bool(scanner_config.expected_ibkr_paper_account)}"
        )
        if not scanner_config.expected_ibkr_paper_account:
            print(
                "  WARNING: EXPECTED_IBKR_PAPER_ACCOUNT is not set; all broker "
                "orders will fail closed while research continues."
            )
        await run_scheduler(ibkr_config, scanner_config)
        return 0

    # No mode flag, as well as an explicit --once, follows this path.
    return await run_once(ibkr_config, scanner_config)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the async application and translate Ctrl+C into a clean exit code."""
    args = parse_args(argv)
    configure_logging(args.log_level)

    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        print("Scanner stopped by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
