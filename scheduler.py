"""Weekday Eastern Time scheduler for scanner and watchlist jobs.

The scheduler decides *when* to run and which ticker list each phase should use.
The scanner still owns the momentum calculations, while ``WatchlistManager``
owns the special candidate-pool and final-watchlist CSV files.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from config import IBKRConfig, ScannerConfig, ScheduledScan, SchedulerConfig
from data_manager import IBDataManager
from models import ScannerCandidate
from scanner import (
    MomentumScanner,
    ScannerStatistics,
    format_candidates_table,
    load_tickers,
)
from flag_setup_monitor import FlagSetupMonitor
from futures_orb_monitor import FuturesORBMonitor
from futures_orb_execution_poller import FuturesORBExecutionPoller
from futures_setup_monitor import FuturesSetupMonitor
from setup_monitor import SetupMonitor
from watchlist_manager import WatchlistManager


class ScannerScheduler:
    """Wait for configured weekday times and run each morning workflow phase."""

    def __init__(
        self,
        ibkr_config: IBKRConfig,
        scanner_config: ScannerConfig,
        scheduler_config: SchedulerConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        """Store base settings and create helpers for watchlists and monitoring."""
        self.ibkr_config = ibkr_config
        self.scanner_config = scanner_config
        self.scheduler_config = scheduler_config or SchedulerConfig()
        self.timezone = ZoneInfo(self.scheduler_config.market_timezone)
        self.logger = logger or logging.getLogger(__name__)
        self.watchlist_manager = WatchlistManager(scanner_config, self.logger)
        self.setup_monitor = SetupMonitor(self.logger)
        self.flag_setup_monitor = FlagSetupMonitor(scanner_config, self.logger)
        self.futures_orb_monitor = FuturesORBMonitor(scanner_config, self.logger)
        self.futures_setup_monitor = FuturesSetupMonitor(
            scanner_config, self.logger,
            contract_manager=self.futures_orb_monitor.contract_manager,
        )

    async def run_forever(self) -> None:
        """Sleep until each job, recover from failures, and continue indefinitely."""
        print(
            "Scheduler started. Waiting for Monday-Friday scanner/watchlist jobs "
            f"in {self.scheduler_config.market_timezone}."
        )

        while True:
            now = datetime.now(self.timezone)
            jobs, scheduled_for = self.next_run_batch(now)
            wait_seconds = max(0.0, (scheduled_for - now).total_seconds())
            labels = ", ".join(job.label for job in jobs)
            print(
                f"Next scan: {scheduled_for.strftime('%Y-%m-%d %I:%M %p %Z')} "
                f"({labels})"
            )

            # asyncio.sleep keeps the process idle without blocking other async
            # work or repeatedly polling the clock while waiting for market time.
            await asyncio.sleep(wait_seconds)

            try:
                for job in jobs:
                    try:
                        await self.run_job(job, scheduled_for)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        self.logger.exception("Scheduled job failed unexpectedly.")
                        print(f"Scheduled job failed unexpectedly: {exc}")
                        print("Scheduler will continue with the remaining jobs.")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.logger.exception("Scheduled job failed unexpectedly.")
                print(f"Scheduled job failed unexpectedly: {exc}")
                print("Scheduler will continue waiting for the next scan.")

    def next_run(self, now: datetime) -> tuple[ScheduledScan, datetime]:
        """Return the next configured Monday-Friday run after or at ``now``."""
        jobs, scheduled_for = self.next_run_batch(now)
        return jobs[0], scheduled_for

    def next_run_batch(self, now: datetime) -> tuple[list[ScheduledScan], datetime]:
        """Return every configured job scheduled for the next run minute."""
        if now.tzinfo is None:
            now = now.replace(tzinfo=self.timezone)
        else:
            now = now.astimezone(self.timezone)

        earliest_jobs: list[ScheduledScan] = []
        earliest_time: datetime | None = None
        for day_offset in range(8):
            run_date = now.date() + timedelta(days=day_offset)
            # Python weekdays 5 and 6 are Saturday and Sunday.
            if run_date.weekday() >= 5:
                continue

            for job in self.scheduler_config.jobs:
                scheduled_for = self._scheduled_datetime(run_date, job)
                if scheduled_for < now:
                    continue
                if earliest_time is None or scheduled_for < earliest_time:
                    earliest_time = scheduled_for
                    earliest_jobs = [job]
                elif scheduled_for == earliest_time:
                    earliest_jobs.append(job)

            if earliest_time is not None:
                return earliest_jobs, earliest_time

        raise RuntimeError("Could not determine the next scheduled scan.")

    async def run_job(self, job: ScheduledScan, scheduled_for: datetime) -> None:
        """Run one scheduled workflow phase and always attempt CSV output."""
        scan_started_at = datetime.now(self.timezone)
        job_scanner_config = self._scanner_config_for_job(job)

        candidates = []
        ticker_count = 0
        tickers_to_scan: list[str] = []
        data_manager: IBDataManager | None = None

        print("\n" + "=" * 72)
        print(f"Scan start time: {scan_started_at.strftime('%Y-%m-%d %I:%M:%S %p %Z')}")
        print(f"Scheduled job: {job.label}")
        if job.job_type in {"futures_monitor", "futures_orb_manage", "futures_orb_finalize"}:
            print(
                "Futures monitoring: fixed watchlist; stock scanner filters not used."
            )
        elif job.job_type == "monitor":
            print("Scanner filters: not applied; monitoring finalized watchlist only.")
        elif job.job_type == "outcome_monitor":
            print(
                "New setup discovery: closed; tracking existing unresolved "
                "stock and flag signals only."
            )
        elif job.job_type == "candidate_pool":
            print(
                "Candidate pool rule: abs_gap>=2.0 OR "
                "(abs_gap>=1.0 AND RVOL>=1.2); score ranks qualifiers only."
            )
        elif job.job_type == "final_watchlist":
            print(
                "Final watchlist rule: abs_gap>=1.5 OR "
                "(abs_gap>=1.0 AND RVOL>=1.5); score ranks qualifiers only."
            )
        else:
            print(
                "Threshold settings: "
                f"min_gap_percent={job.min_gap_percent}, "
                f"min_relative_volume={job.min_relative_volume} "
                "(scoring only), "
                f"score_threshold={job.score_threshold}"
            )

        try:
            if job.job_type in {"futures_monitor", "futures_orb_manage", "futures_orb_finalize"}:
                if job.job_type in {"futures_orb_manage", "futures_orb_finalize"}:
                    monitoring_disabled = not job_scanner_config.enable_futures_orb_monitoring
                else:
                    monitoring_disabled = (
                        not job_scanner_config.enable_futures_monitoring
                        and not job_scanner_config.enable_futures_orb_monitoring
                    )
                if monitoring_disabled:
                    print("Futures monitoring disabled; skipping futures job.")
                    return

                data_manager = IBDataManager(self.ibkr_config, job_scanner_config)
                connected = await self._connect_with_retry(data_manager)
                if not connected:
                    print(
                        "This futures monitor job was skipped after the "
                        "connection retry failed."
                    )
                    return

                if job.job_type in {"futures_orb_manage", "futures_orb_finalize"}:
                    await self.futures_orb_monitor.finalize_paper_management(
                        data_manager,
                        detection_time=scan_started_at,
                    )
                    return

                if (
                    job.job_type == "futures_monitor"
                    and job_scanner_config.enable_futures_monitoring
                ):
                    await self.futures_setup_monitor.monitor(
                        data_manager,
                        detection_time=scan_started_at,
                    )
                else:
                    print("Futures 3-Bar / 4-Bar monitor disabled.")

                if job_scanner_config.enable_futures_orb_monitoring:
                    await self.futures_orb_monitor.monitor(
                        data_manager,
                        detection_time=scan_started_at,
                    )
                else:
                    print("Futures ORB monitoring disabled.")
                return

            if job.job_type == "outcome_monitor":
                stock_tickers, _ = (
                    self.setup_monitor.unresolved_outcome_tickers(
                        job_scanner_config.output_dir,
                        scan_started_at,
                    )
                )
                flag_tickers = (
                    self.flag_setup_monitor.unresolved_outcome_tickers(
                        job_scanner_config.output_dir, scan_started_at
                    ) if job_scanner_config.enable_flag_monitoring else []
                )
                tickers_to_scan = sorted(set(stock_tickers) | set(flag_tickers))
                ticker_count = len(tickers_to_scan)
                print(f"Outcome-tracking symbols: {ticker_count}")
                print(
                    "Tickers receiving outcome bars: "
                    f"{', '.join(tickers_to_scan) if tickers_to_scan else 'None'}"
                )
                if not tickers_to_scan:
                    print(
                        "No unresolved stock or flag setups remain; no market-data "
                        "requests are needed."
                    )
                    return
                data_manager = IBDataManager(self.ibkr_config, job_scanner_config)
                connected = await self._connect_with_retry(data_manager)
                if not connected:
                    print(
                        "Stock outcome tracking was skipped after the connection "
                        "retry failed."
                    )
                    if flag_tickers:
                        self.flag_setup_monitor.update_existing_outcomes(
                            job_scanner_config.output_dir, scan_started_at, {}
                        )
                    return
                shared_bars = {
                    ticker: await self.setup_monitor.fetch_outcome_bars(ticker, data_manager, scan_started_at)
                    for ticker in tickers_to_scan
                }
                if flag_tickers:
                    flag_result = self.flag_setup_monitor.update_existing_outcomes(
                        job_scanner_config.output_dir, scan_started_at, shared_bars,
                    )
                    print(f"Existing flag outcomes checked: {flag_result.outcomes_checked}")
                if stock_tickers:
                    result = await self.setup_monitor.monitor_existing_outcomes(
                        stock_tickers, data_manager, detection_time=scan_started_at, session_bars=shared_bars,
                    )
                    print(f"Existing setup outcomes checked: {result.outcomes_checked}")
                    print(f"Existing setup outcomes resolved this run: {len(result.resolved_signal_ids)}")
                return

            full_universe = load_tickers(job_scanner_config.tickers_file)
            print(f"Full universe size: {len(full_universe)}")

            tickers_to_scan = self._tickers_for_job(job, scheduled_for.date(), full_universe)
            ticker_count = len(tickers_to_scan)
            print(f"Number of tickers scanned: {ticker_count}")

            if not tickers_to_scan:
                print("No tickers available for this scheduled job.")
                return

            # A fresh connection per job avoids relying on an API session that may
            # have gone stale while the scheduler waited between scans.
            data_manager = IBDataManager(self.ibkr_config, job_scanner_config)
            connected = await self._connect_with_retry(data_manager)
            if not connected:
                print("This scheduled job was skipped after the connection retry failed.")
                return

            if job.job_type == "monitor":
                print(f"Tickers being monitored: {', '.join(tickers_to_scan)}")
                scanner_directions, _ = (
                    self.watchlist_manager.load_final_watchlist_directions(
                        scheduled_for.date()
                    )
                )
                await self.setup_monitor.monitor_tickers(
                    tickers_to_scan,
                    data_manager,
                    scanner_directions=scanner_directions,
                )
                if job_scanner_config.enable_flag_monitoring:
                    await self.flag_setup_monitor.monitor_tickers(
                        tickers_to_scan,
                        data_manager,
                        scanner_directions=scanner_directions,
                        detection_time=scan_started_at,
                    )
                else:
                    print("Flag monitoring disabled; skipping Bull/Bear Flag checks.")
                return

            scanner = MomentumScanner(data_manager, job_scanner_config)
            candidates = await scanner.scan(tickers=tickers_to_scan)

            if job.job_type == "candidate_pool":
                self._print_candidate_pool_summary(
                    full_universe_size=len(full_universe),
                    statistics=scanner.statistics,
                    candidate_pool_size=len(candidates),
                )
            elif job.job_type == "final_watchlist":
                candidates = self._select_final_watchlist_candidates(
                    candidates,
                    self.scanner_config.final_watchlist_size,
                    candidate_pool_size=ticker_count,
                    number_scanned=scanner.statistics.total_requested,
                )

            if candidates:
                print(format_candidates_table(candidates, job_scanner_config.use_market_filter))
            else:
                print("No candidates met scanner criteria.")
        except Exception as exc:
            self.logger.exception("Scheduled job at %s failed.", scheduled_for)
            print(f"Scheduled job failed: {exc}")
            print("Scheduler will continue waiting for the next scheduled scan.")
        finally:
            if data_manager is not None:
                data_manager.disconnect()

            if job.job_type in {"monitor", "outcome_monitor", "futures_monitor", "futures_orb_manage", "futures_orb_finalize"}:
                print("Scanner filtering: skipped for post-open monitor job.")
            else:
                print(f"Number of candidates found: {len(candidates)}")

            try:
                csv_paths = self._save_outputs_for_job(job, scheduled_for, candidates)
                for csv_path in csv_paths:
                    print(f"CSV filename saved: {csv_path.name}")
                    print(f"CSV path: {csv_path}")
            except Exception as exc:
                self.logger.exception("Could not save scheduled CSV output.")
                print(f"CSV file could not be saved: {exc}")

            scan_ended_at = datetime.now(self.timezone)
            print(f"Scan end time: {scan_ended_at.strftime('%Y-%m-%d %I:%M:%S %p %Z')}")
            print("=" * 72)

    def _scanner_config_for_job(self, job: ScheduledScan) -> ScannerConfig:
        """Build a per-job scanner config without mutating the defaults."""
        max_candidates = self.scanner_config.max_candidates
        if job.job_type == "candidate_pool":
            max_candidates = self.scanner_config.candidate_pool_size
        elif job.job_type == "final_watchlist":
            max_candidates = max(
                self.scanner_config.candidate_pool_size,
                self.scanner_config.final_watchlist_size,
            )
        elif job.job_type == "monitor":
            max_candidates = self.scanner_config.final_watchlist_size
        elif job.job_type == "outcome_monitor":
            max_candidates = self.scanner_config.final_watchlist_size
        elif job.job_type in {"futures_monitor", "futures_orb_finalize"}:
            max_candidates = self.scanner_config.final_watchlist_size

        enforce_gap_filter = self.scanner_config.enforce_gap_filter
        enforce_score_threshold = self.scanner_config.enforce_score_threshold
        use_candidate_pool_rule = False
        if job.job_type == "candidate_pool":
            enforce_gap_filter = False
            enforce_score_threshold = False
            use_candidate_pool_rule = True
        elif job.job_type == "final_watchlist":
            # The final watchlist applies its gap/RVOL qualification rule after
            # every candidate-pool symbol has been rescanned and scored.
            enforce_gap_filter = False
            enforce_score_threshold = False

        return replace(
            self.scanner_config,
            min_abs_gap_percent=job.min_gap_percent,
            min_relative_volume=job.min_relative_volume,
            score_threshold=job.score_threshold,
            max_candidates=max_candidates,
            gap_score_min_percent=job.min_gap_percent,
            relative_volume_score_min=job.min_relative_volume,
            enforce_gap_filter=enforce_gap_filter,
            enforce_relative_volume_filter=False,
            enforce_score_threshold=enforce_score_threshold,
            use_candidate_pool_qualification_rule=use_candidate_pool_rule,
        )

    def _tickers_for_job(
        self,
        job: ScheduledScan,
        scan_date: date,
        full_universe: list[str],
    ) -> list[str]:
        """Choose the correct ticker source for the scheduled workflow phase."""
        if job.job_type == "candidate_pool":
            print("Ticker source: full tickers.txt universe for broad candidate-pool scan.")
            return full_universe

        if job.job_type == "final_watchlist":
            pool_tickers, pool_path = self.watchlist_manager.load_candidate_pool_tickers(scan_date)
            if pool_tickers:
                print(f"Ticker source: 8:30 AM candidate pool ({pool_path.name}).")
                print(f"Candidate pool size: {len(pool_tickers)}")
                return pool_tickers

            print(f"No usable candidate pool found at {pool_path.name}.")
            print("Candidate pool size: 0")
            print("Final watchlist scan skipped because the 8:30 pool is unavailable.")
            return []

        if job.job_type in {"monitor", "outcome_monitor"}:
            watchlist_tickers, watchlist_path = self.watchlist_manager.load_final_watchlist_tickers(
                scan_date
            )
            if watchlist_tickers:
                print(f"Ticker source: finalized watchlist ({watchlist_path.name}).")
                print(f"Final watchlist size: {len(watchlist_tickers)}")
                print(f"Tickers being monitored: {', '.join(watchlist_tickers)}")
                return watchlist_tickers

            print(f"No finalized watchlist found at {watchlist_path.name}; skipping monitor job.")
            print("Final watchlist size: 0")
            return []

        raise ValueError(f"Unknown scheduled job type: {job.job_type}")

    def _save_outputs_for_job(
        self,
        job: ScheduledScan,
        scheduled_for: datetime,
        candidates: list[ScannerCandidate],
    ) -> list[Path]:
        """Save the correct CSV artifact for the completed scheduled phase."""
        if job.job_type == "candidate_pool":
            print(f"Candidate pool size: {len(candidates)}")
            return [self.watchlist_manager.save_candidate_pool(candidates, scheduled_for)]

        if job.job_type == "final_watchlist":
            limit = self.scanner_config.final_watchlist_size
            selected_tickers = [candidate.ticker for candidate in candidates]
            print(f"Final watchlist size: {len(candidates)}")
            print(
                "Tickers selected for final watchlist: "
                f"{', '.join(selected_tickers) if selected_tickers else 'None'}"
            )
            return [
                self.watchlist_manager.save_final_watchlist(
                    candidates,
                    scheduled_for.date(),
                    limit,
                )
            ]

        if job.job_type == "monitor":
            # Post-open monitoring intentionally does not create or refresh the
            # final watchlist. Scanner CSV refreshes can be added later as a
            # separate informational path if desired.
            return []

        if job.job_type in {"futures_monitor", "futures_orb_manage", "futures_orb_finalize"}:
            # Futures monitoring writes its own daily "_all" CSV ledgers.
            return []

        return []

    def _select_final_watchlist_candidates(
        self,
        candidates: list[ScannerCandidate],
        limit: int,
        *,
        candidate_pool_size: int | None = None,
        number_scanned: int | None = None,
    ) -> list[ScannerCandidate]:
        """Qualify by gap/RVOL first, then rank the survivors by score."""
        if limit <= 0:
            return []

        primary_gap = self.scanner_config.final_watchlist_min_gap_percent
        secondary_gap = self.scanner_config.final_watchlist_secondary_gap_percent
        min_rvol = self.scanner_config.final_watchlist_min_relative_volume
        qualifying_candidates = [
            candidate
            for candidate in candidates
            if (
                abs(candidate.gap_percent) >= primary_gap
                or (
                    abs(candidate.gap_percent) >= secondary_gap
                    and candidate.relative_volume >= min_rvol
                )
            )
        ]
        ranked_candidates = sorted(
            qualifying_candidates,
            key=lambda item: item.scanner_score,
            reverse=True,
        )
        selected = ranked_candidates[:limit]

        for rank, candidate in enumerate(selected, start=1):
            candidate.watchlist_rank = rank

        rejected_by_rule = len(candidates) - len(qualifying_candidates)
        warning_count = sum(
            candidate.data_quality_flag == "WARNING" for candidate in selected
        )
        final_tickers = ", ".join(candidate.ticker for candidate in selected) or "None"
        print("Final watchlist summary:")
        print(
            "  Candidate pool size: "
            f"{candidate_pool_size if candidate_pool_size is not None else len(candidates)}"
        )
        print(
            "  Number scanned: "
            f"{number_scanned if number_scanned is not None else len(candidates)}"
        )
        print(f"  Number rejected by final watchlist rule: {rejected_by_rule}")
        print(f"  Number qualified by final watchlist rule: {len(qualifying_candidates)}")
        print(f"  Number accepted into final watchlist: {len(selected)}")
        print(f"  Final watchlist tickers: {final_tickers}")
        print(f"  Number with data quality warnings: {warning_count}")
        return selected

    @staticmethod
    def _print_candidate_pool_summary(
        *,
        full_universe_size: int,
        statistics: ScannerStatistics,
        candidate_pool_size: int,
    ) -> None:
        """Print the requested 8:30 scanner acceptance/rejection summary."""
        print("8:30 candidate pool summary:")
        print(f"  Full universe size: {full_universe_size}")
        print(f"  Number scanned: {statistics.total_requested}")
        print(
            "  Number rejected for gap below 1.0: "
            f"{statistics.rejected_gap_below_one}"
        )
        print(
            "  Number rejected for gap 1.0 to 1.99 with RVOL below 1.2: "
            f"{statistics.rejected_mid_gap_low_rvol}"
        )
        print(
            "  Number rejected for price below minimum: "
            f"{statistics.rejected_price_below_minimum}"
        )
        print(
            "  Number rejected for invalid data: "
            f"{statistics.rejected_invalid_data}"
        )
        print(
            "  Number accepted into candidate pool: "
            f"{statistics.accepted_after_filters}"
        )
        print(f"  Candidate pool size: {candidate_pool_size}")

    async def _connect_with_retry(self, data_manager: IBDataManager) -> bool:
        """Try the IBKR connection twice, pausing after the first failure."""
        for attempt in range(1, 3):
            try:
                await data_manager.connect()
                return True
            except Exception as exc:
                self.logger.warning(
                    "IBKR connection attempt %s of 2 failed: %s",
                    attempt,
                    exc,
                    exc_info=True,
                )
                print(f"IBKR connection failed (attempt {attempt}/2): {exc}")
                data_manager.disconnect()

                if attempt == 1:
                    delay = self.scheduler_config.connection_retry_delay_seconds
                    print(f"Retrying IBKR connection once in {delay:g} seconds...")
                    await asyncio.sleep(delay)

        print("IBKR connection failed after one retry.")
        return False

    def _scheduled_datetime(self, run_date: date, job: ScheduledScan) -> datetime:
        """Combine a calendar date and job clock time in Eastern Time."""
        return datetime.combine(
            run_date,
            time(hour=job.hour, minute=job.minute),
            tzinfo=self.timezone,
        )


async def run_scheduler(
    ibkr_config: IBKRConfig,
    scanner_config: ScannerConfig,
    scheduler_config: SchedulerConfig | None = None,
) -> None:
    """Create the scheduler service and keep it running until interrupted."""
    scheduler = ScannerScheduler(ibkr_config, scanner_config, scheduler_config)
    if not scanner_config.enable_futures_orb_fast_execution_polling:
        await scheduler.run_forever()
        return

    execution_poller = FuturesORBExecutionPoller(
        ibkr_config,
        scanner_config,
        logging.getLogger(__name__),
    )
    execution_poller.contract_manager = scheduler.futures_orb_monitor.contract_manager
    poller_task = asyncio.create_task(
        execution_poller.run_forever(),
        name="futures-orb-paper-execution-poller",
    )
    try:
        await scheduler.run_forever()
    finally:
        poller_task.cancel()
        await asyncio.gather(poller_task, return_exceptions=True)
