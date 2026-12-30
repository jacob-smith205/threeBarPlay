# ThreeBarPlay: Event-Driven Trading Research Platform

ThreeBarPlay is a Python system for market scanning, rule-based signal
detection, simulated trade management, and tightly gated Interactive Brokers
PAPER execution. It was built to investigate both strategy behavior and the
software problems that bar-based simulations omit: partial fills, delayed
acknowledgements, changing protection quantities, reconnection, and broker
accounting.

**Start here:** [Run the synthetic demo](examples/sample_data/README.md),
[read the architecture](docs/ARCHITECTURE.md), or
[explore the engineering case studies](docs/ENGINEERING_CASE_STUDIES.md).
The demo and public test suite do not need a broker, credentials, or private data.

## Key Features

- **Market analysis:** Eastern Time scheduling, stock gap and volume ranking,
  watchlist preparation, 3-Bar/4-Bar Play and flag detection, and Futures and
  ETF opening range breakout (ORB) research. The broker feed supplies
  timestamped data; some research jobs can deliberately use delayed data.
- **PAPER execution:** Eligible MES and M2K Futures ORB signals can use a
  dedicated IBKR client. The executor applies account and instrument checks,
  risk limits, eligibility/freshness rules, and a broker margin check when
  configured. It can reconcile entries, stops, target exits, reductions and
  end-of-day management.
- **Reconciliation and recovery:** Fill-level and commission accounting,
  protective-stop confirmation and quantity synchronization, persisted state,
  event audit logs, and futures contract qualification and rollover.
- **Offline research:** Read-only CSV, JSON, and ZIP ingestion; provenance and
  deduplication; cumulative and matched performance reports; quality, runner
  and ETF sensitivity studies; entry displacement, latency, and stop-slippage
  reports with explicit missing-data and hindsight labels.

## Technology Stack

CPython 3.13, `asyncio`, dataclasses, `logging`, `pandas`, `ib_async`, and
IANA time zones via `zoneinfo`/`tzdata`. Tests use standard-library
`unittest` and fake broker objects. GitHub Actions is configured to run the
public suite and synthetic demo; it has not been run on GitHub yet.

## System Architecture

```mermaid
flowchart LR
    API["IBKR TWS / Gateway"] --> DATA["IBDataManager"]
    DATA --> SCHED["ScannerScheduler"]
    SCHED --> RESEARCH["Scans, signals and research simulations"]
    DATA --> POLL["Futures ORB execution poller"]
    POLL --> CAND["Official MES / M2K candidate"]
    CAND --> RISK["Eligibility, sizing and margin checks"]
    RISK --> EXEC["PAPER execution service"]
    EXEC -->|Orders and protection| API
    API -->|Fills, status and commissions| EXEC
    EXEC --> LEDGER["Execution event ledger and state"]
    RESEARCH --> ARCHIVE["Dated CSVs"]
    LEDGER --> OFFLINE["Offline research analyzer"]
    ARCHIVE --> OFFLINE
    OFFLINE --> REPORTS["CSV, JSON and Markdown reports"]
```

## Engineering Challenges

| Challenge | Implemented approach |
| --- | --- |
| Partial and out-of-order events | Deduplicate executions by ID, reconcile broker snapshots with persisted state, and track cumulative entry quantity separately from open position size. |
| Protective orders after fills and exits | Track requested and acknowledged revisions separately; compare executable stop quantity with the current position and re-check risk after settled fills. |
| Expiring futures contracts | Resolve and qualify a valid contract per root; bound retries and prevent unresolved roots from feeding execution. |
| Credible execution and research comparisons | Keep simulated and actual risk denominators separate; distinguish pre-order quote evidence from retrospective fills; retain financial impact from management anomalies. |

## Repository Structure

```text
main.py                            CLI and configuration wiring
config.py                          Market schedule and risk/execution settings
data_manager.py                    Broker connection and bar normalization
scanner.py, watchlist_manager.py    Stock ranking and watchlist persistence
setup_detector.py, setup_monitor.py  3-Bar/4-Bar detection and outcome flow
flag_setup_*.py                     Flag detection and outcome flow
futures_contract_manager.py        Futures contract identity and rollover
futures_orb_{monitor,paper_planner}.py  Futures ORB research and simulation
futures_orb_execution*.py          Official PAPER candidates and broker lifecycle
etf_orb_research.py                 ETF research only
research_{analyzer,data_loader,metrics,quotes}.py  Analytics and quote evidence
docs/                              Architecture and engineering case studies
tests/                             Offline unit and regression tests
examples/sample_data/               Fictional, shareable research inputs
.github/workflows/ci.yml            Hosted offline CI definition
```

## Installation and Tests

CPython 3.13 on Windows is the verified portfolio environment. From the
project root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The public suite does not require TWS, IB Gateway, account credentials or
historical trading data. Broker tests use fakes; the tests may write fixtures
in a writable temporary directory. No coverage percentage is claimed.

## Running Offline Research

```powershell
.\.venv\Scripts\python.exe research_analyzer.py --data-dir examples/sample_data --output-dir research_output_demo
```

Open `research_output_demo/research_report.md` for a report index. The
[research guide](RESEARCH_ANALYTICS.md) explains date filters, reports, data
quality, and reproducibility. For research on your own files, point
`--data-dir` at a private archive and leave the generated output untracked.

## Execution Safety

Offline research never connects to IBKR. The broker-connected one-time
scanner (`main.py --once`) is read-only. Scheduled mode is different: it can
submit **PAPER orders** when a verified matching account and all applicable
gates are met. Stock setups, flag research, ETF ORB, and shadow futures are
not broker execution paths; simulation and planning files do not submit
orders. Live execution is disabled. Market-data sessions require your own
TWS or IB Gateway installation and subscriptions. See
[configuration](docs/CONFIGURATION.md) before considering any broker use.
Software safeguards do not eliminate broker, operational, or financial risk.

## Current Status

The project is actively developed. The PAPER path has previously been
exercised with IBKR; recent changes still require supervised broker-level
validation. Automated tests and synthetic outputs do not establish trading
profitability or execution reliability on a live connection. This repository
is a software engineering and quantitative research portfolio.

## License and Disclaimer

No open-source project license has been applied. Third-party packages have
their own licenses. The example files are synthetic; private broker records
and third-party market data are not included.

This is experimental software, not investment advice, and is not represented
as a production-ready or profitable trading system.
