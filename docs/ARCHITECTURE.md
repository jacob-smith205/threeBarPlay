# Architecture

ThreeBarPlay uses one Python application and a standalone offline analyzer.
The application runs scheduled jobs and, when configured, a separate
coroutine for official Futures ORB PAPER execution. No database or external
queue is required; the broker API supplies asynchronous events, and local
CSV/JSON files provide an audit record. Offline analysis can run independently.

## Application and Data Flow

```mermaid
flowchart TD
    CLI["main.py: --once or --schedule"] --> CFG["config.py: typed settings"]
    CFG --> DM["IBDataManager: contract and bar requests"]
    DM --> SM["MomentumScanner and WatchlistManager"]
    DM --> JM["Scheduled stock, flag, Futures and ETF monitors"]
    DM --> CM["FuturesContractManager"]
    CM --> FP["Dedicated Futures ORB execution poller"]
    DM --> FP
    SM -->|Finalized watchlist| JM
    JM --> DET["Signal detection and outcome tracking"]
    DET --> SIM["Simulation, shadow and research CSVs"]
    FP --> CAN["Official execution candidates"]
    CAN --> SVC["FuturesORBExecutionService"]
    SVC --> AUDIT["Execution events, fills and state"]
    SIM --> HIST["Read-only archive loader"]
    AUDIT --> HIST
    HIST --> REP["Analytics and report export"]
```

| Component | Responsibility |
| --- | --- |
| `main.py`, `scheduler.py` | Mode selection, configuration, Eastern Time jobs, and broker connection lifecycle. Manual scanning uses a read-only connection. |
| `data_manager.py`, `futures_contract_manager.py` | Translate API responses into normalized bars and stable contract identities. Contract qualification, expiration policy, and bounded retries isolate a failing futures root. |
| Detectors and monitors | Evaluate completed bars; write signal and outcome ledgers. Stock outcome monitoring can continue after discovery ends without creating new setups. |
| ORB research and paper planners | Simulate rules and publish candidate, shadow, and comparison outputs. ETF and shadow results do not feed the broker executor. |
| `futures_orb_execution_poller.py` | Uses a dedicated execution connection, checks completed data, and forwards official candidates and management bars to the service. Optional quote collection is observational. |
| `futures_orb_execution.py` | Validates candidate/account identity, sizes and submits eligible PAPER orders, manages protection and exits, and reconciles fills and commissions. |
| `research_data_loader.py`, `research_analyzer.py` | Load and validate archived inputs, deduplicate records, calculate coverage and metrics, and export new reports without broker access. |

## PAPER Order Lifecycle

```mermaid
flowchart TD
    CONF["Confirmed signal"] --> CHECK["Validate strategy, contract, account and freshness"]
    CHECK --> SIZE["Size from normalized stop and account risk"]
    SIZE --> MARGIN["Broker margin check when required"]
    MARGIN --> SUB["Submit PAPER entry"]
    SUB --> FILL["Accept fills and order status callbacks"]
    FILL --> STOP["Reconcile current position and acknowledge stop revision"]
    STOP --> POST["Recompute risk at observed fill prices"]
    POST -->|Reduction required| REC["Reconcile reduction and remaining stop quantity"]
    REC --> MAN["Targets, runner, stop and end-of-day management"]
    POST -->|Within limits| MAN
    MAN --> FINAL["Position reconciliation and final accounting"]
    CHECK -->|Failure| BLOCK["Log and block entry"]
    MARGIN -->|Failure| BLOCK
```

Callbacks can arrive out of order. The service uses execution IDs to
deduplicate fills and commissions, separately observes order status and
confirmed stop revisions, and reconciles them with broker positions and
working orders. Order intent, acknowledgement and actual coverage are
different facts. Restart recovery requires matching broker identity; unknown
orders or positions can require manual supervision. Independently
submitted broker orders are not atomic.

Historical entry quantity is the sum of the accepted entry fills. It does
not decrease when a target or reduction fills. Current position quantity
reflects entry fills minus realized exits and reconciliation with broker
position data. Protection follows the current exposure, not the original
order size. Requested, filled, retained and remaining quantities are kept
separate in the execution records.

Simulated initial risk is computed from theoretical sizing and its original
stop. Actual filled and retained risk use broker-executed quantities and
prices. An invalid management outcome still affects financial P&L; it is not
treated as a strategy-comparable R observation. The historical analyzer
preserves both denominators in matched records and does not correct missing
causal information with later fills.

See the [case studies](ENGINEERING_CASE_STUDIES.md) for examples and the
[research guide](../RESEARCH_ANALYTICS.md) for metric definitions.
