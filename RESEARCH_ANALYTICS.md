# ThreeBarPlay Research Analytics

## Run offline

From the project directory, use its Python environment:

```powershell
.\.venv\Scripts\python.exe research_analyzer.py --data-dir examples/sample_data --output-dir research_output_demo
.\.venv\Scripts\python.exe research_analyzer.py --data-dir examples/sample_data --start-date 2020-01-13 --end-date 2020-01-14 --report execution-quality --output-dir research_output_execution
.\.venv\Scripts\python.exe research_analyzer.py --data-dir data --data-dir archives/weekly.zip --report entry-displacement --output-dir research_output_displacement
```

`--report` also accepts `all`, `etf` and `first-vs-second`. Repeat
`--data-dir` for folders, dated CSV/JSON files, or ZIP collections. The date
bounds are inclusive. Choose a new output directory for each run. The command
does not connect to IBKR, touch existing trading files, or start the scheduler.
It uses the project's existing dependencies; no new packages are required.

For later comparisons, keep the config and code revision with each dated
archive. Run reports separately over contiguous build/date ranges. Use
`--sample-label in-sample`, `out-of-sample`, or `forward-shadow` to label
different collections. Freeze research hypotheses and threshold choices using
the earlier range, then evaluate untouched later dates or forward-shadow
observations. The switch labels an output; it does not itself create a holdout.

## Report families and schema

The generated `research_report.md` indexes all CSVs. See the
[synthetic example](examples/sample_data/README.md) for a walkthrough.
`research_summary.json` records the schema version, column names,
parameters, and row counts. The manifest records source file/member, date,
byte count, and SHA-256. Blank values mean missing or not comparable, not zero.

| Reports | How to read them |
| --- | --- |
| Cumulative, daily, weekly, monthly, version, and time-of-day | Each trade domain has its own rows; `AS_RECORDED` pools history descriptively, not as a frozen build. Unknown versions stay unknown. Dates use Eastern market sessions. |
| Official simulation, actual execution, anomaly, matched, and reference cohorts | Actual net P&L includes all observed fills. Invalid or unverified management remains visible financially but is excluded from comparable actual R. Matched rows use the archived signal ID, session, symbol, timeframe, direction and available contract identity. |
| Entry displacement, latency, and exit executions | Entries and fills retain separate evidence. A positive signed displacement or stop slippage is adverse. Missing confirmed stop revisions or causal quote evidence remain blank. |
| First/second, conditional, and daily-selection scenarios | Actual rank uses broker entry submission chronology for filled orders. Simulated rank uses recorded selection order. Unknown ties are not broken artificially. The stored daily alternatives are not reconstructed from or pooled with the main plan ledger; highest quality in hindsight is labeled as an oracle. |
| Stock, flag, shadow, quality, runner, and ETF | Equity models are not executable trades. Nearby 3/4-bar signals on the same symbol and direction are potential overlap. Runner comparisons use the same trades as their recorded official 1.0 ATR comparator; unavailable alternatives are omitted. Maximum favorable exit is hindsight. ETF stop models are separate, and old full-day marks are not combined with later resolved research. |

### Core calculations

- **Entry displacement:** `fill - theoretical` for LONG and
  `theoretical - fill` for SHORT. A complete execution ledger takes precedence
  for the quantity-weighted average fill; otherwise the recorded aggregate is
  identified separately. Divide signed points by
  `abs(theoretical entry - original normalized broker stop)` for planned R.
  Absolute measures discard the sign. Zero or absent denominators stay blank.
- **Quote collection:** Offline analytics need no configuration. Future
  telemetry is off by default. Only the optional
  `ScannerConfig.enable_research_quote_streaming` enables a best-effort
  top-of-book stream on the *existing* Futures ORB paper connection. It uses
  qualified contracts, schedules requests outside entry submission, and does
  not wait for data. Submission reads the in-memory cache immediately before
  its existing broker call. No quote status changes eligibility, orders, risk
  or timing rules. LONG uses ask; SHORT uses bid. Both must be positive,
  uncrossed and no more than five seconds old at the order boundary, based on
  local tick receipt times. Delayed, frozen, stale or missing quotes are not
  primary evidence. A fresh real-time last price is a separate low-confidence
  proxy, never a replacement for bid/ask. See IBKR's
  [market data types](https://interactivebrokers.github.io/tws-api/market_data_type.html)
  and [tick types](https://interactivebrokers.github.io/tws-api/tick_types.html).
- **Threshold studies:** Unrestricted baseline plus adverse-only and absolute
  cutoffs at 0.10, 0.20, 0.30, 0.40, 0.50, 0.75, and 1.00R. A value equal
  to the cutoff passes (with a floating-point boundary tolerance). Cases
  without evidence are counted separately. Filled-price studies are explicitly
  retrospective. These are observed subsets, not a replay of sizing,
  exposure, equity, or which trade might have taken a newly open slot.
- **Latency:** Compare source-stamped confirmation/detection/submission and
  order/fill/protection/risk events. Local receipts and broker fill timestamps
  are labeled separately. Negative intervals and cross-clock intervals over
  one hour retain raw values for inspection but do not enter summaries.
- **Stop-market slippage:** LONG uses `stop trigger - fill`; SHORT reverses
  it. Use the most recent confirmed revision of the same order before the
  broker fill, with no unresolved intervening revision. Historical ordering
  across local and broker clocks is explicitly labeled. Ticks divide by the
  minimum tick; dollars multiply by quantity and point value. Planned R uses
  the original distance; retained actual R uses retained dollar risk where
  comparable. Target, ordinary stop, breakeven stop, profit-protecting stop,
  risk-reduction, emergency and EOD exits are separated.
- **Performance:** Simulated R uses own initial simulated dollar risk.
  Comparable execution R uses retained actual initial risk. Dollar results
  remain independent of that eligibility. Gross winning and losing R are
  positive sums; profit factor is their ratio and is blank with no losses.
  Expectancy is mean resolved R, including breakevens. Drawdown is the largest
  peak-to-trough fall of entry-ordered cumulative results from zero. Session
  metrics identify the complete denominator separately from total observed
  sessions. Win-rate intervals are Wilson 95%; seeded bootstrap resamples
  whole sessions with resolved observations and is omitted for sparse groups.
- **Decision-time analysis:** Use only evidence confirmed strictly before the
  second decision. Simulated bar-start timestamps need a known bar duration
  and are advanced to completion. Actual closure requires receipt of final
  commissions on the corresponding fills. A same-time event, missing clock
  evidence, or later final result is not a known closed winner/loser.
- **ETF sensitivities:** Drop the largest 1, 3 or 5 positive results per
  symbol/stop model and rerun metrics; costs subtract a hypothetical constant
  round-trip R per resolved trade. Primary gross results remain unchanged.
  SPY/QQQ and Futures comparison is limited to shared healthy sessions and
  compares R, not hypothetical ETF P&L versus actual Futures dollars.

## Coverage and flag outcomes

Identical dated files are deduplicated by checksum. Overlapping records use
their stable IDs; conflicting records are reported with their sources. Source
state is normalized only in memory and state/CSV disagreements are surfaced.
For duplicate records, prefer the fuller record, then earlier input order
and a stable path tie-breaker. A missing file or unobserved session is not a
zero-signal day. Coverage is by strategy and lists missing file types.
Contract qualification and market-data failures can affect Futures without
invalidating ETF and stock coverage. The loader includes archive-specific
legacy coverage notes; the associated archive is not distributed. Unknown
outages are not assumed. The coverage calendar is weekdays plus observed
source dates, not a holiday or early-close calendar.

Previously the scheduler stopped refreshing flags when discovery closed, and
the old flag ledger stopped updating at the first touch across all models.
Discovery still ends at exactly the prior cutoff. Afterward the scheduler
fetches completed RTH bars once per unresolved stock/flag symbol and shares
them. Stop A and B now track their own 1.5R and 2R probes, excursions, times
and bar counts. Same-bar stop and target is ambiguous. At the existing stock
outcome endpoint, an observed but untouched setup remains unresolved;
unavailable closing data is labeled separately. Neither becomes a fabricated
exit. Historical files were not rewritten or backfilled.

## Verification and scope

Run `python -m unittest discover -s tests -q` in the project environment.
Synthetic tests cover signed/weighted entry math, causal quote handling,
subsets, sequencing, broker-versus-simulation R, stop revisions, read-only
archives, ETF costs/outliers, paired runner alternatives, and independent flag
tracking. The fake-broker regression verifies that extreme and unavailable
quotes do not change submitted order terms. It is not IBKR PAPER validation.

New modules: `research_analyzer.py`, `research_data_loader.py`,
`research_metrics.py`, and `research_quotes.py`. Integration changes:
`config.py`, `futures_orb_execution.py`, `futures_orb_execution_poller.py`,
`flag_setup_monitor.py`, `setup_monitor.py`, and `scheduler.py`. Tests:
`tests/test_research_analytics.py`, `tests/test_flag_outcome_continuation.py`,
and the extended `tests/test_futures_orb_execution.py`.

These are descriptive results from available archives, not performance
claims. Missing quotes, mixed build history, correlated setups, small
subgroups and multiple comparisons limit conclusions. No scanner,
watchlist, 3-Bar/4-Bar, flag discovery, ORB, sizing or execution rules were
changed; no additional broker execution was enabled.
