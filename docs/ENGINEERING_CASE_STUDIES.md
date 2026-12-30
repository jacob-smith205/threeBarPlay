# Engineering Case Studies

The scenarios below are fictional descriptions of behaviors the system handles.
Automated validation uses fake broker events or synthetic inputs. It does not
replace a supervised IBKR PAPER session.

## 1. Asynchronous Partial Fills

- **Engineering problem:** An entry can fill in pieces while order-status updates arrive before or after executions.
- **Technical challenge:** A cumulative status update is not an additional fill, and reconnects can replay a known execution.
- **Implemented solution:** Key accepted fills by execution ID, derive weighted entry prices from the ledger, and reconcile identity and remaining exposure against broker snapshots.
- **Validation:** Fake-broker regressions vary callback order, replay execution IDs, and test restart and late-fill paths.
- **Remaining limitations:** Broker messages after a real disconnect can be delayed or incomplete. Manual review is needed where matching evidence is unavailable.

## 2. Protective-Order Synchronization

- **Engineering problem:** The quantity covered by a protective stop changes when the position fills, scales out, or is reduced.
- **Technical challenge:** A request to modify a stop does not prove that the broker accepted the new quantity or cancelled the old one.
- **Implemented solution:** Track stop acknowledgement separately from requested state and position coverage. Compare acknowledged quantity with remaining exposure before declaring the position protected.
- **Validation:** Fake-broker tests cover rejected modifications, partial exits, stale stop sizes, and delayed acknowledgements.
- **Remaining limitations:** Independent orders are not atomic. TWS timing, cancel/replace races, and recovery still need supervised PAPER validation after changes.

## 3. Futures Contract Lifecycle

- **Engineering problem:** A futures root is stable, but a specific tradable contract expires.
- **Technical challenge:** An expired ID, ambiguous contract response, or unavailable data can produce repeated errors or route the wrong identity.
- **Implemented solution:** Select and qualify the relevant contract, preserve root and specific contract identity separately, and bound retry/recovery behavior.
- **Validation:** Synthetic fixtures test rollover around expiry, absent contracts, error isolation, and identity checks.
- **Remaining limitations:** IBKR contract details and data entitlements depend on the installed session. A fake contract list cannot establish broker availability.

## 4. Simulation and Execution Integrity

- **Engineering problem:** The strategy plan and actual execution have different prices, quantities, risks, and costs.
- **Technical challenge:** A resize or emergency exit can contaminate strategy evaluation if broker figures overwrite simulated denominators.
- **Implemented solution:** Preserve simulation risk, actual initial risk, and retained actual risk separately; deduplicate commissions by execution ID; retain invalid trades in account P&L while excluding them from comparable R.
- **Validation:** Synthetic tests reconcile net P&L, repeated commissions, partial risk reductions, and noncomparable outcomes.
- **Remaining limitations:** A genuine execution/simulation mismatch can have several overlapping causes. The report does not pretend to fully attribute the dollar difference.

## 5. Causal Research

- **Engineering problem:** Eventual fills are tempting substitutes for prices that were known before submitting an order.
- **Technical challenge:** Feed delays, different clocks, and bar-close timing can create lookahead or false precision.
- **Implemented solution:** Separate timestamped pre-order quote evidence from retrospective weighted fills and report missing inputs. Record conditional second-trade results separately from what happened eventually.
- **Validation:** Synthetic fixtures test timestamps after submission, stale quotes, missing values, and same-time ambiguity. Fake-broker tests verify optional quotes do not change order terms.
- **Remaining limitations:** Quote proxies do not guarantee execution prices; threshold subsets are not account-path replays and are not validated trading rules.
