# Configuration

## Offline Research

The [synthetic demo](../examples/sample_data/README.md) requires no
configuration, credentials, external feed, or TWS. Install the dependencies
and run `research_analyzer.py`, not `main.py`. Select a new output directory
for each run.

## Broker-Connected Modes

`config.py` holds project defaults. The CLI accepts `--host`, `--port`,
`--client-id`, `--tickers` and `--output-dir`. Choose your own local client
settings and output location. Broker authentication remains in TWS or IB
Gateway; the project does not need to store a username or password.

- For an intentional data-only scan, use `python main.py --once` against
  the local TWS/Gateway PAPER endpoint. This contacts the broker but does
  not use the execution client. The usual TWS PAPER API port in the code is
  7497; verify it against your installation.
- `EXPECTED_IBKR_PAPER_ACCOUNT` is read from the **process environment at
  startup**. [.env.example](../.env.example) documents the name; it is not
  auto-loaded. The empty example does not authorize orders. Keep the
  variable unset for data-only work and do not use actual account IDs in
  source, docs, or shared shell transcripts.
- Before supervised PAPER testing, confirm you are signed into PAPER, verify
  the API settings and account match, set the variable privately in the
  current process, and review the dedicated execution client and risk
  configuration. Running `python main.py --schedule` under those conditions
  can submit PAPER orders. It is not the demo or CI command. Preserve the
  live-order prohibition and keep `ENABLE_IBKR_PAPER_ORDER_PLACEMENT` disabled
  in a local deployment when you want no broker order submission.

Keep inputs/outputs local. `--output-dir` is useful to separate broker
state, CSV reports, and private data from the source checkout.
