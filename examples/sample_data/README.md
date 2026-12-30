# Synthetic research example

These hand-written CSVs contain fictional prices, fills, fees, and events. The
symbols supply the analyzer's expected instrument labels; their recorded
prices are not market data. There are no account IDs, broker exports, or
recorded market bars. The files are read-only inputs, not order instructions.

From the project root:

```powershell
python research_analyzer.py --data-dir examples/sample_data --output-dir research_output_demo
```

Start with `research_report.md`, then follow these reports:

| Report | What to look for |
| --- | --- |
| `entry_displacement_trades.csv` | The fictional long enters at a weighted 1000.375, giving +0.125 planned R of adverse fill displacement. No bid/ask evidence is provided. |
| `actual_execution_performance.csv` | The long has gross P&L of 26.25, commissions of 2.40 and net P&L of 23.85. The invalid short still contributes its -13.40 net P&L but has no comparable R. |
| `matched_execution_comparison.csv` | Each execution is matched with the corresponding official simulation. The long's planned 30.00 simulation risk and 33.75 retained execution risk stay separate. |
| `research_session_coverage.csv` | The second session has a futures signal but neither a plan nor diagnostics: it is classified as incomplete, not a zero-trade day. The first session also deliberately omits original broker state and diagnostics. |
