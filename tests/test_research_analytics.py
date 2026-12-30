"""Synthetic tests for research arithmetic, causality and archive integrity."""

import csv
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from research_analyzer import (
    _etf_sensitivities, _execution, _exit_rows, _quote, main, match_execution, paired_runners, plans, sequence,
)
from research_data_loader import load
from research_metrics import bootstrap, displacement, measure, thresholds
from research_quotes import quote_snapshot


DAY = "2026-12-22"
NOW = datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc)


def at(seconds):
    return (NOW + timedelta(seconds=seconds)).isoformat()


def write_csv(path, rows, columns=None):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ResearchAnalyticsTests(unittest.TestCase):
    def test_displacement_sign_and_original_stop_with_synthetic_prices(self):
        for direction, theoretical, stop, entry, expected in [
            ("LONG", 100, 98, 101, .5), ("LONG", 100, 98, 99, -.5),
            ("SHORT", 100, 102, 99, .5), ("SHORT", 100, 102, 101, -.5),
            ("LONG", 1000.0, 993.0, 1004.0, .5714285714),
            ("SHORT", 1200.0, 1208.5, 1195.4, .5411764706),
        ]:
            with self.subTest(direction=direction, entry=entry):
                distance, points, r = displacement(direction, theoretical, entry, stop)
                self.assertEqual(distance, abs(theoretical-stop))
                self.assertEqual(abs(points), abs(theoretical-entry))
                self.assertAlmostEqual(r, expected)
        self.assertIsNone(displacement("LONG", 100, 101, 100)[2])
        self.assertIsNone(displacement("LONG", 100, 101, None)[2])

    def test_quotes_require_live_fresh_correct_side_preorder(self):
        values = dict(bid=99, ask=101, last=100.5, market_data_type=1)
        stamps = dict(bid=at(-2), ask=at(-1), last=at(-1))
        for direction, expected in (("LONG", 101), ("SHORT", 99)):
            snap = quote_snapshot(values, stamps, NOW, direction)
            self.assertEqual(_quote(snap, direction, 100, 98, NOW)[0], expected)
            self.assertIsNone(_quote(snap, direction, 100, 98, NOW-timedelta(seconds=2))[0])
        snap = quote_snapshot(values, dict(bid=at(-6), ask=at(-1), last=at(-1)), NOW, "LONG")
        self.assertEqual(snap["quote_status"], "LAST_ONLY")
        self.assertEqual(_quote(snap, "LONG", 100, 98, NOW)[3], .25)
        snap = quote_snapshot(dict(last=101, market_data_type=1), {}, NOW, "LONG")
        self.assertIsNone(snap["quote_bid"])
        self.assertIsNone(snap.get("pre_submission_price"))
        self.assertEqual(quote_snapshot(dict(values, market_data_type=3), stamps, NOW, "LONG")["quote_status"],
                         "DELAYED_FROZEN_OR_UNKNOWN")
        self.assertEqual(quote_snapshot(values, {"ask": at(-6), "bid": at(-6)}, NOW, "LONG")["quote_status"],
                         "STALE_OR_INVALID")

    def test_subsets_do_not_mutate_trade_records_or_mix_evidence(self):
        rows = [dict(r=1, pnl=10, move=value, actual_entry=100, trade_allowed=True)
                for value in (.35, -.35, .30, None)]
        reports = list(thresholds(rows, "RETROSPECTIVE_FILL_DISPLACEMENT_ANALYSIS", "move"))
        adverse, absolute = [r for r in reports if r["max_displacement_r"] == .30]
        self.assertEqual((adverse["retained"], absolute["retained"], absolute["missing_displacement"]), (2, 1, 1))
        self.assertTrue(all(r["trade_allowed"] for r in rows))
        self.assertEqual(len(reports), 15)
        self.assertEqual(list(thresholds(rows, "PRE_SUBMISSION_BID_ASK", "quote"))[0]["usable_displacement"], 0)

    def test_metrics_and_reproducible_session_bootstrap(self):
        m = measure([2, -1, -1, 1.5, None])
        for key, expected in dict(total_r=1.5, average_r=.375, win_rate=.50,
                                  gross_winning_r=3.5, gross_losing_r=2,
                                  profit_factor=1.75, max_drawdown_r=2, resolved=4, breakevens=0).items():
            self.assertEqual(m[key], expected)
        self.assertEqual(measure([1])["profit_factor_status"], "NO_LOSSES")
        self.assertEqual(measure([-1])["profit_factor"], 0)
        self.assertEqual(measure([0])["breakevens"], 1)
        self.assertIsNone(measure([])["total_r"])
        self.assertIsNone(measure([None])["last_10_average_r"])
        rows = [dict(date=f"2026-12-{i+1:02d}", r=(-1)**i) for i in range(6)]
        self.assertEqual(bootstrap(rows, 14, 50), bootstrap(rows, 14, 50))
        self.assertTrue(bootstrap(rows, 14, 50))

    def test_sequences_use_distinct_order_and_no_hindsight(self):
        first = dict(date=DAY, trade_id="z", entered=at(0), selection_rank=1, selection_time=at(0),
                     closed=at(10), causal_closed=at(12), r=2)
        second = dict(first, trade_id="a", entered=at(0), selection_rank=2, selection_time=at(20), r=-1)
        ranked, cond = sequence([second, first], "SIMULATION")
        self.assertEqual([r["trade_id"] for r in ranked], ["z", "a"])
        self.assertEqual(sum(r["r"] for r in ranked if r["position"] == 2), -1)
        self.assertEqual(cond[0]["condition"], "CLOSED_WIN")
        self.assertEqual(sequence([first, second], "ACTUAL")[0][0]["order_status"], "ORDER_UNAVAILABLE")
        cases = [
            (dict(second, selection_time=at(11)), first, "STATE_UNAVAILABLE"),
            (dict(second, selection_time=at(8)), first, "STILL_OPEN"),
            (second, dict(first, r=-1), "CLOSED_LOSS"),
        ]
        for next_trade, lead, expected in cases:
            self.assertEqual(sequence([next_trade, lead], "SIMULATION")[1][0]["condition"], expected)
        actual = [dict(second, entered=at(20)), dict(first, entered=at(0))]
        self.assertEqual([t["trade_id"] for t in sequence(actual, "ACTUAL")[0]], ["z", "a"])

    def test_broker_fills_are_weighted_and_invalid_r_is_not_comparable(self):
        fills = [dict(exec_id="a", order_role="ENTRY", quantity=1, price=101, timestamp=at(1)),
                 dict(exec_id="b", order_role="ENTRY", quantity=3, price=102, timestamp=at(2))]
        row = dict(date=DAY, symbol="MES", trade_id="broker", signal_id="sig", direction="LONG",
                   orb_window_minutes=15, entry_filled_quantity=4, theoretical_signal_price=100,
                   initial_broker_stop_price=98, actual_retained_initial_risk=22,
                   execution_fills_by_exec_id={"a": fills[0], "a_again": fills[0], "b": fills[1]},
                   net_realized_pnl=-35, commission=2.2, status="CLOSED", management_valid=False)
        actual, entries, _, _ = _execution(dict(actual=[row], state=[], events=[]), {}, [])
        self.assertEqual(len(actual), 1)
        self.assertEqual(entries[0]["actual_entry"], 101.75)
        self.assertEqual(entries[0]["signed_entry_displacement_r"], .875)
        self.assertIsNone(entries[0]["pre_submission_signed_displacement_r"])
        self.assertIsNone(actual[0]["r"])
        self.assertEqual(actual[0]["pnl"], -35)
        self.assertEqual(actual[0]["commission"], 2.2)
        raw = dict(date=DAY, symbol="MES", paper_plan_id="sim", signal_id="sig", direction="LONG",
                   orb_window_minutes=15, trade_allowed=True, simulation_initial_risk=100,
                   final_realized_pnl_simulated=150)
        sim = plans([raw, dict(raw, paper_plan_id="skip", trade_allowed=False),
                     dict(raw, symbol="MNQ", paper_plan_id="shadow")], {}, "OFFICIAL_SIMULATION", {"MES"})
        matched, _ = match_execution(sim, actual, [])
        self.assertEqual((len(sim), matched[0]["simulation_risk"], matched[0]["retained_risk"]), (1, 100, 22))
        self.assertEqual(matched[0]["execution_minus_simulation_pnl"], -185)

    def test_stop_ack_revision_and_unconfirmed_gap(self):
        fill = dict(exec_id="stop", order_role="PROTECTIVE_STOP", order_id=9, quantity=2, price=101.5, timestamp=at(6))
        events = [dict(event_type="PROTECTIVE_STOP_ACTIVE", order_id=9, price=price, order_role="PROTECTIVE_STOP",
                       event_timestamp=at(second), event_id=str(second)) for price, second in [(98, 1), (102, 4), (103, 8)]]
        row = dict(date=DAY, symbol="MES", direction="LONG", timeframe=15, trade_id="x", multiplier=5,
                   min_tick=.25, planned_stop_distance=2, actual_entry=100, r=1, retained_risk=24)
        first = _exit_rows(row, [fill], events)[0]
        self.assertEqual((first["intended_stop"], first["signed_slippage_points"], first["signed_slippage_dollars"]),
                         (102, .5, 5))
        events.append(dict(events[0], event_type="PROTECTIVE_STOP_REPLACE_SUBMITTED", event_timestamp=at(5)))
        self.assertIsNone(_exit_rows(row, [fill], events)[0]["intended_stop"])

    def test_archives_are_read_only_deduplicated_and_domain_specific(self):
        with tempfile.TemporaryDirectory() as path:
            base = Path(path)
            stock = base / "setup_signals_20261222_all.csv"
            write_csv(stock, [dict(signal_id="one", ticker="A"), dict(signal_id="two", ticker="A")])
            original = stock.read_bytes()
            copied = base / stock.name
            archive = base / "overlap.zip"
            with ZipFile(archive, "w") as zipped:
                zipped.writestr(f"week/{stock.name}", original)
                zipped.writestr(f"other/{stock.name}", original.replace(b"one,A", b"one,B"))
            write_csv(base / "futures_orb_execution_events_20261222.csv",
                      [dict(event_id="one", error_code=200), dict(event_id="one", error_code=200)])
            write_csv(base / "etf_orb_signals_20261222_all.csv", [dict(signal_id="e", symbol="SPY")])
            write_csv(base / "etf_orb_outcomes_20261222_all.csv", [], ["signal_id", "stop_model"])
            write_csv(base / "etf_orb_diagnostics_20261222_all.csv", [], ["status"])
            tables, manifest, issues, coverage = load([base], "2026-11-05", DAY)
            statuses = {(r["date"], r["domain"]): r["status"] for r in coverage}
            self.assertEqual(len(tables["setup_signals"]), 2)
            self.assertEqual(len(tables["futures_orb_execution_events"]), 1)
            self.assertIn("DUPLICATE_FILE", {r["status"] for r in manifest})
            self.assertIn("CONFLICTING_RECORD", {r["issue"] for r in issues})
            self.assertEqual(statuses[DAY, "ETF"], "COMPLETE_HEALTHY_SESSION")
            self.assertEqual(statuses[DAY, "FUTURES_ORB"], "CONTRACT_QUALIFICATION_FAILURE")
            self.assertEqual(statuses[DAY, "STOCK"], "INCOMPLETE_DATA_SESSION")
            self.assertEqual(statuses["2026-11-06", "STOCK"], "BOT_NOT_STARTED")
            self.assertEqual(copied.read_bytes(), original)

    def test_etf_sensitivity_and_paired_runner_keep_models_separate(self):
        rows = [dict(date=DAY, symbol="SPY", model="ATR", r=v) for v in (3, 1, -1)] + [
            dict(date=DAY, symbol="SPY", model="MID", r=.5)]
        outliers, costs = _etf_sensitivities(rows, [0, .1])
        self.assertEqual(next(r["total_r"] for r in outliers if r["model"] == "ATR" and r["requested_exclusions"] == 1), 0)
        self.assertAlmostEqual(next(r["total_r"] for r in costs if r["model"] == "ATR" and r["hypothetical_cost_r"] == .1), 2.7)
        self.assertEqual(rows[0]["r"], 3)
        sim = [dict(date=DAY, trade_id="t", runner_contracts=2)]
        runner = [dict(date=DAY, paper_plan_id="t", method_name=model, total_trade_R_with_method=value)
                  for model, value in [("OFFICIAL_1_0_ATR_TRAIL", 1), ("MAX_FAVORABLE_EXIT", 2), ("MISSING", None)]]
        pairs = paired_runners(runner, sim)
        self.assertEqual(len(pairs), 2)
        self.assertEqual([(r["incremental_r"], r["hindsight"]) for r in pairs], [(0, False), (1, True)])

    def test_cli_never_connects_or_places_orders_and_filters_dates(self):
        with tempfile.TemporaryDirectory() as path:
            base = Path(path)
            for day in ("20261221", "20261222"):
                write_csv(base / f"setup_signals_{day}_all.csv", [dict(signal_id=day, ticker="A", setup_type="3_BAR")])
            args = ["--data-dir", str(base), "--start-date", DAY, "--end-date", DAY, "--seed", "33"]
            with (
                patch("ib_async.IB.connectAsync", side_effect=AssertionError("offline only")),
                patch("ib_async.IB.placeOrder", side_effect=AssertionError("offline only")),
            ):
                one = main(args + ["--output-dir", str(base / "one")])
                two = main(args + ["--output-dir", str(base / "two")])
            self.assertEqual(one["earliest_source"], DAY)
            self.assertEqual(one["latest_source"], DAY)
            self.assertEqual(one["csv_rows"], two["csv_rows"])
            self.assertEqual(one["csv_columns"], two["csv_columns"])
            self.assertEqual(one["csv_rows"]["stock_strategy_performance"], 1)
            self.assertTrue(one["research_only"])
            self.assertEqual((base/"one"/"stock_strategy_performance.csv").read_bytes(),
                             (base/"two"/"stock_strategy_performance.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
