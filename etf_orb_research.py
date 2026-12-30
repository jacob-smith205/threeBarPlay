"""Research-only SPY/QQQ Opening Range Breakout analysis.

The module collects regular-session stock bars, detects close-confirmed 2-minute
breakouts for 15/20/25-minute opening ranges, and compares four stop models.
It intentionally has no dependency on the broker execution service.
"""

from __future__ import annotations

import logging
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import ScannerConfig
from data_manager import IBDataManager
from futures_indicators import add_average_true_range


EASTERN = ZoneInfo("America/New_York")
STOP_MODELS = ("MIDPOINT", "OPPOSITE_SIDE", "1_5_ATR", "2_0_ATR")
ETF_SIGNAL_COLUMNS = [
    "signal_id", "date", "symbol", "asset_type", "mode", "strategy_name",
    "orb_window_minutes", "direction", "opening_range_start",
    "opening_range_end", "opening_range_high", "opening_range_low",
    "opening_range_midpoint", "opening_range_size", "breakout_candle_time",
    "breakout_candle_open", "breakout_candle_high", "breakout_candle_low",
    "breakout_candle_close", "breakout_candle_volume", "entry_price",
    "atr_value", "stop_midpoint", "stop_opposite_side", "stop_1_5_atr",
    "stop_2_0_atr", "measured_move_target", "detection_time",
    "broker_order_allowed",
]
ETF_DIAGNOSTIC_COLUMNS = [
    "diagnostic_id", "timestamp", "symbol", "mode", "orb_window_minutes",
    "result", "rejection_reason", "opening_range_start", "opening_range_end",
    "opening_range_high", "opening_range_low", "candidate_breakout_time",
    "broker_order_allowed",
]
ETF_OUTCOME_COLUMNS = [
    "outcome_id", "signal_id", "date", "symbol", "mode",
    "orb_window_minutes", "direction", "stop_model", "entry_price",
    "stop_price", "risk_points", "hit_1R", "hit_1_5R", "hit_2R",
    "hit_measured_move", "time_to_1R", "time_to_1_5R", "time_to_2R",
    "stop_hit", "time_to_stop", "first_event", "first_event_time",
    "max_favorable_points", "max_adverse_points", "max_favorable_R",
    "max_adverse_R", "final_price", "full_day_result_R", "bars_checked",
    "broker_order_allowed", "trade_exit_reason", "trade_exit_time",
    "trade_exit_price", "trade_result_R", "trade_result_classification",
    "trade_duration_minutes", "trade_bars_checked", "same_bar_ambiguity",
    "outcome_notes", "full_day_hit_1R", "full_day_hit_1_5R",
    "full_day_hit_2R", "full_day_hit_measured_move",
    "post_exit_hit_1R", "post_exit_hit_1_5R", "post_exit_hit_2R",
    "post_exit_hit_measured_move", "full_day_max_favorable_points",
    "full_day_max_adverse_points", "full_day_max_favorable_R",
    "full_day_max_adverse_R", "post_exit_max_favorable_points",
    "post_exit_max_adverse_points", "post_exit_max_favorable_R",
    "post_exit_max_adverse_R", "full_day_final_price",
]

ETF_SUMMARY_COLUMNS = [
    "date", "symbol", "stop_model", "trades", "resolved_trades", "wins",
    "losses", "breakevens", "unresolved", "win_rate", "average_R",
    "total_R",
]


class ETFORBResearchMonitor:
    """Run isolated SPY/QQQ ORB research and write ETF-only CSV ledgers."""

    def __init__(
        self,
        config: ScannerConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

    async def monitor(
        self,
        data_manager: IBDataManager,
        *,
        detection_time: datetime,
        output_dir: Path,
    ) -> None:
        """Fetch completed RTH bars and update all ETF research outputs."""
        if not self.config.enable_etf_orb_research:
            return
        now = self._as_et(detection_time)
        signals: list[dict[str, Any]] = []
        diagnostics: list[dict[str, Any]] = []
        bars_by_symbol: dict[str, pd.DataFrame] = {}

        for symbol in self.config.etf_orb_symbols:
            normalized_symbol = str(symbol).strip().upper()
            try:
                bars_2min = await data_manager.get_stock_bars(
                    normalized_symbol,
                    use_rth=False,
                    duration=self.config.etf_orb_duration,
                    bar_size=self.config.etf_orb_bar_size,
                )
                bars_5min = await data_manager.get_stock_bars(
                    normalized_symbol,
                    use_rth=False,
                    duration=self.config.etf_orb_duration,
                    bar_size="5 mins",
                )
                session_2min = self._completed_session_bars(bars_2min, now, 2)
                session_5min = self._completed_session_bars(bars_5min, now, 5)
                bars_by_symbol[normalized_symbol] = session_2min
                detected, checked = self.analyze_symbol_bars(
                    symbol=normalized_symbol,
                    bars_2min=session_2min,
                    bars_5min=session_5min,
                    detection_time=now,
                )
                signals.extend(detected)
                diagnostics.extend(checked)
                print(
                    f"ETF ORB {normalized_symbol}: 2-min bars={len(session_2min)}, "
                    f"signals={len(detected)}, mode=RESEARCH_ONLY."
                )
            except Exception as exc:
                self.logger.warning("ETF ORB research failed for %s: %s", symbol, exc)
                diagnostics.append(
                    self._diagnostic(
                        now, normalized_symbol, 0, "ERROR", str(exc), None, None
                    )
                )

        self._write_outputs(
            output_dir=output_dir,
            detection_time=now,
            signals=signals,
            diagnostics=diagnostics,
            bars_by_symbol=bars_by_symbol,
        )

    def analyze_symbol_bars(
        self,
        *,
        symbol: str,
        bars_2min: pd.DataFrame,
        bars_5min: pd.DataFrame,
        detection_time: datetime,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Detect the first close outside each completed opening-range window."""
        now = self._as_et(detection_time)
        signals: list[dict[str, Any]] = []
        diagnostics: list[dict[str, Any]] = []
        if bars_2min.empty or bars_5min.empty:
            for window in self.config.etf_orb_windows_minutes:
                diagnostics.append(
                    self._diagnostic(
                        now, symbol, window, "NOT_ENOUGH_DATA",
                        "missing completed current-session bars", None, None,
                    )
                )
            return signals, diagnostics

        prepared_2min = add_average_true_range(
            bars_2min.sort_values("date").reset_index(drop=True),
            int(self.config.futures_orb_atr_period),
        )
        opening_start = datetime.combine(now.date(), time(9, 30), tzinfo=EASTERN)
        for window in self.config.etf_orb_windows_minutes:
            opening_end = opening_start + timedelta(minutes=int(window))
            if now < opening_end:
                diagnostics.append(
                    self._diagnostic(
                        now, symbol, window, "WAITING",
                        "opening range is not complete", opening_start, opening_end,
                    )
                )
                continue
            opening = bars_5min[
                (bars_5min["date"] >= pd.Timestamp(opening_start))
                & (bars_5min["date"] < pd.Timestamp(opening_end))
            ]
            if opening.empty:
                diagnostics.append(
                    self._diagnostic(
                        now, symbol, window, "NOT_ENOUGH_DATA",
                        "no bars in opening range", opening_start, opening_end,
                    )
                )
                continue
            opening_high = float(opening["high"].max())
            opening_low = float(opening["low"].min())
            candidates = prepared_2min[
                prepared_2min["date"] >= pd.Timestamp(opening_end)
            ]
            breakout = None
            direction = ""
            for _, bar in candidates.iterrows():
                close = float(bar["close"])
                if close > opening_high:
                    breakout, direction = bar, "LONG"
                    break
                if close < opening_low:
                    breakout, direction = bar, "SHORT"
                    break
            if breakout is None:
                diagnostics.append(
                    self._diagnostic(
                        now, symbol, window, "REJECTED",
                        "no completed 2-minute close outside opening range",
                        opening_start, opening_end,
                        opening_high=opening_high, opening_low=opening_low,
                    )
                )
                continue
            signal = self._signal_row(
                symbol=symbol,
                window=window,
                direction=direction,
                opening_start=opening_start,
                opening_end=opening_end,
                opening_high=opening_high,
                opening_low=opening_low,
                breakout=breakout,
                detection_time=now,
            )
            signals.append(signal)
            diagnostics.append(
                self._diagnostic(
                    now, symbol, window, "DETECTED", "", opening_start,
                    opening_end, opening_high=opening_high,
                    opening_low=opening_low,
                    candidate_time=breakout["date"],
                )
            )
        return signals, diagnostics

    def _signal_row(
        self,
        *,
        symbol: str,
        window: int,
        direction: str,
        opening_start: datetime,
        opening_end: datetime,
        opening_high: float,
        opening_low: float,
        breakout: pd.Series,
        detection_time: datetime,
    ) -> dict[str, Any]:
        entry = float(breakout["close"])
        midpoint = (opening_high + opening_low) / 2.0
        atr = pd.to_numeric(breakout.get("atr"), errors="coerce")
        atr_value = float(atr) if not pd.isna(atr) and atr > 0 else None
        sign = 1 if direction == "LONG" else -1
        stop_midpoint = midpoint
        stop_opposite = opening_low if direction == "LONG" else opening_high
        stop_1_5 = entry - sign * atr_value * 1.5 if atr_value else None
        stop_2_0 = entry - sign * atr_value * 2.0 if atr_value else None
        signal_id = "|".join(
            (
                detection_time.strftime("%Y%m%d"), symbol, str(window), direction,
                pd.Timestamp(breakout["date"]).isoformat(),
            )
        )
        return {
            "signal_id": signal_id,
            "date": detection_time.date().isoformat(),
            "symbol": symbol,
            "asset_type": "ETF",
            "mode": "RESEARCH_ONLY",
            "strategy_name": "ETF_ORB",
            "orb_window_minutes": int(window),
            "direction": direction,
            "opening_range_start": opening_start.isoformat(),
            "opening_range_end": opening_end.isoformat(),
            "opening_range_high": opening_high,
            "opening_range_low": opening_low,
            "opening_range_midpoint": midpoint,
            "opening_range_size": opening_high - opening_low,
            "breakout_candle_time": pd.Timestamp(breakout["date"]).isoformat(),
            "breakout_candle_open": float(breakout["open"]),
            "breakout_candle_high": float(breakout["high"]),
            "breakout_candle_low": float(breakout["low"]),
            "breakout_candle_close": entry,
            "breakout_candle_volume": float(breakout["volume"]),
            "entry_price": entry,
            "atr_value": atr_value,
            "stop_midpoint": stop_midpoint,
            "stop_opposite_side": stop_opposite,
            "stop_1_5_atr": stop_1_5,
            "stop_2_0_atr": stop_2_0,
            "measured_move_target": entry + sign * (opening_high - opening_low),
            "detection_time": detection_time.isoformat(),
            "broker_order_allowed": False,
        }

    def _write_outputs(
        self,
        *,
        output_dir: Path,
        detection_time: datetime,
        signals: list[dict[str, Any]],
        diagnostics: list[dict[str, Any]],
        bars_by_symbol: dict[str, pd.DataFrame],
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        date_text = detection_time.strftime("%Y%m%d")
        signal_path = output_dir / f"etf_orb_signals_{date_text}_all.csv"
        diagnostic_path = output_dir / f"etf_orb_diagnostics_{date_text}_all.csv"
        outcome_path = output_dir / f"etf_orb_outcomes_{date_text}_all.csv"
        shadow_path = output_dir / f"etf_orb_shadow_trades_{date_text}_all.csv"

        signal_frame = self._merge_unique(
            signal_path, signals, "signal_id", ETF_SIGNAL_COLUMNS
        )
        self._merge_unique(
            diagnostic_path, diagnostics, "diagnostic_id", ETF_DIAGNOSTIC_COLUMNS
        )
        outcomes = self._evaluate_outcomes(signal_frame, bars_by_symbol, detection_time)
        outcomes.to_csv(outcome_path, index=False)
        shadow = self._select_shadow_trades(signal_frame, outcomes)
        shadow.to_csv(shadow_path, index=False)
        self._write_summary(shadow, output_dir, date_text)
        self._write_symbol_performance(output_dir)

    def _evaluate_outcomes(
        self,
        signals: pd.DataFrame,
        bars_by_symbol: dict[str, pd.DataFrame],
        detection_time: datetime,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        detection_et = self._as_et(detection_time)
        cutoff = datetime.combine(
            detection_et.date(),
            time.fromisoformat(self.config.etf_orb_force_close_time_et),
            tzinfo=EASTERN,
        )
        horizon_complete = detection_et >= cutoff
        for signal in signals.to_dict("records"):
            bars = bars_by_symbol.get(str(signal.get("symbol")), pd.DataFrame())
            trigger = pd.to_datetime(signal.get("breakout_candle_time"), errors="coerce")
            if pd.isna(trigger) or bars.empty:
                continue
            if trigger.tzinfo is None:
                trigger = trigger.tz_localize(EASTERN)
            future = bars[bars["date"] > trigger].copy()
            future = future[future["date"] <= min(detection_et, cutoff)]
            for model in STOP_MODELS:
                stop = self._stop_for_model(signal, model)
                rows.append(
                    self._outcome_row(
                        signal,
                        model,
                        stop,
                        future,
                        horizon_complete=horizon_complete,
                    )
                )
        return pd.DataFrame(rows, columns=ETF_OUTCOME_COLUMNS)

    def _outcome_row(
        self,
        signal: dict[str, Any],
        model: str,
        stop: float | None,
        future: pd.DataFrame,
        *,
        horizon_complete: bool = True,
    ) -> dict[str, Any]:
        """Evaluate one stop model without letting post-exit bars alter the trade.

        The selected stop distance defines one unit of risk for this model, so a
        stop fill is always exactly -1R. Full-day excursions are calculated in a
        separate pass and retained only as explicitly named diagnostics.
        """
        direction = str(signal["direction"])
        entry = float(signal["entry_price"])
        risk = abs(entry - stop) if stop is not None else None
        sign = 1 if direction == "LONG" else -1
        targets = {
            "1R": entry + sign * risk if risk else None,
            "1_5R": entry + sign * risk * 1.5 if risk else None,
            "2R": entry + sign * risk * 2.0 if risk else None,
            "MEASURED_MOVE": self._number(signal.get("measured_move_target")),
        }
        prepared = future.copy()
        if not prepared.empty:
            prepared["date"] = pd.to_datetime(prepared["date"], errors="coerce")
            prepared = prepared.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

        full_day_hit_times: dict[str, str | None] = {key: None for key in targets}
        full_day_max_favorable = 0.0
        full_day_max_adverse = 0.0
        for _, bar in prepared.iterrows():
            favorable, adverse = self._bar_excursions(bar, entry, direction)
            full_day_max_favorable = max(full_day_max_favorable, favorable)
            full_day_max_adverse = max(full_day_max_adverse, adverse)
            bar_time = pd.Timestamp(bar["date"]).isoformat()
            for label, target in targets.items():
                if (
                    full_day_hit_times[label] is None
                    and self._target_touched(bar, target, direction)
                ):
                    full_day_hit_times[label] = bar_time

        # Official theoretical-trade metrics are updated only through this stop
        # model's first exit bar. A stop in one model never affects another.
        hit_times: dict[str, str | None] = {key: None for key in targets}
        stop_time: str | None = None
        stop_position: int | None = None
        first_event = "UNRESOLVED"
        first_event_time: str | None = None
        same_bar_ambiguity = False
        max_favorable = 0.0
        max_adverse = 0.0
        trade_bars_checked = 0
        for position, bar in prepared.iterrows():
            trade_bars_checked += 1
            favorable, adverse = self._bar_excursions(bar, entry, direction)
            max_favorable = max(max_favorable, favorable)
            max_adverse = max(max_adverse, adverse)
            bar_time = pd.Timestamp(bar["date"]).isoformat()
            touched_stop = self._stop_touched(bar, stop, direction)
            touched_targets = {
                label
                for label, target in targets.items()
                if hit_times[label] is None
                and self._target_touched(bar, target, direction)
            }

            if touched_stop:
                stop_time = bar_time
                stop_position = int(position)
                # OHLC data cannot reveal whether a newly touched target or the
                # stop came first. Preserve the conservative stop-first policy.
                same_bar_ambiguity = bool(touched_targets)
                if risk:
                    max_adverse = min(max_adverse, risk)
                if first_event == "UNRESOLVED" and "1R" in touched_targets:
                    first_event = "AMBIGUOUS"
                    first_event_time = bar_time
                elif first_event == "UNRESOLVED":
                    first_event = "STOP_HIT"
                    first_event_time = bar_time
                break

            for label in touched_targets:
                hit_times[label] = bar_time
            if first_event == "UNRESOLVED" and "1R" in touched_targets:
                first_event = "TARGET_1R_HIT"
                first_event_time = hit_times["1R"]

        full_day_final_price = (
            float(prepared.iloc[-1]["close"]) if not prepared.empty else None
        )
        full_day_result = (
            (full_day_final_price - entry) * sign / risk
            if full_day_final_price is not None and risk
            else None
        )

        post_exit = (
            prepared.iloc[stop_position + 1 :]
            if stop_position is not None
            else prepared.iloc[0:0]
        )
        post_exit_hit_times: dict[str, str | None] = {key: None for key in targets}
        post_exit_max_favorable = 0.0
        post_exit_max_adverse = 0.0
        for _, bar in post_exit.iterrows():
            favorable, adverse = self._bar_excursions(bar, entry, direction)
            post_exit_max_favorable = max(post_exit_max_favorable, favorable)
            post_exit_max_adverse = max(post_exit_max_adverse, adverse)
            bar_time = pd.Timestamp(bar["date"]).isoformat()
            for label, target in targets.items():
                if (
                    post_exit_hit_times[label] is None
                    and self._target_touched(bar, target, direction)
                ):
                    post_exit_hit_times[label] = bar_time

        if stop_time is not None:
            trade_exit_reason = "STOP_HIT"
            trade_exit_time = stop_time
            trade_exit_price = stop
            trade_result = -1.0
        elif horizon_complete and not prepared.empty and risk:
            trade_exit_reason = "EOD_MARK"
            trade_exit_time = pd.Timestamp(prepared.iloc[-1]["date"]).isoformat()
            trade_exit_price = full_day_final_price
            trade_result = full_day_result
        else:
            trade_exit_reason = "UNRESOLVED"
            trade_exit_time = None
            trade_exit_price = None
            trade_result = None

        trade_classification = self._classify_result(trade_result)
        notes = (
            "Stop and unconfirmed milestone touched in the same 2-minute bar; "
            "conservative stop-first accounting applied."
            if same_bar_ambiguity
            else ""
        )
        return {
            "outcome_id": f"{signal['signal_id']}|{model}",
            "signal_id": signal["signal_id"],
            "date": signal["date"],
            "symbol": signal["symbol"],
            "mode": "RESEARCH_ONLY",
            "orb_window_minutes": signal["orb_window_minutes"],
            "direction": direction,
            "stop_model": model,
            "entry_price": entry,
            "stop_price": stop,
            "risk_points": risk,
            "hit_1R": hit_times["1R"] is not None,
            "hit_1_5R": hit_times["1_5R"] is not None,
            "hit_2R": hit_times["2R"] is not None,
            "hit_measured_move": hit_times["MEASURED_MOVE"] is not None,
            "time_to_1R": self._minutes_between(signal["breakout_candle_time"], hit_times["1R"]),
            "time_to_1_5R": self._minutes_between(signal["breakout_candle_time"], hit_times["1_5R"]),
            "time_to_2R": self._minutes_between(signal["breakout_candle_time"], hit_times["2R"]),
            "stop_hit": stop_time is not None,
            "time_to_stop": self._minutes_between(signal["breakout_candle_time"], stop_time),
            "first_event": first_event,
            "first_event_time": first_event_time,
            "max_favorable_points": max_favorable,
            "max_adverse_points": -max_adverse,
            "max_favorable_R": max_favorable / risk if risk else None,
            "max_adverse_R": -max_adverse / risk if risk else None,
            # Retained for compatibility: final_price is the last research-
            # horizon mark, not the theoretical trade exit price.
            "final_price": full_day_final_price,
            "full_day_result_R": full_day_result,
            "bars_checked": len(prepared),
            "broker_order_allowed": False,
            "trade_exit_reason": trade_exit_reason,
            "trade_exit_time": trade_exit_time,
            "trade_exit_price": trade_exit_price,
            "trade_result_R": trade_result,
            "trade_result_classification": trade_classification,
            "trade_duration_minutes": self._minutes_between(
                signal["breakout_candle_time"], trade_exit_time
            ),
            "trade_bars_checked": trade_bars_checked,
            "same_bar_ambiguity": same_bar_ambiguity,
            "outcome_notes": notes,
            "full_day_hit_1R": full_day_hit_times["1R"] is not None,
            "full_day_hit_1_5R": full_day_hit_times["1_5R"] is not None,
            "full_day_hit_2R": full_day_hit_times["2R"] is not None,
            "full_day_hit_measured_move": full_day_hit_times["MEASURED_MOVE"] is not None,
            "post_exit_hit_1R": post_exit_hit_times["1R"] is not None,
            "post_exit_hit_1_5R": post_exit_hit_times["1_5R"] is not None,
            "post_exit_hit_2R": post_exit_hit_times["2R"] is not None,
            "post_exit_hit_measured_move": post_exit_hit_times["MEASURED_MOVE"] is not None,
            "full_day_max_favorable_points": full_day_max_favorable,
            "full_day_max_adverse_points": -full_day_max_adverse,
            "full_day_max_favorable_R": full_day_max_favorable / risk if risk else None,
            "full_day_max_adverse_R": -full_day_max_adverse / risk if risk else None,
            "post_exit_max_favorable_points": post_exit_max_favorable,
            "post_exit_max_adverse_points": -post_exit_max_adverse,
            "post_exit_max_favorable_R": post_exit_max_favorable / risk if risk else None,
            "post_exit_max_adverse_R": -post_exit_max_adverse / risk if risk else None,
            "full_day_final_price": full_day_final_price,
        }

    def _select_shadow_trades(
        self,
        signals: pd.DataFrame,
        outcomes: pd.DataFrame,
    ) -> pd.DataFrame:
        if signals.empty or outcomes.empty:
            return pd.DataFrame(
                columns=ETF_OUTCOME_COLUMNS
                + ["shadow_trade_status"]
            )
        selected_ids: list[str] = []
        for _, group in signals.sort_values(
            ["orb_window_minutes", "breakout_candle_time"]
        ).groupby("symbol"):
            selected_ids.append(str(group.iloc[0]["signal_id"]))
        selected = outcomes[outcomes["signal_id"].astype(str).isin(selected_ids)].copy()
        selected["shadow_trade_status"] = "RESEARCH_ONLY"
        selected["broker_order_allowed"] = False
        return selected

    def _write_summary(self, shadow: pd.DataFrame, output_dir: Path, date_text: str) -> None:
        if shadow.empty:
            summary = pd.DataFrame(columns=ETF_SUMMARY_COLUMNS)
        else:
            summary = self._summarize_official_results(shadow)
            summary.insert(0, "date", datetime.strptime(date_text, "%Y%m%d").date())
            summary = summary.reindex(columns=ETF_SUMMARY_COLUMNS)
        summary.to_csv(output_dir / f"etf_orb_daily_summary_{date_text}.csv", index=False)

    def _write_symbol_performance(self, output_dir: Path) -> None:
        base_dir = Path(self.config.output_dir)
        files = sorted(base_dir.glob("data_*/etf_orb_shadow_trades_*_all.csv"))
        frames = [self._safe_read(path) for path in files]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            performance = pd.DataFrame(columns=ETF_SUMMARY_COLUMNS[1:])
        else:
            all_rows = pd.concat(frames, ignore_index=True)
            if "outcome_id" in all_rows.columns:
                all_rows = all_rows.drop_duplicates(subset=["outcome_id"], keep="last")
            performance = self._summarize_official_results(all_rows)
            legacy_rows = int(self._legacy_outcome_mask(all_rows).sum())
            if legacy_rows:
                self.logger.info(
                    "ETF ORB cumulative summary derived official R for %d legacy rows "
                    "in memory; source CSV files were not rewritten.",
                    legacy_rows,
                )
        performance.to_csv(output_dir / "etf_orb_symbol_performance.csv", index=False)

    def _summarize_official_results(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Aggregate only exit-truncated trade results for ETF scorecards."""
        working = rows.copy()
        working["_official_R"] = self._official_result_series(working)
        working["_resolved"] = working["_official_R"].notna().astype(int)
        working["_win"] = (working["_official_R"] > 1e-12).astype(int)
        working["_loss"] = (working["_official_R"] < -1e-12).astype(int)
        working["_breakeven"] = (
            working["_official_R"].notna()
            & (working["_official_R"].abs() <= 1e-12)
        ).astype(int)
        working["_unresolved"] = working["_official_R"].isna().astype(int)
        summary = (
            working.groupby(["symbol", "stop_model"], as_index=False)
            .agg(
                trades=("outcome_id", "count"),
                resolved_trades=("_resolved", "sum"),
                wins=("_win", "sum"),
                losses=("_loss", "sum"),
                breakevens=("_breakeven", "sum"),
                unresolved=("_unresolved", "sum"),
                average_R=("_official_R", "mean"),
                total_R=("_official_R", "sum"),
            )
        )
        summary["win_rate"] = summary["wins"].div(
            summary["resolved_trades"].where(summary["resolved_trades"] > 0)
        )
        return summary[
            [
                "symbol", "stop_model", "trades", "resolved_trades", "wins",
                "losses", "breakevens", "unresolved", "win_rate",
                "average_R", "total_R",
            ]
        ]

    @staticmethod
    def _official_result_series(rows: pd.DataFrame) -> pd.Series:
        """Return official R, safely deriving it for legacy daily rows.

        Legacy stopped rows are deterministically -1R. Legacy non-stopped rows
        retain their EOD mark. This supports cumulative reporting without
        silently modifying historical source CSV files.
        """
        result = pd.Series(float("nan"), index=rows.index, dtype="float64")
        if "trade_result_R" in rows.columns:
            result = pd.to_numeric(rows["trade_result_R"], errors="coerce")
        # A new-format UNRESOLVED row deliberately has no official result yet.
        # Only rows that predate the explicit exit fields use the deterministic
        # legacy derivation below.
        missing = result.isna() & ETFORBResearchMonitor._legacy_outcome_mask(rows)
        if not missing.any():
            return result
        if "stop_hit" in rows.columns:
            stopped = rows["stop_hit"].map(ETFORBResearchMonitor._as_bool)
            result.loc[missing & stopped] = -1.0
            missing = result.isna()
        if "full_day_result_R" in rows.columns:
            result.loc[missing] = pd.to_numeric(
                rows.loc[missing, "full_day_result_R"], errors="coerce"
            )
        return result

    @staticmethod
    def _legacy_outcome_mask(rows: pd.DataFrame) -> pd.Series:
        """Identify rows written before explicit theoretical-exit fields."""
        if "trade_exit_reason" not in rows.columns:
            return pd.Series(True, index=rows.index, dtype="bool")
        reasons = rows["trade_exit_reason"]
        return reasons.isna() | reasons.astype(str).str.strip().eq("")

    def _completed_session_bars(
        self,
        bars: pd.DataFrame,
        now: datetime,
        duration_minutes: int,
    ) -> pd.DataFrame:
        if bars is None or bars.empty:
            return pd.DataFrame()
        prepared = bars.copy()
        prepared["date"] = pd.to_datetime(prepared["date"], errors="coerce")
        if prepared["date"].dt.tz is None:
            prepared["date"] = prepared["date"].dt.tz_localize(EASTERN)
        else:
            prepared["date"] = prepared["date"].dt.tz_convert(EASTERN)
        start = time(9, 30)
        end = time(16, 0)
        complete_at = prepared["date"] + pd.Timedelta(minutes=duration_minutes)
        mask = (
            (prepared["date"].dt.date == now.date())
            & prepared["date"].dt.time.map(lambda value: start <= value < end)
            & (complete_at <= pd.Timestamp(now))
        )
        return prepared[mask].sort_values("date").reset_index(drop=True)

    @staticmethod
    def _diagnostic(
        timestamp: datetime,
        symbol: str,
        window: int,
        result: str,
        reason: str,
        opening_start: datetime | None,
        opening_end: datetime | None,
        *,
        opening_high: float | None = None,
        opening_low: float | None = None,
        candidate_time: Any = None,
    ) -> dict[str, Any]:
        candidate_text = (
            pd.Timestamp(candidate_time).isoformat()
            if candidate_time is not None
            else ""
        )
        diagnostic_id = "|".join(
            (
                timestamp.isoformat(),
                symbol,
                str(window),
                result,
                candidate_text,
                reason,
            )
        )
        return {
            "diagnostic_id": diagnostic_id,
            "timestamp": timestamp.isoformat(),
            "symbol": symbol,
            "mode": "RESEARCH_ONLY",
            "orb_window_minutes": window,
            "result": result,
            "rejection_reason": reason,
            "opening_range_start": opening_start.isoformat() if opening_start else None,
            "opening_range_end": opening_end.isoformat() if opening_end else None,
            "opening_range_high": opening_high,
            "opening_range_low": opening_low,
            "candidate_breakout_time": candidate_text or None,
            "broker_order_allowed": False,
        }

    @staticmethod
    def _stop_for_model(signal: dict[str, Any], model: str) -> float | None:
        columns = {
            "MIDPOINT": "stop_midpoint",
            "OPPOSITE_SIDE": "stop_opposite_side",
            "1_5_ATR": "stop_1_5_atr",
            "2_0_ATR": "stop_2_0_atr",
        }
        return ETFORBResearchMonitor._number(signal.get(columns[model]))

    @staticmethod
    def _bar_excursions(
        bar: pd.Series,
        entry: float,
        direction: str,
    ) -> tuple[float, float]:
        """Return favorable and adverse point magnitudes for one OHLC bar."""
        if direction == "LONG":
            favorable = float(bar["high"]) - entry
            adverse = entry - float(bar["low"])
        else:
            favorable = entry - float(bar["low"])
            adverse = float(bar["high"]) - entry
        return max(0.0, favorable), max(0.0, adverse)

    @staticmethod
    def _stop_touched(
        bar: pd.Series,
        stop: float | None,
        direction: str,
    ) -> bool:
        """Check a model-specific stop against a completed two-minute bar."""
        if stop is None:
            return False
        if direction == "LONG":
            return float(bar["low"]) <= stop
        return float(bar["high"]) >= stop

    @staticmethod
    def _target_touched(
        bar: pd.Series,
        target: float | None,
        direction: str,
    ) -> bool:
        """Check a research milestone without assuming intrabar ordering."""
        if target is None:
            return False
        if direction == "LONG":
            return float(bar["high"]) >= target
        return float(bar["low"]) <= target

    @staticmethod
    def _classify_result(result_r: float | None) -> str:
        """Classify the official exit-truncated R result."""
        if result_r is None or pd.isna(result_r):
            return "UNRESOLVED"
        if result_r > 1e-12:
            return "WIN"
        if result_r < -1e-12:
            return "LOSS"
        return "BREAKEVEN"

    @staticmethod
    def _as_bool(value: Any) -> bool:
        """Normalize bool-like values loaded from historical CSV files."""
        if isinstance(value, bool):
            return value
        if pd.isna(value):
            return False
        return str(value).strip().lower() in {"true", "1", "yes", "hit"}

    @staticmethod
    def _merge_unique(
        path: Path,
        rows: list[dict[str, Any]],
        id_column: str,
        columns: list[str],
    ) -> pd.DataFrame:
        existing = ETFORBResearchMonitor._safe_read(path)
        incoming = pd.DataFrame(rows, columns=columns)
        combined = pd.concat([existing, incoming], ignore_index=True)
        if not combined.empty and id_column in combined:
            combined = combined.drop_duplicates(subset=[id_column], keep="last")
        combined = combined.reindex(columns=columns)
        combined.to_csv(path, index=False)
        return combined

    @staticmethod
    def _safe_read(path: Path) -> pd.DataFrame:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
            return pd.DataFrame()

    @staticmethod
    def _number(value: Any) -> float | None:
        numeric = pd.to_numeric(value, errors="coerce")
        return None if pd.isna(numeric) else float(numeric)

    @staticmethod
    def _minutes_between(start: Any, end: Any) -> float | None:
        if end in (None, ""):
            return None
        start_ts = pd.to_datetime(start, errors="coerce")
        end_ts = pd.to_datetime(end, errors="coerce")
        if pd.isna(start_ts) or pd.isna(end_ts):
            return None
        return (end_ts - start_ts).total_seconds() / 60.0

    @staticmethod
    def _as_et(value: datetime) -> datetime:
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(EASTERN)
        else:
            timestamp = timestamp.tz_convert(EASTERN)
        return timestamp.to_pydatetime()
