"""Track paper outcomes for detected setup signals.

This module is for strategy evaluation only. It reads detected 3-Bar / 4-Bar
Play signals and checks later completed five-minute RTH bars to see whether the
hypothetical target or stop would have been touched first. It does not create
orders, route orders, or connect to live execution.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Mapping

import pandas as pd

from config import dated_output_dir


FINAL_OUTCOMES = {"TARGET_HIT", "STOP_HIT", "AMBIGUOUS"}
OUTCOME_VALUES = FINAL_OUTCOMES | {"UNRESOLVED"}


@dataclass(frozen=True, slots=True)
class SetupOutcome:
    """One daily outcome row for a detected setup signal."""

    signal_id: str
    ticker: str
    direction: str
    setup_type: str
    entry_trigger: float
    stop_price: float
    target_price: float
    risk_per_share: float
    trigger_timestamp: datetime
    detection_time: datetime
    outcome: str
    outcome_timestamp: datetime | None
    outcome_bar_open: float | None
    outcome_bar_high: float | None
    outcome_bar_low: float | None
    outcome_bar_close: float | None
    max_favorable_price: float | None
    max_adverse_price: float | None
    max_favorable_R: float | None
    max_adverse_R: float | None
    final_price_checked: float | None
    final_timestamp_checked: datetime | None
    bars_checked_after_trigger: int
    notes: str

    def as_dict(self) -> dict:
        """Return a stable CSV row with ISO-formatted timestamps."""
        row = asdict(self)
        for timestamp_field in (
            "trigger_timestamp",
            "detection_time",
            "outcome_timestamp",
            "final_timestamp_checked",
        ):
            value = row[timestamp_field]
            row[timestamp_field] = value.isoformat() if value is not None else None
        return row


SETUP_OUTCOME_CSV_COLUMNS = [field.name for field in fields(SetupOutcome)]


@dataclass(frozen=True, slots=True)
class OutcomeSaveResult:
    """Counts and path produced by one daily outcome-ledger update."""

    daily_path: Path
    outcomes_checked: int
    new_outcomes_created: int
    unresolved_outcomes_updated: int
    target_hit_count: int
    stop_hit_count: int
    ambiguous_count: int
    unresolved_count: int
    daily_outcome_count: int
    resolved_signal_ids: tuple[str, ...]


class SetupOutcomeTracker:
    """Evaluate signal outcomes against future completed RTH bars."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        """Create an outcome tracker with injectable logging for tests."""
        self.logger = logger or logging.getLogger(__name__)

    def update_daily_outcomes(
        self,
        *,
        signal_daily_path: Path,
        session_bars_by_ticker: Mapping[str, pd.DataFrame],
        detection_time: datetime,
        output_dir: Path,
    ) -> OutcomeSaveResult:
        """Create or update the one-row-per-signal daily outcome file.

        Final outcomes are never changed. ``UNRESOLVED`` rows are rechecked on
        later monitor runs so a signal can become ``TARGET_HIT``, ``STOP_HIT``,
        or ``AMBIGUOUS`` before the noon monitoring window ends.
        """
        output_dir = dated_output_dir(output_dir, detection_time)
        output_dir.mkdir(parents=True, exist_ok=True)
        daily_path = output_dir / (
            f"setup_outcomes_{detection_time.strftime('%Y%m%d')}_all.csv"
        )

        signals_dataframe = self._read_signal_csv(signal_daily_path)
        existing_dataframe = self._read_outcome_csv(daily_path)
        existing_by_signal_id = {
            str(row.signal_id): row._asdict()
            for row in existing_dataframe.itertuples(index=False)
            if pd.notna(row.signal_id) and str(row.signal_id).strip()
        }

        checked_count = 0
        new_count = 0
        unresolved_update_count = 0
        changed_signal_ids: set[str] = set()
        resolved_signal_ids: set[str] = set()
        updated_rows_by_signal_id = dict(existing_by_signal_id)

        for signal_row in signals_dataframe.itertuples(index=False):
            signal_dict = signal_row._asdict()
            signal_id = str(signal_dict.get("signal_id", "")).strip()
            if not signal_id:
                continue

            existing_row = existing_by_signal_id.get(signal_id)
            existing_outcome = str(
                (existing_row or {}).get("outcome", "")
            ).strip().upper()
            if existing_outcome in FINAL_OUTCOMES:
                continue

            ticker = str(signal_dict.get("ticker", "")).strip().upper()
            session_bars = session_bars_by_ticker.get(ticker, pd.DataFrame())
            outcome = self.evaluate_signal(signal_dict, session_bars, detection_time)
            outcome_row = outcome.as_dict()
            checked_count += 1
            if outcome.outcome in FINAL_OUTCOMES:
                resolved_signal_ids.add(signal_id)

            if existing_row is None:
                new_count += 1
                changed_signal_ids.add(signal_id)
            elif existing_outcome == "UNRESOLVED" and self._rows_differ(
                existing_row,
                outcome_row,
            ):
                unresolved_update_count += 1
                changed_signal_ids.add(signal_id)

            updated_rows_by_signal_id[signal_id] = outcome_row

        updated_dataframe = pd.DataFrame(
            updated_rows_by_signal_id.values(),
            columns=SETUP_OUTCOME_CSV_COLUMNS,
        )
        if not updated_dataframe.empty:
            updated_dataframe = updated_dataframe.drop_duplicates(
                subset=["signal_id"],
                keep="last",
            )
        updated_dataframe = updated_dataframe.reindex(columns=SETUP_OUTCOME_CSV_COLUMNS)
        updated_dataframe.to_csv(daily_path, index=False)

        outcome_counts = self._outcome_counts(updated_dataframe)
        self.logger.info(
            "Checked %s setup outcomes; created %s new rows and updated %s "
            "unresolved rows in %s.",
            checked_count,
            new_count,
            unresolved_update_count,
            daily_path,
        )
        if changed_signal_ids:
            self.logger.debug(
                "Outcome rows changed for signal IDs: %s",
                ", ".join(sorted(changed_signal_ids)),
            )

        return OutcomeSaveResult(
            daily_path=daily_path,
            outcomes_checked=checked_count,
            new_outcomes_created=new_count,
            unresolved_outcomes_updated=unresolved_update_count,
            target_hit_count=outcome_counts["TARGET_HIT"],
            stop_hit_count=outcome_counts["STOP_HIT"],
            ambiguous_count=outcome_counts["AMBIGUOUS"],
            unresolved_count=outcome_counts["UNRESOLVED"],
            daily_outcome_count=len(updated_dataframe),
            resolved_signal_ids=tuple(sorted(resolved_signal_ids)),
        )

    def unresolved_signal_tickers(
        self,
        *,
        signal_daily_path: Path,
        outcome_daily_path: Path,
    ) -> list[str]:
        """Return only symbols whose existing signals still need outcome bars."""
        signals = self._read_signal_csv(signal_daily_path)
        if signals.empty:
            return []
        outcomes = self._read_outcome_csv(outcome_daily_path)
        final_signal_ids = {
            str(row.signal_id).strip()
            for row in outcomes.itertuples(index=False)
            if str(getattr(row, "outcome", "")).strip().upper() in FINAL_OUTCOMES
        }
        tickers: list[str] = []
        seen: set[str] = set()
        for row in signals.itertuples(index=False):
            signal_id = str(getattr(row, "signal_id", "") or "").strip()
            ticker = str(getattr(row, "ticker", "") or "").strip().upper()
            if not signal_id or not ticker or signal_id in final_signal_ids or ticker in seen:
                continue
            seen.add(ticker)
            tickers.append(ticker)
        return tickers

    def evaluate_signal(
        self,
        signal_row: Mapping[str, object],
        session_bars: pd.DataFrame,
        detection_time: datetime,
    ) -> SetupOutcome:
        """Evaluate one signal against bars strictly after its trigger bar."""
        ticker = str(signal_row.get("ticker", "")).strip().upper()
        direction = str(signal_row.get("direction", "")).strip().upper()
        setup_type = str(signal_row.get("setup_type", "")).strip().upper()
        signal_id = str(signal_row.get("signal_id", "")).strip()

        trigger_timestamp = self._as_datetime(signal_row.get("trigger_timestamp"))
        signal_detection_time = self._as_datetime(
            signal_row.get("detection_time"),
            fallback=detection_time,
        )
        entry_trigger = self._as_float(signal_row.get("entry_trigger"))
        stop_price = self._as_float(signal_row.get("stop_price"))
        target_price = self._as_float(signal_row.get("target_price"))
        risk_per_share = self._as_float(signal_row.get("risk_per_share"))

        invalid_notes = self._invalid_signal_notes(
            direction=direction,
            trigger_timestamp=trigger_timestamp,
            entry_trigger=entry_trigger,
            stop_price=stop_price,
            target_price=target_price,
            risk_per_share=risk_per_share,
        )
        if invalid_notes:
            return self._empty_outcome(
                signal_id=signal_id,
                ticker=ticker,
                direction=direction,
                setup_type=setup_type,
                entry_trigger=entry_trigger,
                stop_price=stop_price,
                target_price=target_price,
                risk_per_share=risk_per_share,
                trigger_timestamp=trigger_timestamp or detection_time,
                detection_time=signal_detection_time,
                notes="; ".join(invalid_notes),
            )

        assert trigger_timestamp is not None
        assert entry_trigger is not None
        assert stop_price is not None
        assert target_price is not None
        assert risk_per_share is not None

        bars_after_trigger = self._bars_after_trigger(
            session_bars,
            trigger_timestamp,
            detection_time,
        )
        if bars_after_trigger.empty:
            return self._empty_outcome(
                signal_id=signal_id,
                ticker=ticker,
                direction=direction,
                setup_type=setup_type,
                entry_trigger=entry_trigger,
                stop_price=stop_price,
                target_price=target_price,
                risk_per_share=risk_per_share,
                trigger_timestamp=trigger_timestamp,
                detection_time=signal_detection_time,
                notes="No completed RTH bars after trigger timestamp yet.",
            )

        outcome = "UNRESOLVED"
        outcome_bar: pd.Series | None = None
        outcome_bar_index: int | None = None
        notes = "Target and stop not touched during checked bars."

        for bar_index, (_, bar) in enumerate(bars_after_trigger.iterrows()):
            target_hit, stop_hit = self._bar_touches_outcome(
                direction=direction,
                bar=bar,
                target_price=target_price,
                stop_price=stop_price,
            )
            if target_hit and stop_hit:
                outcome = "AMBIGUOUS"
                outcome_bar = bar
                outcome_bar_index = bar_index
                notes = "Target and stop touched in the same 5-minute bar."
                break
            if target_hit:
                outcome = "TARGET_HIT"
                outcome_bar = bar
                outcome_bar_index = bar_index
                notes = "Target touched before stop in checked bars."
                break
            if stop_hit:
                outcome = "STOP_HIT"
                outcome_bar = bar
                outcome_bar_index = bar_index
                notes = "Stop touched before target in checked bars."
                break

        evaluated_bars = (
            bars_after_trigger
            if outcome_bar_index is None
            else bars_after_trigger.iloc[: outcome_bar_index + 1]
        )
        favorable_metrics = self._favorable_adverse_metrics(
            direction=direction,
            entry_trigger=entry_trigger,
            risk_per_share=risk_per_share,
            bars_after_trigger=evaluated_bars,
        )
        final_bar = evaluated_bars.iloc[-1]

        return SetupOutcome(
            signal_id=signal_id,
            ticker=ticker,
            direction=direction,
            setup_type=setup_type,
            entry_trigger=entry_trigger,
            stop_price=stop_price,
            target_price=target_price,
            risk_per_share=risk_per_share,
            trigger_timestamp=trigger_timestamp,
            detection_time=signal_detection_time,
            outcome=outcome,
            outcome_timestamp=(
                self._as_datetime(outcome_bar["date"]) if outcome_bar is not None else None
            ),
            outcome_bar_open=(
                float(outcome_bar["open"]) if outcome_bar is not None else None
            ),
            outcome_bar_high=(
                float(outcome_bar["high"]) if outcome_bar is not None else None
            ),
            outcome_bar_low=(
                float(outcome_bar["low"]) if outcome_bar is not None else None
            ),
            outcome_bar_close=(
                float(outcome_bar["close"]) if outcome_bar is not None else None
            ),
            max_favorable_price=favorable_metrics["max_favorable_price"],
            max_adverse_price=favorable_metrics["max_adverse_price"],
            max_favorable_R=favorable_metrics["max_favorable_R"],
            max_adverse_R=favorable_metrics["max_adverse_R"],
            final_price_checked=float(final_bar["close"]),
            final_timestamp_checked=self._as_datetime(final_bar["date"]),
            bars_checked_after_trigger=len(evaluated_bars),
            notes=notes,
        )

    @staticmethod
    def _bar_touches_outcome(
        *,
        direction: str,
        bar: pd.Series,
        target_price: float,
        stop_price: float,
    ) -> tuple[bool, bool]:
        """Return target/stop touches for one completed five-minute candle."""
        if direction == "LONG":
            return float(bar["high"]) >= target_price, float(bar["low"]) <= stop_price
        if direction == "SHORT":
            return float(bar["low"]) <= target_price, float(bar["high"]) >= stop_price
        return False, False

    @staticmethod
    def _favorable_adverse_metrics(
        *,
        direction: str,
        entry_trigger: float,
        risk_per_share: float,
        bars_after_trigger: pd.DataFrame,
    ) -> dict[str, float | None]:
        """Calculate maximum favorable and adverse movement in price and R."""
        if bars_after_trigger.empty or risk_per_share <= 0:
            return {
                "max_favorable_price": None,
                "max_adverse_price": None,
                "max_favorable_R": None,
                "max_adverse_R": None,
            }

        if direction == "LONG":
            max_favorable_price = float(bars_after_trigger["high"].max())
            max_adverse_price = float(bars_after_trigger["low"].min())
            max_favorable_r = max(
                0.0,
                (max_favorable_price - entry_trigger) / risk_per_share,
            )
            max_adverse_r = max(
                0.0,
                (entry_trigger - max_adverse_price) / risk_per_share,
            )
        elif direction == "SHORT":
            max_favorable_price = float(bars_after_trigger["low"].min())
            max_adverse_price = float(bars_after_trigger["high"].max())
            max_favorable_r = max(
                0.0,
                (entry_trigger - max_favorable_price) / risk_per_share,
            )
            max_adverse_r = max(
                0.0,
                (max_adverse_price - entry_trigger) / risk_per_share,
            )
        else:
            return {
                "max_favorable_price": None,
                "max_adverse_price": None,
                "max_favorable_R": None,
                "max_adverse_R": None,
            }

        return {
            "max_favorable_price": max_favorable_price,
            "max_adverse_price": max_adverse_price,
            "max_favorable_R": max_favorable_r,
            "max_adverse_R": max_adverse_r,
        }

    @staticmethod
    def _bars_after_trigger(
        session_bars: pd.DataFrame,
        trigger_timestamp: datetime,
        detection_time: datetime,
    ) -> pd.DataFrame:
        """Keep current-day RTH bars strictly after the signal trigger bar."""
        columns = ["date", "open", "high", "low", "close", "volume"]
        if session_bars is None or session_bars.empty:
            return pd.DataFrame(columns=columns)

        required_columns = set(columns)
        if not required_columns.issubset(session_bars.columns):
            return pd.DataFrame(columns=columns)

        bars = session_bars.copy()
        bars["date"] = pd.to_datetime(bars["date"], errors="coerce")
        for column in ("open", "high", "low", "close", "volume"):
            bars[column] = pd.to_numeric(bars[column], errors="coerce")
        bars = bars.dropna(subset=columns).sort_values("date").reset_index(drop=True)
        if bars.empty:
            return bars

        trigger = pd.Timestamp(trigger_timestamp)
        if trigger.tzinfo is None and bars["date"].dt.tz is not None:
            trigger = trigger.tz_localize(bars["date"].dt.tz)
        elif trigger.tzinfo is not None and bars["date"].dt.tz is not None:
            trigger = trigger.tz_convert(bars["date"].dt.tz)
        elif trigger.tzinfo is not None and bars["date"].dt.tz is None:
            trigger = trigger.tz_localize(None)

        detection_date = pd.Timestamp(detection_time).date()
        return bars[
            (bars["date"].dt.date == detection_date)
            & (bars["date"] > trigger)
        ].copy().reset_index(drop=True)

    @staticmethod
    def _invalid_signal_notes(
        *,
        direction: str,
        trigger_timestamp: datetime | None,
        entry_trigger: float | None,
        stop_price: float | None,
        target_price: float | None,
        risk_per_share: float | None,
    ) -> list[str]:
        """Describe missing or invalid fields that prevent outcome evaluation."""
        notes: list[str] = []
        if direction not in {"LONG", "SHORT"}:
            notes.append("Invalid signal direction; cannot evaluate outcome.")
        if trigger_timestamp is None:
            notes.append("Missing trigger timestamp; cannot evaluate outcome.")
        for field_name, value in (
            ("entry trigger", entry_trigger),
            ("stop price", stop_price),
            ("target price", target_price),
            ("risk per share", risk_per_share),
        ):
            if value is None or value <= 0:
                notes.append(f"Invalid {field_name}; cannot evaluate outcome.")
        return notes

    def _empty_outcome(
        self,
        *,
        signal_id: str,
        ticker: str,
        direction: str,
        setup_type: str,
        entry_trigger: float | None,
        stop_price: float | None,
        target_price: float | None,
        risk_per_share: float | None,
        trigger_timestamp: datetime,
        detection_time: datetime,
        notes: str,
    ) -> SetupOutcome:
        """Build an unresolved row when no valid future bar can be checked."""
        return SetupOutcome(
            signal_id=signal_id,
            ticker=ticker,
            direction=direction,
            setup_type=setup_type,
            entry_trigger=float(entry_trigger or 0.0),
            stop_price=float(stop_price or 0.0),
            target_price=float(target_price or 0.0),
            risk_per_share=float(risk_per_share or 0.0),
            trigger_timestamp=trigger_timestamp,
            detection_time=detection_time,
            outcome="UNRESOLVED",
            outcome_timestamp=None,
            outcome_bar_open=None,
            outcome_bar_high=None,
            outcome_bar_low=None,
            outcome_bar_close=None,
            max_favorable_price=None,
            max_adverse_price=None,
            max_favorable_R=None,
            max_adverse_R=None,
            final_price_checked=None,
            final_timestamp_checked=None,
            bars_checked_after_trigger=0,
            notes=notes,
        )

    @staticmethod
    def _read_signal_csv(csv_path: Path) -> pd.DataFrame:
        """Load today's unique setup signals, returning an empty frame if absent."""
        if not csv_path.exists():
            return pd.DataFrame()
        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

        if "signal_id" not in dataframe.columns:
            raise ValueError(f"Signal CSV is missing signal_id: {csv_path}")
        return dataframe.dropna(subset=["signal_id"])

    @staticmethod
    def _read_outcome_csv(csv_path: Path) -> pd.DataFrame:
        """Load the existing outcome ledger with stable columns."""
        if not csv_path.exists():
            return pd.DataFrame(columns=SETUP_OUTCOME_CSV_COLUMNS)
        try:
            dataframe = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=SETUP_OUTCOME_CSV_COLUMNS)

        if "signal_id" not in dataframe.columns:
            raise ValueError(f"Outcome CSV is missing signal_id: {csv_path}")
        return dataframe.reindex(columns=SETUP_OUTCOME_CSV_COLUMNS)

    @staticmethod
    def _outcome_counts(dataframe: pd.DataFrame) -> dict[str, int]:
        """Count each outcome state in the daily ledger."""
        if dataframe.empty or "outcome" not in dataframe.columns:
            return {outcome: 0 for outcome in OUTCOME_VALUES}
        counts = dataframe["outcome"].fillna("").astype(str).str.upper().value_counts()
        return {outcome: int(counts.get(outcome, 0)) for outcome in OUTCOME_VALUES}

    @staticmethod
    def _rows_differ(existing_row: Mapping[str, object], new_row: Mapping[str, object]) -> bool:
        """Return True when a rechecked unresolved row changed materially."""
        for column in SETUP_OUTCOME_CSV_COLUMNS:
            existing_value = existing_row.get(column)
            new_value = new_row.get(column)
            if pd.isna(existing_value) and pd.isna(new_value):
                continue
            if str(existing_value) != str(new_value):
                return True
        return False

    @staticmethod
    def _as_float(value: object) -> float | None:
        """Convert a CSV value into a float, preserving missing values."""
        numeric_value = pd.to_numeric(value, errors="coerce")
        if pd.isna(numeric_value):
            return None
        return float(numeric_value)

    @staticmethod
    def _as_datetime(
        value: object,
        *,
        fallback: datetime | None = None,
    ) -> datetime | None:
        """Convert a CSV timestamp into ``datetime`` with safe fallback."""
        if value is None or pd.isna(value) or str(value).strip() == "":
            return fallback
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            return fallback
        return timestamp.to_pydatetime()
