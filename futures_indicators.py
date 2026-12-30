"""Shared futures indicators and trailing-stop calculations.

Keeping the ATR formula here ensures ORB detection, official paper management,
and runner research all use the same true-range calculation.
"""

from __future__ import annotations

import pandas as pd


def add_average_true_range(
    bars: pd.DataFrame,
    period: int,
    *,
    column_name: str = "atr",
) -> pd.DataFrame:
    """Return a copy with the project's rolling true-range ATR column."""
    dataframe = bars.copy()
    required = {"high", "low", "close"}
    if dataframe.empty or not required.issubset(dataframe.columns):
        dataframe[column_name] = pd.NA
        return dataframe

    candle_range = dataframe["high"] - dataframe["low"]
    previous_close = dataframe["close"].shift(1)
    true_range = pd.concat(
        (
            candle_range,
            (dataframe["high"] - previous_close).abs(),
            (dataframe["low"] - previous_close).abs(),
        ),
        axis=1,
    ).max(axis=1)
    normalized_period = max(2, int(period))
    dataframe[column_name] = true_range.rolling(
        normalized_period,
        min_periods=3,
    ).mean()
    dataframe[column_name] = dataframe[column_name].fillna(
        candle_range.rolling(normalized_period, min_periods=1).mean()
    )
    return dataframe


def ratchet_atr_trailing_stop(
    *,
    direction: str,
    previous_stop: float,
    minimum_protection_stop: float,
    completed_bar_close: float,
    atr: float,
    atr_multiplier: float,
) -> tuple[float, float]:
    """Return the ATR candidate and a stop that can only tighten."""
    normalized_direction = str(direction).strip().upper()
    if normalized_direction == "LONG":
        candidate = completed_bar_close - atr * atr_multiplier
        return candidate, max(previous_stop, minimum_protection_stop, candidate)
    if normalized_direction == "SHORT":
        candidate = completed_bar_close + atr * atr_multiplier
        return candidate, min(previous_stop, minimum_protection_stop, candidate)
    raise ValueError(f"Unsupported runner direction: {direction!r}")
