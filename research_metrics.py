"""Pure descriptive statistics used only by offline research."""
from __future__ import annotations

from collections import defaultdict
from math import sqrt
from random import Random
from statistics import mean, median, stdev

from research_quotes import finite

THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00)


def ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator is not None and denominator > 0 else None


def displacement(direction, theoretical, observed, stop):
    theoretical, observed, stop = map(finite, (theoretical, observed, stop))
    distance = abs(theoretical - stop) if theoretical is not None and stop is not None else None
    points = ((observed - theoretical) * (1 if direction == "LONG" else -1)
              if direction in {"LONG", "SHORT"} and theoretical is not None and observed is not None else None)
    return distance, points, ratio(points, distance)


def measure(values):
    """Summarize ordered, resolved results; missing R is never breakeven."""
    source = list(values)
    valid = [value for item in source if (value := finite(item)) is not None]
    wins = [value for value in valid if value > 0]
    losses = [value for value in valid if value < 0]
    equity = peak = drawdown = 0.0
    win_run = loss_run = max_wins = max_losses = duration = max_duration = 0
    for value in valid:
        equity += value
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
        duration = duration + 1 if equity < peak else 0
        max_duration = max(max_duration, duration)
        win_run = win_run + 1 if value > 0 else 0
        loss_run = loss_run + 1 if value < 0 else 0
        max_wins, max_losses = max(max_wins, win_run), max(max_losses, loss_run)
    n = len(valid)
    wilson_low = wilson_high = None
    if n:
        p, z = len(wins) / n, 1.96
        center = (p + z*z/(2*n)) / (1 + z*z/n)
        width = z * sqrt((p*(1-p) + z*z/(4*n))/n) / (1 + z*z/n)
        wilson_low, wilson_high = max(0, center-width), min(1, center+width)
    return {
        "trades": len(source), "resolved": n, "unresolved_or_noncomparable": len(source)-n,
        "wins": len(wins), "losses": len(losses), "breakevens": n-len(wins)-len(losses),
        "win_rate": ratio(len(wins), n), "loss_rate": ratio(len(losses), n),
        "breakeven_rate": ratio(n-len(wins)-len(losses), n),
        "gross_winning_r": sum(wins) if n else None, "gross_losing_r": -sum(losses) if n else None,
        "total_r": sum(valid) if n else None, "average_r": mean(valid) if n else None,
        "median_r": median(valid) if n else None, "stdev_r": stdev(valid) if n > 1 else None,
        "average_winner_r": mean(wins) if wins else None, "average_loser_r": mean(losses) if losses else None,
        "best_r": max(valid) if n else None, "worst_r": min(valid) if n else None,
        "payoff_ratio": ratio(mean(wins), -mean(losses)) if wins and losses else None,
        "profit_factor": ratio(sum(wins), -sum(losses)),
        "profit_factor_status": "DEFINED" if losses else "NO_LOSSES" if n else "NO_SAMPLE",
        "max_drawdown_r": drawdown if n else None, "drawdown_duration_trades": max_duration if n else None,
        "max_consecutive_wins": max_wins, "max_consecutive_losses": max_losses,
        "win_rate_wilson_low": wilson_low, "win_rate_wilson_high": wilson_high,
        "small_sample": n < 30,
        **{f"last_{k}_average_r": mean(valid[-k:]) if n >= k else None for k in (10, 20, 50)},
    }


def bootstrap(rows, seed, draws):
    """Resample whole sessions with replacement, preserving trade order within each."""
    sessions = defaultdict(list)
    for row in rows:
        value = finite(row.get("r"))
        if value is not None:
            sessions[row["date"]].append(value)
    blocks = list(sessions.values())
    if len(blocks) < 5 or draws < 20:
        return {}
    rng = Random(seed)
    estimates, drawdowns = [], []
    for _ in range(draws):
        values = [v for group in rng.choices(blocks, k=len(blocks)) for v in group]
        estimates.append(mean(values))
        equity = peak = dd = 0.0
        for value in values:
            equity += value
            peak = max(peak, equity)
            dd = max(dd, peak - equity)
        drawdowns.append(dd)
    def interval(values):
        values.sort()
        return values[int(.025 * (draws-1))], values[int(.975 * (draws-1))]
    lo, hi = interval(estimates)
    dd_lo, dd_hi = interval(drawdowns)
    return dict(bootstrap_sessions=len(blocks), expectancy_low=lo, expectancy_high=hi,
                drawdown_low=dd_lo, drawdown_high=dd_hi)


def thresholds(rows, evidence, field):
    """Observed subset comparisons, not path-dependent replays."""
    if evidence == "RETROSPECTIVE_FILL_DISPLACEMENT_ANALYSIS":
        candidates = [row for row in rows if row.get("observed_execution") or row.get("actual_entry") is not None]
    else:
        candidates = rows
    usable = [row for row in candidates if finite(row.get(field)) is not None]
    baseline_r = measure(row["r"] for row in usable)["total_r"]
    variants = [("BASELINE", None)] + [(mode, limit) for mode in ("ADVERSE", "ABSOLUTE") for limit in THRESHOLDS]
    for mode, limit in variants:
        keep, reject = [], []
        for row in usable:
            value = row[field]
            passes = limit is None or (abs(value) if mode == "ABSOLUTE" else value) <= limit + 1e-12
            (keep if passes else reject).append(row)
        stats = measure(row["r"] for row in keep)
        excluded = measure(row["r"] for row in reject)
        pnl = [row["pnl"] for row in keep if row.get("pnl") is not None]
        yield dict(
            evidence=evidence, analysis_type="HISTORICAL_SUBSET_NOT_REPLAY",
            mode=mode, max_displacement_r=limit, total_candidates=len(candidates),
            usable_displacement=len(usable), missing_displacement=len(candidates)-len(usable),
            retained=len(keep), excluded=len(reject), retained_fraction=ratio(len(keep), len(usable)),
            excluded_wins=excluded["wins"], excluded_losses=excluded["losses"],
            observed_actual_pnl=sum(pnl) if pnl else None,
            baseline_comparable_r=baseline_r,
            difference_vs_baseline_r=(stats["total_r"] or 0)-baseline_r if baseline_r is not None else None,
            **stats,
        )
