"""
Secular (long-horizon geometric) trend engine.

WHAT THIS IS
------------
A trailing log-linear regression of log(price) on time. On a logarithmic axis
a straight line is a constant compound growth rate, so the fitted line is the
price path the security has been compounding along over the lookback, and the
deviation from it says how far the security has broken away from its own
long-run growth trend.

This is the method used in the published chart analysis of @stockdatamarket
("Data Driven Stocks"), which drew a rising secular floor through long-cycle
lows, a parallel ceiling through the secular high, and asked whether price had
closed below the floor. Their version is hand-drawn through manually picked
pivots over 27 years; this version is the deterministic, reproducible
equivalent -- a regression over a fixed trailing window -- so it can be
computed for every security in the universe rather than eyeballed on one
chart.

WHAT IT IS NOT
--------------
This is NOT a replacement for the market trend taxonomy in
`src/engine/trend_type.py`. That taxonomy is computed once on the country
benchmark and fanned out; it is the market's regime. The secular trend is
computed per security, so it answers a different question: "is THIS name
broken relative to its own long-run compound growth path?" A market can be in
a Bull regime while individual names sit far below their secular trend, and
that is exactly the case the secular measure catches.

WHY THE THRESHOLD IS -10%
---------------------------
Measured on the platform's own panel (161 securities, 167,822 sessions,
2022-10-12 .. 2026-12-09, date-clustered bootstrap). The deviation is
continuous; the break flag is a published convenience threshold on top of it.

At -10% below the 500-session secular line, measured against the securities
that carry the same market trend label:

    label          US diff          CA diff
    Bull           +17.4pp          +18.4pp
    Overextended   +18.6pp          +41.3pp
    Pullback       +11.7pp           +9.4pp
    Bear            +4.9pp           +9.5pp

(each significant at 95% under a date-clustered bootstrap). The same sign in
both countries. Full method, controls, year stability and the threshold sweep:
`docs/secular_trend_validation.md`.

WHAT DID NOT SURVIVE
--------------------
Two things from the same source video were measured and rejected, and are
recorded here so they are not re-proposed:

  * The 50/200 death cross as an additional risk signal: -0.34pp difference
    in 20-day crash probability, 95% CI [-1.29, +0.61]. It measures nothing on
    this panel, and its only significant conditional cell runs the wrong way
    for a risk signal (it looks SAFER in a Bull market).
  * The secular break as a MARKET-level label (computed on the benchmark and
    fanned out): on the benchmark's own forward risk the relationship does not
    hold. SPY at -10% is not significant (CI includes zero) and XIU at -5% runs
    significantly BACKWARDS (-8.70pp). It is a per-security measure only.

Full method: `scripts/validate_chart_methods.py`.
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Lookback for the secular regression. 500 sessions is about two trading years.
# The measured difference between 250/500/750 is small (+8.5pp / +8.7pp / +9.6pp
# unconditional crash separation at the -10% threshold), so the choice is not
# load-bearing; 500 is used because it is the middle of the tested range and
# every security in the universe has at least that much history.
SECULAR_WINDOW = 500

# Deviation below the secular line at which the break flag is set. Measured
# threshold -- see the module docstring and the validation document.
SECULAR_BREAK_DEVIATION_PCT = -10.0

# Sessions per year, for annualising the fitted compound growth rate.
SESSIONS_PER_YEAR = 252


def fit_log_trend(values: Sequence[float], window: int = SECULAR_WINDOW) -> Optional[Dict[str, float]]:
    """
    Fit a trailing log-linear trend to a price series.

    Returns {"line", "deviation_pct", "compound_growth_pct", "slope"} for the
    last observation, or None when there is not enough history.

    The fit is OLS of log(price) on the session index over the trailing
    `window` observations ending at the last bar.
    """
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n < window:
        return None

    window_px = arr[-window:]
    # log of a non-positive price is undefined.
    if not np.all(np.isfinite(window_px)) or np.nanmin(window_px) <= 0:
        return None

    y = np.log(window_px)
    x = np.arange(window, dtype=float)
    xbar = (window - 1) / 2.0
    denom = float(((x - xbar) ** 2).sum())
    if denom <= 0:
        return None
    slope = float(((x - xbar) * (y - y.mean())).sum() / denom)
    ybar = float(y.mean())

    # yhat(t) = exp(intercept + slope*t) with intercept = ybar - slope*xbar,
    # so yhat(t) = exp(ybar + slope*(t - xbar)) and t - xbar == (window-1)/2.
    line = float(np.exp(ybar + slope * xbar))
    compound_growth_pct = float((np.exp(slope * SESSIONS_PER_YEAR) - 1.0) * 100.0)
    last = float(arr[-1])
    deviation_pct = (last / line - 1.0) * 100.0 if line > 0 else float("nan")

    return {
        "line": line,
        "deviation_pct": deviation_pct,
        "compound_growth_pct": compound_growth_pct,
        "slope": slope,
    }


def secular_trend_series(
    values: Sequence[float],
    window: int = SECULAR_WINDOW,
) -> Dict[str, np.ndarray]:
    """
    Vectorised trailing log-linear trend for every bar in the series.

    Returns arrays of the same length as `values`:
      line              -- fitted secular price level
      deviation_pct     -- (price / line - 1) * 100
      compound_growth_pct -- annualised compound growth of the fitted line
    Bars without enough history carry NaN.

    The OLS slope numerator and denominator come from cumulative sums, so the
    whole series costs one pass rather than one regression per bar. The result
    is identical to fitting each trailing window independently.
    """
    arr = np.asarray(values, dtype=float)
    n = arr.size
    line = np.full(n, np.nan)
    dev = np.full(n, np.nan)
    growth = np.full(n, np.nan)
    if n < window:
        return {"line": line, "deviation_pct": dev, "compound_growth_pct": growth}

    # log of a non-positive price is undefined; mark those windows invalid.
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(arr)

    cy = np.concatenate(([0.0], np.cumsum(y)))
    x = np.arange(n, dtype=float)
    cxy = np.concatenate(([0.0], np.cumsum(x * y)))

    t = np.arange(n)
    idx = t + 1

    # Only bars with a FULL trailing window may be fitted. Without this mask,
    # idx - window goes negative for the early bars and numpy's negative
    # indexing silently wraps to the END of the array, producing a plausible-
    # looking but meaningless fit for every bar before the window fills.
    first = window - 1
    sum_y = np.full(n, np.nan)
    sum_xy_global = np.full(n, np.nan)
    sum_y[first:] = cy[idx[first:]] - cy[idx[first:] - window]
    sum_xy_global[first:] = cxy[idx[first:]] - cxy[idx[first:] - window]

    # The regression's x axis must be the WINDOW-LOCAL index (0..window-1),
    # not the global bar index. Global index g maps to local j = g - (t-window+1),
    # so sum(j*y) = sum(g*y) - (t-window+1)*sum(y).
    local_offset = t - first
    sum_xy = sum_xy_global - local_offset * sum_y

    xbar = (window - 1) / 2.0
    denom = float(window * (window ** 2 - 1) / 12.0)
    if denom <= 0:
        return {"line": line, "deviation_pct": dev, "compound_growth_pct": growth}

    slope = (sum_xy - xbar * sum_y) / denom
    ybar = sum_y / window

    with np.errstate(over="ignore", invalid="ignore"):
        fitted = np.exp(ybar + slope * xbar)
        g = (np.exp(slope * SESSIONS_PER_YEAR) - 1.0) * 100.0

    valid = np.isfinite(fitted) & (fitted > 0) & np.isfinite(arr)
    valid[:first] = False
    line[valid] = fitted[valid]
    growth[valid] = g[valid]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (arr / fitted - 1.0) * 100.0
    dev[valid] = d[valid]
    return {"line": line, "deviation_pct": dev, "compound_growth_pct": growth}


def describe_state(deviation_pct: float, break_threshold_pct: float = SECULAR_BREAK_DEVIATION_PCT) -> str:
    """
    A plain-language description of where price sits against the secular line.

    The wording states the measured fact and the direction, and never implies
    that the deviation predicts what happens next.
    """
    if not np.isfinite(deviation_pct):
        return "Secular trend not computable from available history"
    if deviation_pct <= break_threshold_pct:
        return (
            "Price %.1f%% below its %d-session secular growth trend "
            "(long-horizon trend broken)" % (abs(deviation_pct), SECULAR_WINDOW)
        )
    if deviation_pct >= 0:
        return (
            "Price %.1f%% above its %d-session secular growth trend"
            % (deviation_pct, SECULAR_WINDOW)
        )
    return (
        "Price %.1f%% below its %d-session secular growth trend "
        "(long-horizon trend intact)" % (abs(deviation_pct), SECULAR_WINDOW)
    )


def compute_secular_trend(
    values: Sequence[float],
    window: int = SECULAR_WINDOW,
    break_threshold_pct: float = SECULAR_BREAK_DEVIATION_PCT,
) -> Dict[str, Any]:
    """
    The published secular-trend block for one security.

    Every field is measured from the supplied price series. When there is not
    enough history the block reports that explicitly and sets `available` to
    False -- it never substitutes a constant.
    """
    fit = fit_log_trend(values, window=window)
    if fit is None:
        return {
            "available": False,
            "reason": "Fewer than %d price observations available" % window,
            "window_sessions": window,
            "line": None,
            "deviation_pct": None,
            "compound_growth_pct": None,
            "secular_break": None,
            "break_threshold_pct": break_threshold_pct,
            "state": describe_state(float("nan")),
            "rationale": "Secular trend unavailable from available price history",
        }

    dev = fit["deviation_pct"]
    broken = bool(dev <= break_threshold_pct)
    return {
        "available": True,
        "window_sessions": window,
        "line": round(fit["line"], 4),
        "deviation_pct": round(dev, 2),
        "compound_growth_pct": round(fit["compound_growth_pct"], 2),
        "secular_break": broken,
        "break_threshold_pct": break_threshold_pct,
        "state": describe_state(dev, break_threshold_pct),
        "rationale": describe_state(dev, break_threshold_pct),
    }


def screen_secular_breaks(
    price_map: Dict[str, Sequence[float]],
    window: int = SECULAR_WINDOW,
    break_threshold_pct: float = SECULAR_BREAK_DEVIATION_PCT,
) -> List[Dict[str, Any]]:
    """
    Every security whose price is at or below the break threshold, most
    deviant first. Used by the scanner to surface names broken against their
    own long-run growth trend.
    """
    out: List[Dict[str, Any]] = []
    for sym, values in price_map.items():
        block = compute_secular_trend(values, window=window,
                                      break_threshold_pct=break_threshold_pct)
        if block.get("available") and block.get("secular_break"):
            out.append({"symbol": sym, **block})
    out.sort(key=lambda r: r["deviation_pct"])
    return out
