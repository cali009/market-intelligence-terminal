"""
Secular trend screen: which securities have broken their own long-horizon
growth path, and how deep.

WHY THIS EXISTS
---------------
The published chart analysis this method comes from asks one question per
chart: "has price broken below its secular trend line?" and then quantifies
the consequence ("historical drawdowns from these breaks ran -51.9% to -89.7%;
recoveries took 35 days to 7.5 years").

On a single chart that is a drawing. Across a 161-security universe it has to
become a screen, and a screen that ranks names by how far they have broken.
This module produces that screen.

WHAT IS MEASURED vs WHAT IS NOT
--------------------------------
Measured on the platform's own panel (see docs/secular_trend_validation.md):
being at or below the -10% break threshold is associated with a materially
higher probability of a 20% forward crash, conditional on the market's trend
label. The effect is positive and significant in every market label tested,
in both countries.

NOT measured, and therefore NOT claimed anywhere in this module:
  * a drawdown-depth forecast for any individual security (the platform's
    own drawdown episodes are summarised as a distribution, not a per-name
    prediction);
  * a recovery-duration forecast (the platform's episode history is far
    shorter than the 27-year sample in the source analysis);
  * the hand-drawn 1999-2026 channel floor/ceiling. Platform history starts
    2021-11-26, so the geometric regression is the reproducible stand-in, not
    the original channel.
"""

from typing import Any, Dict, List, Optional

from src.engine.secular_trend import (
    SECULAR_BREAK_DEVIATION_PCT,
    SECULAR_WINDOW,
    compute_secular_trend,
)


def build_secular_screen(
    rows: List[Dict[str, Any]],
    market_trend_by_country: Optional[Dict[str, str]] = None,
    window: int = SECULAR_WINDOW,
    break_threshold_pct: float = SECULAR_BREAK_DEVIATION_PCT,
) -> Dict[str, Any]:
    """
    Assemble the secular trend screen.

    `rows` is a list of dicts, each with at least:
        symbol, country, close, and `closes` (the ordered close series).

    `market_trend_by_country` maps a country code to its measured market
    trend label ("Bull", "Overextended", "Fading", "Pullback", "Bear"). It is
    attached to each row for context only; the secular measure is computed
    per security and never derived from the benchmark.
    """
    market_trend_by_country = market_trend_by_country or {}
    entries: List[Dict[str, Any]] = []

    for row in rows:
        closes = row.get("closes")
        if not closes:
            continue
        block = compute_secular_trend(
            closes, window=window, break_threshold_pct=break_threshold_pct
        )
        if not block.get("available"):
            entries.append({
                "symbol": row.get("symbol"),
                "name": row.get("name"),
                "exchange": row.get("exchange"),
                "country": row.get("country"),
                "close": row.get("close"),
                "trading_date": row.get("trading_date"),
                "secular_available": False,
                "secular_reason": block.get("reason"),
                "market_trend_type": market_trend_by_country.get(row.get("country")),
            })
            continue

        country = row.get("country")
        entries.append({
            "symbol": row.get("symbol"),
            "name": row.get("name"),
            "exchange": row.get("exchange"),
            "country": country,
            "close": row.get("close"),
            # The date the price path this deviation was measured on ends.
            "trading_date": row.get("trading_date"),
            "secular_available": True,
            "secular_line": block["line"],
            "secular_deviation_pct": block["deviation_pct"],
            "secular_compound_growth_pct": block["compound_growth_pct"],
            "secular_break": block["secular_break"],
            "break_threshold_pct": block["break_threshold_pct"],
            "state": block["state"],
            "market_trend_type": market_trend_by_country.get(country),
        })

    available = [e for e in entries if e.get("secular_available")]
    breaks = sorted(
        [e for e in available if e.get("secular_break")],
        key=lambda e: e["secular_deviation_pct"],
    )
    intact = sorted(
        [e for e in available if not e.get("secular_break")],
        key=lambda e: e["secular_deviation_pct"],
    )

    return {
        "method": {
            "name": "Secular (long-horizon geometric) trend",
            "description": (
                "Trailing %d-session log-linear regression of log(price) on time. "
                "On a logarithmic axis a straight line is a constant compound "
                "growth rate, so the fitted line is the security's own long-run "
                "growth path and the deviation says how far price has broken "
                "away from it." % window
            ),
            "window_sessions": window,
            "break_threshold_pct": break_threshold_pct,
            "threshold_basis": (
                "Measured. At or below this threshold, forward 20-day crash "
                "probability is materially higher, conditional on the market's "
                "trend label. See docs/secular_trend_validation.md."
            ),
            "reproduced_from": (
                "Long-cycle log-scale channel analysis published by "
                "@stockdatamarket (Data Driven Stocks, dds.finance). The "
                "original was hand-drawn through manually chosen pivots over "
                "27 years; this is the deterministic regression equivalent."
            ),
            "known_limits": [
                "Platform history starts 2021-11-26, so the original "
                "1999-2026 channel floor and ceiling cannot be reproduced.",
                "The measure is per security. Applying it to a benchmark and "
                "fanning the result out was measured and rejected: on the "
                "benchmark's own forward risk the relationship does not hold.",
            ],
        },
        "summary": {
            "securities_evaluated": len(available),
            "securities_without_history": len(entries) - len(available),
            "secular_breaks": len(breaks),
            "intact": len(intact),
            "break_threshold_pct": break_threshold_pct,
        },
        "secular_breaks": breaks,
        "intact": intact,
    }
