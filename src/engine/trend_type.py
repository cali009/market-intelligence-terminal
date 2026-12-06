"""
Canonical market trend-type taxonomy for Layer 1 (Step 2).

`trend_type` is the MARKET trend label published on every dossier. It is NOT a
per-security label: it is computed once on the country benchmark (SPY for US,
XIU for CA) and fanned out to every security in that country, because the
platform publishes one macro regime per market.

DECISION TABLE -- total, deterministic, no ambiguity
-----------------------------------------------------
    close >  SMA200 and SMA200 slope > 0 and depth <= +10%  ->  Bull
    close >  SMA200 and SMA200 slope > 0 and depth >  +10%  ->  Overextended
    close >  SMA200 and SMA200 slope <= 0                   ->  Fading
    close <= SMA200 and SMA200 slope > 0                   ->  Pullback
    close <= SMA200 and SMA200 slope <= 0                  ->  Bear

    depth = (close / SMA200 - 1) * 100

Precedence is fixed and total: price side first, then the 200-day slope, then
the depth overlay inside the "above + rising" cell. Every (close, SMA200,
slope) combination maps to exactly one label; there is no fallback bucket and
no proximity heuristic.

WHY THESE DEFINITIONS (measured, not assumed)
----------------------------------------------
The label is only worth publishing if it separates outcomes AT THE POINT IT IS
DEPLOYED -- i.e. computed on the benchmark, with the outcome measured on the
securities that actually carry the label. That is the validation the numbers
below come from (SPY + XIU, 2022-10-12 .. 2026-11-06, 161 securities,
164,123 sessions, date-clustered bootstrap). Full table and method:
`docs/trend_type_taxonomy_validation.md`.

  * Overextended threshold is +10% of SMA200, not +15%. SPY and XIU never got
    15% above their 200-day average in the sample (max depth 14.8% / 14.7%),
    so a +15% rule could never fire at the deployment point -- it would have
    been an unreachable label. +10% fires on 235 SPY and 170 XIU sessions
    across 19 and 7 distinct market episodes. Overextended markets are not
    measurably crashier than Bull at the benchmark (difference not
    significant), but they carry ~0.8pp lower 20-day forward returns, which is
    significant in both markets and in both the 2023 and full-sample windows.
  * "Fading" (above a FALLING 200-day average) is riskier than Bull: +4.9pp
    20-day crash probability across the securities that carry the label
    (+10.6pp measured on the benchmark's own forward risk). It was previously
    swallowed by the catch-all "Volatile" bucket together with the opposite
    structural state, which is why it could never be seen.
  * "Pullback" (below a RISING 200-day average) is the classic dip inside an
    intact long-term uptrend. Its measured risk versus Bull flips sign
    between the United States (+11.0pp, riskier) and Canada (-6.4pp, milder),
    and between 2023 (-10.9pp, milder) and 2025 (+24.0pp, riskier). It is
    published because the state is structurally distinct and must be named,
    but it is explicitly NOT published as a risk-ranked state.
  * "Bear" (below a falling 200-day average) measures SAFER than Bull at the
    deployment point: -9.4pp 20-day crash probability and +1.1pp better
    maximum adverse excursion across the labelled securities, consistent in
    both countries and in both the 2023 and 2025 sub-samples. This is the
    documented 200-day mean-reversion effect: a market already below its
    long-term average has had the damage priced in. It says nothing about
    whether the market will rally next.
  * No downside depth overlay is published. A "Breakdown" state (below the
    200-day average by 10% or more) fires on 3 SPY sessions in one episode
    and never fires on XIU, so it cannot be validated at the deployment point.
  * "Sideways" (within 2% of the 50-day average) and "Volatile" (everything
    else) are retired. "Volatile" mixed two opposite structural states;
    "Sideways" was a proximity rule that measured no better than Bull on the
    benchmark's own risk (13.7% versus 10.8% forward crash probability) and
    so was never an outcome-backed label.

Reproduce the numbers with `scripts/validate_trend_type.py`.
"""

from typing import NamedTuple, Optional

# Depth above the 200-day average at which an intact uptrend is called
# "Overextended". Validated threshold -- see the module docstring.
OVEREXTENSION_DEPTH_PCT = 10.0

# The published label vocabulary, in structural order (price side, then slope).
TREND_TYPES = ("Bull", "Overextended", "Fading", "Pullback", "Bear")

# Label groups used by the engine. These are the sets that decide risk-on /
# risk-off, the long-equity regime fit, and the invalidation sentinel.
#
#   regime_fit YES   / BULLISH  -> an intact uptrend (price above a rising
#                                    200-day average)
#   regime_fit PARTIAL/ NEUTRAL -> long-term trend still rising, price has
#                                    broken below the 200-day average
#   regime_fit NO    / BEARISH  -> the 200-day average is falling
BULLISH_TREND_TYPES = ("Bull", "Overextended")
NEUTRAL_TREND_TYPES = ("Pullback",)
BEARISH_TREND_TYPES = ("Fading", "Bear")

# Labels that are NOT an intact uptrend -- the risk-off set. The old vocabulary
# had a single catch-all bucket ("Volatile") for both mixed quadrants plus
# "Bear"; these are its exact structural successors, so the risk-off / sentinel
# behaviour that used to key off {"Bear", "Volatile"} is preserved unchanged.
NON_UPTREND_TREND_TYPES = ("Fading", "Pullback", "Bear")


class TrendTypeResult(NamedTuple):
    trend_type: str        # one of TREND_TYPES
    above_sma200: bool
    sma200_rising: bool
    depth_pct: float       # (close / SMA200 - 1) * 100, signed
    rationale: str


class TrendTypeClassifier:
    """Deterministic benchmark trend-state classifier (no state, no history)."""

    @staticmethod
    def classify(
        close: float,
        sma_200: Optional[float],
        sma_200_slope: Optional[float],
        overextension_depth_pct: float = OVEREXTENSION_DEPTH_PCT,
    ) -> TrendTypeResult:
        """Classify the market trend state.

        `sma_200_slope` is the 20-session annualised percentage slope of the
        200-day average; it is positive when the long-term average is rising.
        A missing slope is treated as flat (not rising), matching the
        convention used by `RegimeClassifier`.
        """
        if sma_200 is None or float(sma_200) <= 0:
            raise ValueError(
                "A positive 200-day average is required to classify the market "
                "trend state; got %r." % (sma_200,)
            )
        sma_200 = float(sma_200)
        close = float(close)
        slope = 0.0 if sma_200_slope is None else float(sma_200_slope)

        above = close > sma_200
        rising = slope > 0.0
        depth_pct = (close / sma_200 - 1.0) * 100.0

        if above and rising:
            if depth_pct > overextension_depth_pct:
                trend_type = "Overextended"
            else:
                trend_type = "Bull"
        elif above:
            trend_type = "Fading"
        elif rising:
            trend_type = "Pullback"
        else:
            trend_type = "Bear"

        return TrendTypeResult(
            trend_type=trend_type,
            above_sma200=above,
            sma200_rising=rising,
            depth_pct=depth_pct,
            rationale=TrendTypeClassifier._rationale(
                trend_type, depth_pct, overextension_depth_pct
            ),
        )

    @staticmethod
    def _rationale(trend_type: str, depth_pct: float, overextension_depth_pct: float) -> str:
        gap = abs(depth_pct)
        if trend_type == "Bull":
            return (
                "Benchmark %.1f%% above a rising 200-day average "
                "(uptrend intact, not extended)" % gap
            )
        if trend_type == "Overextended":
            return (
                "Benchmark %.1f%% above a rising 200-day average "
                "(extended; the +%.0f%% overextension threshold is met)"
                % (gap, overextension_depth_pct)
            )
        if trend_type == "Fading":
            return (
                "Benchmark %.1f%% above a FALLING 200-day average "
                "(price still above the long-term average, but that average is rolling over)"
                % gap
            )
        if trend_type == "Pullback":
            return (
                "Benchmark %.1f%% below a rising 200-day average "
                "(dip inside an intact long-term uptrend)" % gap
            )
        return (
            "Benchmark %.1f%% below a falling 200-day average "
            "(established long-term downtrend)" % gap
        )


trend_type_classifier = TrendTypeClassifier()
