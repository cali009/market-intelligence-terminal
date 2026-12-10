"""
Contracts for the secular (long-horizon geometric) trend engine and screen.

The method comes from the published long-cycle log-scale channel analysis in
@stockdatamarket's NVDA chart (Data Driven Stocks, dds.finance). What it adds
to this platform is a per-security answer to "has price broken below its own
long-run compound growth path?", which the market-level trend taxonomy in
src/engine/trend_type.py does not answer.

These tests pin the arithmetic, the fail-closed behaviour when history is
short, the fact that the measure never moves the directional verdict, and the
measured evidence contract (the platform publishes a MEASURED threshold, not a
rejected method).

Evidence: docs/secular_trend_validation.md
"""

import numpy as np
import pandas as pd
import pytest

from src.engine.secular_trend import (
    SECULAR_BREAK_DEVIATION_PCT,
    SECULAR_WINDOW,
    compute_secular_trend,
    describe_state,
    fit_log_trend,
    screen_secular_breaks,
    secular_trend_series,
)
from src.engine.secular_screen import build_secular_screen


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------

def test_perfectly_exponential_series_recovers_its_growth_rate():
    """A constant compound growth rate must be recovered exactly."""
    window = 500
    rate_per_session = 0.0008  # ~22.5% per year
    prices = [100.0 * (1.0 + rate_per_session) ** i for i in range(window)]

    fit = fit_log_trend(prices, window=window)
    assert fit is not None
    # The fitted line passes through the last point of an exact log-line.
    assert fit["line"] == pytest.approx(prices[-1], rel=1e-9)
    assert fit["deviation_pct"] == pytest.approx(0.0, abs=1e-6)
    expected_annual = ((1.0 + rate_per_session) ** 252 - 1.0) * 100.0
    assert fit["compound_growth_pct"] == pytest.approx(expected_annual, rel=1e-6)


def test_flat_series_has_zero_growth_and_zero_deviation():
    prices = [50.0] * 500
    fit = fit_log_trend(prices, window=500)
    assert fit["compound_growth_pct"] == pytest.approx(0.0, abs=1e-9)
    assert fit["deviation_pct"] == pytest.approx(0.0, abs=1e-9)


def test_scalar_fit_matches_vectorised_series_everywhere():
    """The rolling series and the single-window fit must agree exactly."""
    rng = np.random.default_rng(7)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, size=700)))

    series = secular_trend_series(prices, window=250)
    for end in (250, 400, 699):
        window = prices[: end + 1]
        scalar = fit_log_trend(window, window=250)
        assert scalar["line"] == pytest.approx(series["line"][end], rel=1e-12)
        assert scalar["deviation_pct"] == pytest.approx(
            series["deviation_pct"][end], rel=1e-9, abs=1e-9
        )


def test_series_has_nan_before_the_window_is_full():
    prices = [10.0] * 600
    series = secular_trend_series(prices, window=500)
    assert np.all(np.isnan(series["line"][:499]))
    assert np.isfinite(series["line"][499])


def test_deviation_is_negative_when_price_is_below_the_trend_line():
    """A security that has fallen below its own growth path reads negative."""
    prices = [100.0 * (1.001 ** i) for i in range(500)]
    prices[-1] = prices[-1] * 0.80  # 20% below the trend path
    fit = fit_log_trend(prices, window=500)
    assert fit["deviation_pct"] == pytest.approx(-20.0, abs=0.5)


# ---------------------------------------------------------------------------
# Fail-closed behaviour
# ---------------------------------------------------------------------------

def test_insufficient_history_reports_unavailable_rather_than_a_default():
    block = compute_secular_trend([100.0] * 100, window=500)
    assert block["available"] is False
    assert block["line"] is None
    assert block["deviation_pct"] is None
    assert block["secular_break"] is None
    assert "500" in block["reason"]


def test_non_positive_price_is_not_fitted():
    prices = [100.0] * 499 + [0.0]
    block = compute_secular_trend(prices, window=500)
    assert block["available"] is False


def test_empty_series_is_handled():
    block = compute_secular_trend([], window=500)
    assert block["available"] is False


def test_break_flag_requires_the_measured_threshold():
    """The flag is set at -10%, not at any arbitrary deviation."""
    prices = [100.0 * (1.001 ** i) for i in range(500)]

    shallow = list(prices)
    shallow[-1] = shallow[-1] * 0.95  # -5%
    assert compute_secular_trend(shallow, window=500)["secular_break"] is False

    deep = list(prices)
    deep[-1] = deep[-1] * 0.85  # -15%
    block = compute_secular_trend(deep, window=500)
    assert block["secular_break"] is True
    assert block["break_threshold_pct"] == SECULAR_BREAK_DEVIATION_PCT


def test_break_flag_respects_a_custom_threshold():
    prices = [100.0 * (1.001 ** i) for i in range(500)]
    prices[-1] *= 0.85
    assert compute_secular_trend(prices, window=500, break_threshold_pct=-20.0)[
        "secular_break"
    ] is False
    assert compute_secular_trend(prices, window=500, break_threshold_pct=-10.0)[
        "secular_break"
    ] is True


# ---------------------------------------------------------------------------
# Wording
# ---------------------------------------------------------------------------

def test_state_description_states_the_measured_fact():
    text = describe_state(-35.5)
    assert "35.5%" in text
    assert "broken" in text
    # It must not claim a direction for what happens next.
    assert "will" not in text.lower()


def test_state_description_for_non_finite_value():
    assert "not computable" in describe_state(float("nan")).lower()


# ---------------------------------------------------------------------------
# Screen
# ---------------------------------------------------------------------------

def _make_rows():
    up = [100.0 * (1.001 ** i) for i in range(600)]
    broken = list(up)
    broken[-1] *= 0.80
    return [
        {"symbol": "AAA", "name": "Intact Co", "exchange": "NASDAQ",
         "country": "US", "close": up[-1], "closes": up},
        {"symbol": "BBB", "name": "Broken Co", "exchange": "TSX",
         "country": "CA", "close": broken[-1], "closes": broken},
        {"symbol": "CCC", "name": "Short Co", "exchange": "NASDAQ",
         "country": "US", "close": 10.0, "closes": [10.0] * 100},
    ]


def test_screen_separates_breaks_from_intact_and_ranks_them():
    screen = build_secular_screen(_make_rows(), market_trend_by_country={"US": "Bull", "CA": "Bear"})

    assert screen["summary"]["securities_evaluated"] == 2
    assert screen["summary"]["securities_without_history"] == 1
    assert screen["summary"]["secular_breaks"] == 1

    assert [e["symbol"] for e in screen["secular_breaks"]] == ["BBB"]
    assert [e["symbol"] for e in screen["intact"]] == ["AAA"]
    # The market trend label is attached for context.
    assert screen["secular_breaks"][0]["market_trend_type"] == "Bear"
    assert screen["intact"][0]["market_trend_type"] == "Bull"


def test_screen_records_why_a_security_could_not_be_evaluated():
    screen = build_secular_screen(_make_rows())
    short = [e for e in screen["secular_breaks"] + screen["intact"]
             if e["symbol"] == "CCC"]
    # CCC has too little history, so it appears in neither list.
    assert short == []


def test_screen_publishes_the_method_and_its_known_limits():
    screen = build_secular_screen(_make_rows())
    assert screen["method"]["window_sessions"] == SECULAR_WINDOW
    assert screen["method"]["break_threshold_pct"] == SECULAR_BREAK_DEVIATION_PCT
    assert "Measured" in screen["method"]["threshold_basis"]
    assert screen["method"]["known_limits"]


def test_screen_never_invents_a_trend_label_for_an_unknown_country():
    screen = build_secular_screen(_make_rows())
    assert screen["intact"][0]["market_trend_type"] is None


def test_screen_breaks_are_sorted_most_deviant_first():
    rows = []
    for depth, sym in ((0.85, "AAA"), (0.70, "BBB"), (0.90, "CCC")):
        base = [100.0 * (1.001 ** i) for i in range(600)]
        base[-1] *= depth
        rows.append({"symbol": sym, "name": sym, "exchange": "NASDAQ",
                     "country": "US", "close": base[-1], "closes": base})
    screen = build_secular_screen(rows)
    devs = [e["secular_deviation_pct"] for e in screen["secular_breaks"]]
    # Most deviant = most negative, so it sorts first.
    assert devs == sorted(devs)
    # BBB sits ~30% below its trend path and AAA ~15%; CCC is ~10%, which the
    # measured -10% threshold does not quite reach, so it stays intact.
    assert [e["symbol"] for e in screen["secular_breaks"]] == ["BBB", "AAA"]
    assert [e["symbol"] for e in screen["intact"]] == ["CCC"]
    assert screen["secular_breaks"][0]["symbol"] == "BBB"


def test_screen_secular_breaks_helper_ranks_by_deviation():
    rows = []
    for depth, sym in ((0.85, "AAA"), (0.70, "BBB")):
        base = [100.0 * (1.001 ** i) for i in range(600)]
        base[-1] *= depth
        rows.append({"symbol": sym, "close": base[-1], "closes": base})
    out = screen_secular_breaks({r["symbol"]: r["closes"] for r in rows})
    assert [o["symbol"] for o in out] == ["BBB", "AAA"]


# ---------------------------------------------------------------------------
# Integration with the technical engine
# ---------------------------------------------------------------------------

def test_technical_snapshot_carries_the_secular_columns():
    from src.engine.technicals import TechnicalAnalysisEngine

    rng = np.random.default_rng(11)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, size=600)))
    df = pd.DataFrame({
        "trading_date": pd.date_range("2024-01-01", periods=600, freq="B"),
        "open": closes,
        "high": closes * 1.01,
        "low": closes * 0.99,
        "close": closes,
        "volume": 1_000_000,
        "adjusted_close": closes,
    })

    snap = TechnicalAnalysisEngine.get_latest_feature_snapshot(df)
    assert "secular_line" in snap
    assert "secular_deviation_pct" in snap
    assert "secular_compound_growth_pct" in snap
    assert snap["secular_line"] == pytest.approx(snap["close"], rel=0.5)

    dossier = TechnicalAnalysisEngine.compile_full_technical_dossier(df)
    block = dossier["secular_trend"]
    assert block["available"] is True
    assert block["deviation_pct"] == pytest.approx(snap["secular_deviation_pct"], abs=1e-2)
    assert isinstance(block["secular_break"], bool)


def test_technical_dossier_secular_block_is_unavailable_for_short_history():
    from src.engine.technicals import TechnicalAnalysisEngine

    df = pd.DataFrame({
        "trading_date": pd.date_range("2026-01-01", periods=40, freq="B"),
        "open": [10.0] * 40,
        "high": [10.1] * 40,
        "low": [9.9] * 40,
        "close": [10.0] * 40,
        "volume": [1000] * 40,
        "adjusted_close": [10.0] * 40,
    })
    dossier = TechnicalAnalysisEngine.compile_full_technical_dossier(df)
    assert dossier["secular_trend"]["available"] is False


# ---------------------------------------------------------------------------
# The measure must not become a directional signal
# ---------------------------------------------------------------------------

def test_secular_state_does_not_change_the_layer3_directional_verdict():
    """
    The measured evidence is about elevated crash probability, not direction.
    The secular block must therefore be REPORTED alongside the Layer 3 verdict
    without being CONSULTED by it.

    The test isolates the secular contribution: the same price path is scored
    twice, once with the real secular block and once with a deliberately
    opposite one. Any difference in the verdict would mean the secular
    measure is reaching the directional scoring, which it must not.
    """
    from src.engine.quant_intel import QuantIntelEngine
    from src.engine.technicals import TechnicalAnalysisEngine

    def build_df(closes):
        return pd.DataFrame({
            "trading_date": pd.date_range("2024-01-01", periods=len(closes), freq="B"),
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": 1_000_000,
            "adjusted_close": closes,
        })

    closes = [100.0 * (1.001 ** i) for i in range(600)]
    closes[-1] *= 0.70  # deeply below the secular line

    df = build_df(closes)
    dossier = TechnicalAnalysisEngine.compile_full_technical_dossier(df)
    assert dossier["secular_trend"]["secular_break"] is True

    engine = QuantIntelEngine()
    with_real = engine.evaluate_layer3_technical(symbol="TEST", df=df, tech_dossier=dossier)

    # Same price path, opposite secular reading.
    flipped = dict(dossier)
    flipped["secular_trend"] = {
        **dossier["secular_trend"],
        "secular_break": False,
        "deviation_pct": 12.5,
    }
    with_flipped = engine.evaluate_layer3_technical(symbol="TEST", df=df, tech_dossier=flipped)

    # The verdict is identical: the secular block does not reach it.
    assert with_real.status == with_flipped.status
    assert with_real.key_reason == with_flipped.key_reason
    assert with_real.secular_trend["secular_break"] is True
    assert with_flipped.secular_trend["secular_break"] is False
