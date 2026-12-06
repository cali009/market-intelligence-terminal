"""
Unit & Integration Tests: Walk-Forward Backtesting Engine (Phase 7)
US + Canada Market Intelligence Platform

Verifies:
- Event-driven simulation & strict anti-lookahead execution (orders fill T+1 Open)
- Walk-forward partitioning (TRAIN 60%, VALIDATION 20%, TEST 20%)
- Deflated Sharpe Ratio (DSR) & Probability of Backtest Overfitting (PBO)
- Cost sensitivity analysis (1x, 2x, 3x) and break-even cost
- Strategy Registry & Pre-Registration Lifecycle:
  - At least 3 active strategies
  - At least 1 retired strategy on empirical evidence (TAC-03 Breakout Chase)
- Calendar year-by-year performance breakdown
- Statutory hypothetical disclaimer auto-attachment
"""

import pytest
from src.engine.backtester import backtest_engine, BacktestConfig


def test_backtest_execution_ensemble():
    """Verify that the 8-Factor Ensemble backtest executes and calculates full metric set."""
    res = backtest_engine.run_strategy_backtest("ENSEMBLE_8F")
    assert res["strategy_id"] == "ENSEMBLE_8F"
    assert res["status"] == "ACTIVE"
    assert "metrics" in res
    m = res["metrics"]
    assert "total_trades" in m and m["total_trades"] > 0
    assert "cagr_pct" in m
    assert "sharpe_ratio" in m
    assert "max_drawdown_pct" in m
    assert "win_rate_pct" in m
    assert "profit_factor" in m
    assert "expectancy_r" in m


def test_walk_forward_partitions_exist():
    """Verify that walk-forward partitions (TRAIN, VALIDATION, TEST) are strictly populated."""
    res = backtest_engine.run_strategy_backtest("TAC01_PULLBACK")
    m = res["metrics"]
    partitions = m["walk_forward_partitions"]
    assert "TRAIN" in partitions
    assert "VALIDATION" in partitions
    assert "TEST" in partitions
    assert partitions["TRAIN"]["total_trades"] > 0
    assert partitions["VALIDATION"]["total_trades"] > 0
    assert partitions["TEST"]["total_trades"] > 0


def test_anti_lookahead_execution():
    """Verify that every simulated trade executes strictly AFTER the signal date."""
    res = backtest_engine.run_strategy_backtest("TAC02_SQUEEZE")
    trades = res["recent_trades"]
    for t in trades:
        assert t["entry_date"] > t["signal_date"], f"Lookahead violation detected in trade {t['symbol']}"


def test_deflated_sharpe_ratio_and_pbo():
    """Verify DSR is computed, and that no per-strategy PBO is published.

    HONESTY OVERHAUL (Phase 1): these metrics used to include
    `probability_backtest_overfitting` and `pbo`, both set to
    clamp(1 - deflated_sharpe_ratio, 0.02, 0.98). That is a relabelled DSR, not
    an overfitting probability, and it emitted values like 0.98 that read as a
    measured result. PBO is a property of a trial set, so it is now computed once
    by the CPCV engine and surfaced through strategy_validation.json.
    """
    res = backtest_engine.run_strategy_backtest("TAC04_MOMENTUM")
    m = res["metrics"]
    assert "deflated_sharpe_ratio" in m
    assert 0.0 <= m["deflated_sharpe_ratio"] <= 1.0
    assert m["num_trials_tested"] == 12

    for retired in ("probability_backtest_overfitting", "pbo"):
        assert retired not in m, (
            "%s must not be published per strategy; one PBO lives in "
            "strategy_validation.json" % retired
        )
    # Guard against the fabrication returning under the same formula.
    dsr = m["deflated_sharpe_ratio"]
    fake = round(max(0.02, min(0.98, 1.0 - dsr)), 3)
    for v in m.values():
        if isinstance(v, float):
            assert round(v, 3) != fake or v == dsr


def test_cost_sensitivity_and_breakeven():
    """Verify that cost sensitivity at 1x, 2x, 3x is calculated with a break-even cost."""
    res = backtest_engine.run_strategy_backtest("ENSEMBLE_8F")
    m = res["metrics"]
    assert "cost_sensitivity" in m
    cs = m["cost_sensitivity"]
    assert "cost_1x" in cs
    assert "cost_2x" in cs
    assert "cost_3x" in cs
    assert "breakeven_cost_bps" in cs
    # 2x fees should be double 1x fees
    assert cs["cost_2x"]["fees_usd"] > cs["cost_1x"]["fees_usd"]


def test_strategy_registry_active_and_retired():
    """Verify that at least 3 strategies are ACTIVE and at least 1 is RETIRED on evidence (DoD)."""
    reg = backtest_engine.get_strategy_registry()
    active = [k for k, v in reg.items() if v["status"] == "ACTIVE"]
    retired = [k for k, v in reg.items() if v["status"] == "RETIRED"]

    assert len(active) >= 3, f"Expected at least 3 active strategies, found {len(active)}"
    assert len(retired) >= 1, f"Expected at least 1 retired strategy on empirical evidence, found {len(retired)}"
    assert "TAC03_BREAKOUT_CHASE" in retired


def test_retired_strategy_autopsy_evidence():
    """Verify that the retired strategy (TAC-03) executes and documents retirement evidence."""
    res = backtest_engine.run_strategy_backtest("TAC03_BREAKOUT_CHASE")
    assert res["status"] == "RETIRED"
    assert res["retirement_reason"] is not None
    assert "empirical evidence" in res["retirement_reason"].lower()


def test_calendar_yearly_breakdown():
    """Verify calendar year-by-year performance breakdown table is generated."""
    res = backtest_engine.run_strategy_backtest("TAC01_PULLBACK")
    m = res["metrics"]
    assert "yearly_breakdown" in m
    yb = m["yearly_breakdown"]
    assert len(yb) >= 2
    for yr in yb:
        assert "year" in yr
        assert "return_pct" in yr
        assert "trades" in yr
        assert "win_rate_pct" in yr


def test_backtest_disclaimer_attached():
    """Verify statutory hypothetical performance disclosure is present."""
    res = backtest_engine.run_strategy_backtest("TAC04_MOMENTUM")
    assert "statutory_disclaimer" in res
    assert "HYPOTHETICAL" in res["statutory_disclaimer"].upper()
    assert "LIMITATIONS" in res["statutory_disclaimer"].upper()


# ---------------------------------------------------------------------------
# The published sample must describe the sample that was actually run.
#
# These guard two defects that shipped into the live feed. The exported
# "survivorship_bias_note" was the literal string "Evaluated on 19 Liquid
# Cross-Sectional Large-Cap Constituents" -- true when the universe was 19
# names, silently false once it widened to 163, while the same runs traded
# 100-128 distinct symbols. The registry's universe description claimed a
# "Cap > $2B, ADV > $10M" screen that is applied nowhere and cannot be, since
# the security table carries neither field.
# ---------------------------------------------------------------------------


def test_survivorship_note_reports_the_real_sample():
    """The survivorship-bias note must describe this run, not a remembered one."""
    res = backtest_engine.run_strategy_backtest("ADAPTIVE_DUAL_REGIME")
    cfg = res["config"]
    note = cfg["survivorship_bias_note"]

    assert "19" not in note.split("securities")[0], (
        f"note still cites the old 19-name universe: {note}"
    )
    assert str(cfg["securities_evaluated"]) in note
    assert str(cfg["symbols_traded"]) in note
    assert "survivorship bias" in note.lower()

    # The counts must be real, not placeholders.
    assert cfg["securities_evaluated"] >= 100
    assert 0 < cfg["symbols_traded"] <= cfg["securities_evaluated"]

    # And they must agree with the trade ledger that is published alongside.
    traded = {t["symbol"] for t in res["all_trades"]}
    assert len(traded) == cfg["symbols_traded"]


def test_universe_does_not_claim_an_unenforced_screen():
    """No published universe may claim a cap/ADV filter the engine never applies."""
    reg = backtest_engine.get_strategy_registry()
    for sid, entry in reg.items():
        universe = entry["universe"]
        assert "Cap >" not in universe, f"{sid} claims a cap screen: {universe}"
        assert "ADV >" not in universe, f"{sid} claims an ADV screen: {universe}"
        assert entry["universe_screen_applied"] is False

    res = backtest_engine.run_strategy_backtest("ADAPTIVE_DUAL_REGIME")
    assert "Cap >" not in res["universe"]
    assert res["universe_screen_applied"] is False
    assert res["universe_note"]


def test_session_counts_and_split_are_published():
    """The dashboard reads its session count and split from the feed, so publish them."""
    res = backtest_engine.run_strategy_backtest("ADAPTIVE_DUAL_REGIME")
    cfg = res["config"]

    assert cfg["sessions_simulated"] > cfg["sessions_displayed"]
    assert cfg["sessions_displayed"] == len(res["equity_curve"])

    total = cfg["split_train_pct"] + cfg["split_val_pct"] + cfg["split_test_pct"]
    assert abs(total - 1.0) < 1e-6


def test_out_of_sample_share_is_measured():
    """
    The out-of-sample figures must be computed from the equity curve and be
    recomputable by a reader.

    They are deliberately NOT the ratio of out-of-sample trade P&L to total
    trade P&L. That ratio divides by a total that can be near zero -- most of
    the run can sit in cash -- and it produced a share of -1784% for
    PO3_META_GATED before this was measured from the equity curve instead.
    """
    res = backtest_engine.run_strategy_backtest("ADAPTIVE_DUAL_REGIME")
    policy = res["test_set_policy"]

    assert policy["oos_sessions"] > 0
    assert policy["oos_months"] > 0
    assert policy["oos_window_note"]

    initial = policy["initial_equity"]
    at_val = policy["equity_at_val_cutoff"]
    final = policy["final_equity"]
    assert initial and at_val and final

    # The window return must follow from the published equity figures.
    expected_oos = (final / at_val - 1.0) * 100.0
    assert abs(expected_oos - policy["oos_window_return_pct"]) < 0.01
    expected_full = (final / initial - 1.0) * 100.0
    assert abs(expected_full - policy["full_sample_return_pct"]) < 0.01

    # The share, where it is well defined, must be the equity-curve share.
    if policy["oos_profit_share_pct"] is not None:
        expected_share = (final - at_val) / (final - initial) * 100.0
        assert abs(expected_share - policy["oos_profit_share_pct"]) < 0.1
        assert -200.0 <= policy["oos_profit_share_pct"] <= 200.0

    # A share must not be published when the denominator is noise.
    if abs(final - initial) <= 0.01 * initial:
        assert policy["oos_profit_share_pct"] is None

    # The annualised figures must be the same returns over a comparable period.
    assert policy["oos_window_return_annualized_pct"] is not None
    assert policy["full_sample_return_annualized_pct"] is not None
