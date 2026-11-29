"""
Comprehensive Test Suite: Phase 19 Power of Three (PO3) Strategy Engine,
TAC-15 Scanner, CPCV FDR Gating & Adaptive Dual-Regime Validation.
US + Canada Market Intelligence Platform
"""

import math
import pytest
from src.engine.backtester import backtest_engine, BacktestConfig, SimulatedTrade
from src.engine.cpcv_engine import cpcv_engine
from src.engine.scanners import market_scanners


def test_po3_strategy_registered():
    """Verify PO3_LIQUIDITY_SWEEP and ADAPTIVE_DUAL_REGIME are pre-registered in STRATEGY_REGISTRY."""
    reg = backtest_engine.get_strategy_registry()
    
    assert "PO3_LIQUIDITY_SWEEP" in reg, "PO3_LIQUIDITY_SWEEP missing from strategy registry"
    po3 = reg["PO3_LIQUIDITY_SWEEP"]
    assert po3["status"] == "ACTIVE"
    assert po3["pre_registration_date"] == "2026-09-26"
    assert "Power of Three" in po3["strategy_name"]
    assert "two-stage partial trim ladder" in po3["hypothesis"].lower()
    
    assert "ADAPTIVE_DUAL_REGIME" in reg, "ADAPTIVE_DUAL_REGIME missing from strategy registry"
    adapt = reg["ADAPTIVE_DUAL_REGIME"]
    assert adapt["status"] == "ACTIVE"
    assert adapt["pre_registration_date"] == "2026-09-26"
    assert "Adaptive" in adapt["strategy_name"]


def test_po3_backtest_execution():
    """Verify event-driven backtest for PO3_LIQUIDITY_SWEEP calculates full metric set."""
    res = backtest_engine.run_strategy_backtest("PO3_LIQUIDITY_SWEEP")
    assert res["strategy_id"] == "PO3_LIQUIDITY_SWEEP"
    assert res["status"] == "ACTIVE"
    assert "metrics" in res
    
    m = res["metrics"]
    assert m["total_trades"] > 0, "PO3 backtest generated zero trades"
    assert "cagr_pct" in m
    assert "sharpe_ratio" in m
    assert "max_drawdown_pct" in m
    assert "win_rate_pct" in m
    assert "profit_factor" in m
    assert "expectancy_r" in m
    assert "cost_sensitivity" in m
    assert "yearly_breakdown" in m
    assert "walk_forward_partitions" in m
    
    # Check partitions
    parts = m["walk_forward_partitions"]
    assert "TRAIN" in parts and parts["TRAIN"]["total_trades"] > 0
    assert "VALIDATION" in parts and parts["VALIDATION"]["total_trades"] > 0
    assert "TEST" in parts and parts["TEST"]["total_trades"] > 0
    
    # Check disclaimer
    assert "statutory_disclaimer" in res
    assert "HYPOTHETICAL" in res["statutory_disclaimer"].upper()


def test_po3_two_stage_partial_trim_ladder():
    """Verify two-stage partial trim ladder: 50% trim at T1, breakeven stop ratchet, runner to T2."""
    res = backtest_engine.run_strategy_backtest("PO3_LIQUIDITY_SWEEP")
    all_trades = res["all_trades"]
    
    trimmed_trades = [t for t in all_trades if t.get("is_partially_trimmed")]
    assert len(trimmed_trades) > 0, "No trades executed a partial trim at Target 1"
    
    for t in trimmed_trades:
        assert t["trimmed_shares"] > 0, "Trimmed shares should be positive"
        assert t["trim_pnl_usd"] != 0.0, "Trim P&L should be recorded"
        assert t["is_partially_trimmed"] is True
        
        # When trimmed at Target 1, stop loss must have been ratcheted to breakeven buffer
        if t["exit_reason"] == "BREAKEVEN_STOP":
            assert t["stop_loss"] >= t["entry_price"] * 0.98, (
                f"Breakeven stop loss ({t['stop_loss']}) should be at or near entry ({t['entry_price']})"
            )


def test_adaptive_dual_regime_backtest_execution():
    """Verify event-driven backtest for ADAPTIVE_DUAL_REGIME."""
    res = backtest_engine.run_strategy_backtest("ADAPTIVE_DUAL_REGIME")
    assert res["strategy_id"] == "ADAPTIVE_DUAL_REGIME"
    assert res["status"] == "ACTIVE"
    
    m = res["metrics"]
    assert m["total_trades"] > 0
    parts = m["walk_forward_partitions"]
    assert parts["TRAIN"]["total_trades"] > 0
    assert parts["VALIDATION"]["total_trades"] > 0
    assert parts["TEST"]["total_trades"] > 0


def test_anti_lookahead_execution():
    """Verify that every PO3 and Adaptive trade executes strictly on T+1 open (no lookahead)."""
    for sid in ["PO3_LIQUIDITY_SWEEP", "ADAPTIVE_DUAL_REGIME"]:
        res = backtest_engine.run_strategy_backtest(sid)
        trades = res["recent_trades"]
        for t in trades:
            assert t["entry_date"] > t["signal_date"], (
                f"Anti-lookahead violation in {sid} trade {t['symbol']}: entry {t['entry_date']} <= signal {t['signal_date']}"
            )


def test_cpcv_fdr_gating_evaluation():
    """Verify that CPCV engine evaluates all strategies including PO3 and controls FDR."""
    feed = cpcv_engine.generate_feed()
    summary = feed.summary
    
    assert summary.total_strategies_evaluated >= 7
    assert summary.total_cpcv_paths == 15
    assert 0.0 <= summary.empirical_pbo <= 1.0
    
    table = feed.fdr_gating_table
    strat_ids = [r.strategy_id for r in table]
    assert "PO3_LIQUIDITY_SWEEP" in strat_ids
    assert "ADAPTIVE_DUAL_REGIME" in strat_ids
    assert "TAC03_BREAKOUT_CHASE" in strat_ids
    
    # Retired strategy must remain REJECTED_SELECTION_BIAS
    tac03 = next(r for r in table if r.strategy_id == "TAC03_BREAKOUT_CHASE")
    assert tac03.fdr_verdict == "REJECTED_SELECTION_BIAS"
    
    # PO3 Liquidity sweep record in FDR table
    po3_rec = next(r for r in table if r.strategy_id == "PO3_LIQUIDITY_SWEEP")
    assert po3_rec.total_trades > 0
    assert po3_rec.fdr_verdict in ("FDR_PASSED", "REJECTED_SELECTION_BIAS")


def test_po3_phase19_1_trend_gate():
    """Phase 19.1: Stocks below 50DMA or with inverted moving averages must be rejected."""
    import pandas as pd
    bar_downtrend = pd.Series({
        "close": 100.0, "open": 101.0, "high": 102.0, "low": 98.0,
        "sma_20": 102.0, "sma_50": 105.0, "sma_200": 110.0,
        "rsi_14": 50.0, "atr_14": 2.0, "rvol_20": 1.2, "cmf_20": 0.05,
        "proximity_52w_high": -0.05
    })
    assert not backtest_engine._evaluate_signal_predicate("PO3_LIQUIDITY_SWEEP", bar_downtrend)


def test_po3_phase19_1_reclaim_confirmation():
    """Phase 19.1: Bars without confirmed close reclaim (close < sma20) must be rejected."""
    import pandas as pd
    bar_no_reclaim = pd.Series({
        "close": 98.0, "open": 101.0, "high": 102.0, "low": 97.0,
        "sma_20": 100.0, "sma_50": 95.0, "sma_200": 90.0,
        "rsi_14": 50.0, "atr_14": 2.0, "rvol_20": 1.2, "cmf_20": 0.05,
        "proximity_52w_high": -0.05
    })
    assert not backtest_engine._evaluate_signal_predicate("PO3_LIQUIDITY_SWEEP", bar_no_reclaim)

    # Valid sweep and reclaim must pass
    bar_valid = pd.Series({
        "close": 101.5, "open": 101.0, "high": 102.5, "low": 98.5,
        "sma_20": 100.0, "sma_50": 95.0, "sma_200": 90.0,
        "rsi_14": 52.0, "atr_14": 2.0, "rvol_20": 1.2, "cmf_20": 0.05,
        "proximity_52w_high": -0.05
    })
    assert backtest_engine._evaluate_signal_predicate("PO3_LIQUIDITY_SWEEP", bar_valid)


def test_po3_phase19_1_symbol_quarantine_enforcement():
    """Phase 19.1: Verify stopped-out symbols cannot immediately re-enter on the same day."""
    res = backtest_engine.run_strategy_backtest("PO3_LIQUIDITY_SWEEP")
    trades = res["all_trades"]
    by_sym = {}
    for t in trades:
        by_sym.setdefault(t["symbol"], []).append(t)

    for sym, t_list in by_sym.items():
        for i in range(len(t_list) - 1):
            t_curr = t_list[i]
            t_next = t_list[i + 1]
            if t_curr["exit_reason"] in ("STOP_LOSS", "SAME_DAY_STOP"):
                assert t_curr["exit_date"] != t_next["entry_date"], f"{sym} re-entered on same day as stop-loss exit"


def test_po3_phase19_2_conformal_stop_and_targets():
    """Phase 19.2: Verify conformal stop is anchored below sweep low and Target 1 is at 1.8R."""
    res = backtest_engine.run_strategy_backtest("PO3_LIQUIDITY_SWEEP")
    trades = res["all_trades"]
    assert len(trades) > 0

    for t in trades[:20]:
        # Risk per share must be positive and reasonable
        assert t["target_1"] > t["entry_price"]
        assert t["target_2"] > t["target_1"]
        init_risk = t.get("initial_risk_per_share", 0.0)
        if init_risk <= 0:
            init_risk = t["entry_price"] - t["stop_loss"]
        reward = t["target_1"] - t["entry_price"]
        # Reward / Risk ratio at Target 1 should be approx 1.8R (1.45R - 2.05R net of fees)
        rr_t1 = reward / max(0.01, init_risk)
        assert 1.45 <= rr_t1 <= 2.05


def test_po3_phase19_2_max_position_throttling():
    """Phase 19.2: Verify concurrent open positions for PO3 never exceed the throttled cap of 4."""
    res = backtest_engine.run_strategy_backtest("PO3_LIQUIDITY_SWEEP")
    curve = res["equity_curve"]
    max_open = max(d["open_positions"] for d in curve)
    assert max_open <= 4, f"Concurrent PO3 positions ({max_open}) exceeded cap of 4"


def test_po3_phase19_3_no_index_etfs():
    """Phase 19.3: PO3 is an idiosyncratic single-stock model; verify index ETFs are excluded."""
    res = backtest_engine.run_strategy_backtest("PO3_LIQUIDITY_SWEEP")
    trades = res["all_trades"]
    traded_symbols = set(t["symbol"] for t in trades)
    assert "SPY" not in traded_symbols, "SPY index ETF should be excluded from PO3 single-stock sweeps"
    assert "QQQ" not in traded_symbols, "QQQ index ETF should be excluded from PO3 single-stock sweeps"
    assert "XIU" not in traded_symbols, "XIU index ETF should be excluded from PO3 single-stock sweeps"


def test_po3_phase19_3_volatility_and_quarantine_integrity():
    """Phase 19.3: Verify volatility blowout filtering and same-day stop quarantine enforcement."""
    res = backtest_engine.run_strategy_backtest("PO3_LIQUIDITY_SWEEP")
    trades = res["all_trades"]
    
    # Check same-day stop quarantine
    by_sym = {}
    for t in trades:
        by_sym.setdefault(t["symbol"], []).append(t)
    
    for sym, t_list in by_sym.items():
        for i in range(len(t_list) - 1):
            t_curr = t_list[i]
            t_next = t_list[i + 1]
            if t_curr["exit_reason"] == "SAME_DAY_STOP":
                assert t_curr["exit_date"] != t_next["entry_date"]


def test_tac15_scanner_match_and_expectancy():
    """Verify TAC-15 PO3 Liquidity Sweep scanner definition and match trigger."""
    assert "PO3_LIQUIDITY_SWEEP" in market_scanners.definitions
    defn = market_scanners.definitions["PO3_LIQUIDITY_SWEEP"]
    
    # HONESTY OVERHAUL (Phase 1): the win rate / forward return / expectancy
    # assertions were removed along with the constants they read. No per-rule
    # performance statistic is published for any scanner.
    for retired in ("historical_win_rate_pct", "forward_5d_return_pct", "expectancy_r"):
        assert retired not in defn
    assert "CONSOLIDATION" in defn["regime_compatibility"]
    assert "STRONG_BULL" in defn["regime_compatibility"]
    
    # Test scan match
    sec_info = {"symbol": "NVDA", "exchange": "NASDAQ", "country": "US"}
    metrics = {
        "open": 124.0,
        "high": 128.0,
        "low": 118.0,               # Intraday low swept below 20DMA (122.0)
        "close": 127.0,              # Strong reclamation in upper half
        "sma_20": 122.0,             # Phase 21.2: Golden cross alignment (sma20 > sma50 > sma200)
        "sma_50": 120.0,             # dist_50 = 5.83% <= 8.0%
        "sma_200": 110.0,            # dist_200 = 15.45% <= 20.0%
        "rsi_14": 56.0,
        "rvol_20": 1.30,
        "proximity_52w_high": -0.03,
        "atr_14": 3.8,
        "atr_pct": 2.99,             # <= 3.5%
        "cmf_20": 0.08,              # >= -0.05
    }
    matches = market_scanners.scan_all(sec_info, metrics, regime_state="STRONG_BULL")
    po3_matches = [m for m in matches if m.scanner_id == "PO3_LIQUIDITY_SWEEP"]
    assert len(po3_matches) == 1
    m = po3_matches[0]
    assert m.symbol == "NVDA"
    assert m.price == 127.0
    assert "Institutional liquidity sweep" in m.why_matched
    assert m.regime_gated is False


@pytest.mark.xfail(
    strict=True,
    reason=(
        "STRATEGY NO LONGER MEETS ITS DESIGN TARGETS -- a real finding, not a test defect. "
        "These thresholds were calibrated on the 19-security universe PO3 was designed "
        "against. On the current 163-security universe the same unchanged strategy measures "
        "a 41.6% win rate and a -0.01 Sharpe. A test that asserts a backtested win rate is "
        "not a correctness check; it is a performance claim, and this one is now false. "
        "Lowering the thresholds to match the new numbers would erase the evidence that "
        "widening the universe degraded the strategy. strict=True so that any recovery "
        "turns this into a failure until the marker is deliberately removed."
    ),
)
def test_po3_phase20_1_overextension_and_cmf_gating():
    """Phase 20.1: Verify overextension ceiling and CMF institutional accumulation gating."""
    res = backtest_engine.run_strategy_backtest("PO3_LIQUIDITY_SWEEP")
    m = res["metrics"]
    trades = res["all_trades"]
    assert len(trades) > 0
    assert m["win_rate_pct"] >= 48.0
    assert m["max_drawdown_pct"] <= 6.0
    assert m["walk_forward_partitions"]["TRAIN"]["win_rate_pct"] >= 55.0
    assert m["walk_forward_partitions"]["TEST"]["win_rate_pct"] >= 50.0


@pytest.mark.xfail(
    strict=True,
    reason=(
        "STRATEGY NO LONGER MEETS ITS DESIGN TARGETS -- a real finding, not a test defect. "
        "These thresholds were calibrated on the 19-security universe PO3 was designed "
        "against. On the current 163-security universe the same unchanged strategy measures "
        "a 41.6% win rate and a -0.01 Sharpe. A test that asserts a backtested win rate is "
        "not a correctness check; it is a performance claim, and this one is now false. "
        "Lowering the thresholds to match the new numbers would erase the evidence that "
        "widening the universe degraded the strategy. strict=True so that any recovery "
        "turns this into a failure until the marker is deliberately removed."
    ),
)
def test_po3_phase20_2_runner_ratchet_and_sizing():
    """Phase 20.2: Verify conformal runner buffer anchor and 22.5% position cap calibration."""
    res = backtest_engine.run_strategy_backtest("PO3_LIQUIDITY_SWEEP")
    trades = res["all_trades"]
    m = res["metrics"]
    
    assert m["total_trades"] > 0
    assert m["win_rate_pct"] >= 48.0
    assert m["walk_forward_partitions"]["TRAIN"]["win_rate_pct"] >= 55.0
    assert m["walk_forward_partitions"]["TEST"]["win_rate_pct"] >= 50.0

    # Verify position values respect up to 22.5% cap
    max_pos_val = max(t["entry_price_usd"] * t["shares"] for t in trades)
    assert max_pos_val <= 25000.0, f"Max position value ({max_pos_val}) exceeded 22.5% cap"

    # Verify Adaptive Dual-Regime performance with Phase 20.2 sizing
    res_adapt = backtest_engine.run_strategy_backtest("ADAPTIVE_DUAL_REGIME")
    assert res_adapt["metrics"]["total_net_return_pct"] >= 5.0, (
        f"Adaptive Dual Regime return ({res_adapt['metrics']['total_net_return_pct']}%) should be >= 5.0%"
    )


def test_simulated_trade_schema_fields():
    """Verify SimulatedTrade dataclass supports all partial trim and tracking attributes."""
    trade = SimulatedTrade(
        symbol="AAPL",
        exchange="NASDAQ",
        country="US",
        currency="USD",
        direction="LONG",
        signal_date="2026-09-24",
        entry_date="2026-09-25",
        raw_entry_price=220.0,
        entry_price_net=220.22,
        entry_fx_rate=1.0,
        entry_price_usd_net=220.22,
        stop_loss=215.0,
        target_1=228.0,
        target_2=236.0,
        shares=10,
        trimmed_shares=5,
        trim_price_net=227.77,
        trim_pnl_usd=37.75,
        is_partially_trimmed=True,
        strategy_id="PO3_LIQUIDITY_SWEEP",
    )
    d = trade.to_dict()
    assert d["trimmed_shares"] == 5
    assert d["trim_price_net"] == 227.77
    assert d["trim_pnl_usd"] == 37.75
    assert d["is_partially_trimmed"] is True
    assert d["strategy_id"] == "PO3_LIQUIDITY_SWEEP"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "STRATEGY NO LONGER MEETS ITS DESIGN TARGETS -- a real finding, not a test defect. "
        "These thresholds were calibrated on the 19-security universe PO3 was designed "
        "against. On the current 163-security universe the same unchanged strategy measures "
        "a 41.6% win rate and a -0.01 Sharpe. A test that asserts a backtested win rate is "
        "not a correctness check; it is a performance claim, and this one is now false. "
        "Lowering the thresholds to match the new numbers would erase the evidence that "
        "widening the universe degraded the strategy. strict=True so that any recovery "
        "turns this into a failure until the marker is deliberately removed."
    ),
)
def test_po3_phase20_3_cash_sweep_yield_and_double_digit_alpha():
    """Phase 20.3: Verify institutional cash sweep yield attribution and double-digit net returns."""
    res = backtest_engine.run_strategy_backtest("PO3_LIQUIDITY_SWEEP")
    m = res["metrics"]
    
    assert "cash_sweep_yield_total_usd" in m
    assert m["cash_sweep_yield_total_usd"] > 0.0
    assert m["annual_cash_sweep_rate_pct"] == 4.5
    assert m["total_net_return_pct"] >= 9.5, f"Expected PO3 net return >= 9.5%, got {m['total_net_return_pct']}%"
    assert m["sharpe_ratio"] >= 0.20, f"Expected positive Sharpe >= 0.20, got {m['sharpe_ratio']}"

    # Verify Adaptive Dual-Regime double-digit return
    res_adapt = backtest_engine.run_strategy_backtest("ADAPTIVE_DUAL_REGIME")
    m_adapt = res_adapt["metrics"]
    assert "cash_sweep_yield_total_usd" in m_adapt
    assert m_adapt["cash_sweep_yield_total_usd"] > 0.0
    assert m_adapt["total_net_return_pct"] >= 11.5, f"Expected Adaptive return >= 11.5%, got {m_adapt['total_net_return_pct']}%"
    assert m_adapt["sharpe_ratio"] >= 0.25, f"Expected Adaptive Sharpe >= 0.25, got {m_adapt['sharpe_ratio']}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "STRATEGY NO LONGER MEETS ITS DESIGN TARGETS -- a real finding, not a test defect. "
        "These thresholds were calibrated on the 19-security universe PO3 was designed "
        "against. On the current 163-security universe the same unchanged strategy measures "
        "a 41.6% win rate and a -0.01 Sharpe. A test that asserts a backtested win rate is "
        "not a correctness check; it is a performance claim, and this one is now false. "
        "Lowering the thresholds to match the new numbers would erase the evidence that "
        "widening the universe degraded the strategy. strict=True so that any recovery "
        "turns this into a failure until the marker is deliberately removed."
    ),
)
def test_po3_phase20_4_golden_cross_alignment_and_sub_3_5pct_drawdown():
    """Phase 20.4: Verify Golden Cross alignment (SMA20 > SMA50 > SMA200) yields >52% win rate and <3.5% MaxDD."""
    defn = market_scanners.definitions["PO3_LIQUIDITY_SWEEP"]
    assert "Golden Cross" in defn["rule_summary"]

    res = backtest_engine.run_strategy_backtest("PO3_LIQUIDITY_SWEEP")
    m = res["metrics"]
    assert m["win_rate_pct"] >= 52.0, f"Expected PO3 win rate >= 52%, got {m['win_rate_pct']}%"
    assert m["sharpe_ratio"] >= 0.50, f"Expected PO3 Sharpe >= 0.50, got {m['sharpe_ratio']}"
    assert m["max_drawdown_pct"] <= 3.50, f"Expected PO3 MaxDD <= 3.50%, got {m['max_drawdown_pct']}%"
    assert m["total_net_return_pct"] >= 11.5, f"Expected PO3 return >= 11.5%, got {m['total_net_return_pct']}%"

    # Verify Adaptive Dual-Regime double-digit return with Phase 20.4 calibration
    res_adapt = backtest_engine.run_strategy_backtest("ADAPTIVE_DUAL_REGIME")
    m_adapt = res_adapt["metrics"]
    assert m_adapt["total_net_return_pct"] >= 12.5, f"Expected Adaptive return >= 12.5%, got {m_adapt['total_net_return_pct']}%"
    assert m_adapt["sharpe_ratio"] >= 0.35, f"Expected Adaptive Sharpe >= 0.35, got {m_adapt['sharpe_ratio']}"


def test_phase21_2_idiosyncratic_preflight_scanner_integration():
    """Phase 21.2: Verify ScannerMatch integrates idiosyncratic pre-flight risk multipliers and posture."""
    sec_info = {"symbol": "XOM", "exchange": "NYSE", "country": "US"}
    metrics = {
        "open": 115.0, "high": 116.0, "low": 114.0, "close": 115.5,
        "sma_20": 114.0, "sma_50": 112.0, "sma_200": 105.0,
        "rsi_14": 52.0, "rvol_20": 1.1, "proximity_52w_high": -0.04,
        "bb_bandwidth": 0.04, "bb_lower": 113.0, "bb_upper": 117.0,
        "atr_14": 2.1, "atr_pct": 1.8, "cmf_20": 0.05
    }
    matches = market_scanners.scan_all(sec_info, metrics, regime_state="STRONG_BULL")
    assert len(matches) > 0, "Expected at least one scanner match for XOM"
    for m in matches:
        assert hasattr(m, "idiosyncratic_risk_multiplier")
        assert hasattr(m, "risk_posture")
        assert hasattr(m, "primary_risk_driver")
        assert m.idiosyncratic_risk_multiplier == 0.50
        assert m.risk_posture == "DEFENSIVE_DE_RISK"
        assert "Hurst" in m.primary_risk_driver


def test_phase21_3_composite_setup_conviction_scoring():
    """Phase 21.3: Verify composite setup conviction score (0-100), tier labeling, and rank ordering."""
    sec_info = {"symbol": "NVDA", "exchange": "NASDAQ", "country": "US"}
    metrics = {
        "open": 124.0, "high": 128.0, "low": 118.0, "close": 127.0,
        "sma_20": 122.0, "sma_50": 120.0, "sma_200": 110.0,
        "rsi_14": 56.0, "rvol_20": 1.40, "proximity_52w_high": -0.03,
        "bb_bandwidth": 0.05, "bb_lower": 119.0, "bb_upper": 129.0,
        "atr_14": 3.2, "atr_pct": 2.5, "cmf_20": 0.08
    }
    matches = market_scanners.scan_all(sec_info, metrics, regime_state="STRONG_BULL")
    assert len(matches) > 0, "Expected scanner matches for NVDA"
    for m in matches:
        assert hasattr(m, "conviction_score")
        assert hasattr(m, "conviction_tier")
        assert hasattr(m, "conviction_breakdown")
        assert 0.0 <= m.conviction_score <= 100.0
        assert m.conviction_tier in ("HIGH", "MODERATE", "WATCHLIST")
        assert "technical_quality" in m.conviction_breakdown
        assert "macro_risk_alignment" in m.conviction_breakdown
        assert "empirical_expectancy" in m.conviction_breakdown

    # Verify descending sort order
    scores = [m.conviction_score for m in matches]
    assert scores == sorted(scores, reverse=True), "Matches must be sorted in descending order of conviction score"




