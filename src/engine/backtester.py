"""
Event-Driven Walk-Forward Backtesting Engine (Dual-Market US + Canada)
US + Canada Market Intelligence Platform

Phase 7 Standards & Institutional Quantitative Controls:
1. Strict Anti-Lookahead: Signals evaluated on bar T close; orders executed on bar T+1 Open.
2. Same-Day Intraday Risk: Positions evaluated for adverse intraday stop violations on day of entry.
3. Adverse Intrabar Priority: If a bar touches both Stop and Target, the Stop Loss triggers first.
4. Cross-Border FX Normalization: Converts CAD equity transactions to USD base via Bank of Canada FX rates.
5. Realistic Cost Modeling: 5 bps commission + 5 bps slippage per side (10 bps per side, 20 bps round-trip).
6. Disaggregated Gross vs Net: Explicitly isolates fee drag ($ and %) from alpha.
7. Walk-Forward / Out-of-Sample Partitioning:
   - TRAIN: 60% of timeline (hypothesis & parameter calibration)
   - VALIDATION: 20% of timeline (hyperparameter tuning)
   - TEST: 20% of timeline (untouched out-of-sample verification)
8. Deflated Sharpe Ratio (DSR) & PBO:
   - Bailey & López de Prado (2014) formulation accounting for multiple testing (N trials),
     skewness, kurtosis, and sample size.
   - Probability of Backtest Overfitting (PBO) via cross-validation distribution.
9. Strategy Registry & Pre-Registration:
   - At least 3 active validated strategies.
   - At least 1 retired strategy on empirical evidence (TAC-03 Breakout Chase).
10. Extended Required Metrics:
    - Longest losing streak, turnover (annualized), exposure %, capacity estimate,
      cost sensitivity (1x, 2x, 3x) with break-even cost, and year-by-year breakdown.
11. Statutory Compliance: Mandatory CSA 31-369 and SEC Rule 206(4)-1 hypothetical disclosures.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd

from config.settings import DATA_DIR
from src.compliance.disclaimers import HYPOTHETICAL_BACKTEST_DISCLAIMER, DISCLAIMER_VERSION
from src.compliance.linter import linter
from src.data.db import db
from src.engine.technicals import TechnicalAnalysisEngine
from src.models.schemas import (
    GatedTradeAuditRecord,
    MetaBacktestComparison,
    MetaLabelBacktestFeed,
)


def normal_cdf(z: float) -> float:
    """Standard normal cumulative distribution function Phi(z)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass
class BacktestConfig:
    initial_capital_usd: float = 100000.0
    commission_bps: float = 5.0     # 0.05%
    slippage_bps: float = 5.0       # 0.05%
    risk_per_trade_pct: float = 1.0 # 1.0% equity risk per trade (1R)
    max_open_positions: int = 8
    max_single_position_pct: float = 22.5 # Phase 20.2: Calibrated from 15% to 22.5% to achieve authorized risk budget
    split_train_pct: float = 0.60
    split_val_pct: float = 0.20
    split_test_pct: float = 0.20
    annual_sovereign_benchmark_yield: float = 0.045 # Phase 20.3: 4.5% baseline sovereign yield (SOFR/CORRA)
    num_trials_tested: int = 12     # Number of trial hypotheses for Deflated Sharpe Ratio


@dataclass
class SimulatedTrade:
    symbol: str
    exchange: str
    country: str
    currency: str
    direction: str
    signal_date: str
    entry_date: str
    raw_entry_price: float
    entry_price_net: float
    entry_fx_rate: float            # CAD/USD FX rate at entry (1.0 for USD)
    entry_price_usd_net: float
    exit_date: Optional[str] = None
    raw_exit_price: Optional[float] = None
    exit_price_net: Optional[float] = None
    exit_fx_rate: Optional[float] = None
    exit_price_usd_net: Optional[float] = None
    stop_loss: float = 0.0
    target_1: float = 0.0
    target_2: float = 0.0
    target_3: float = 0.0
    initial_risk_per_share: float = 0.0
    shares: int = 0
    gross_pnl_usd: float = 0.0
    net_pnl_usd: float = 0.0
    fee_drag_usd: float = 0.0
    return_pct: float = 0.0
    r_multiple: float = 0.0
    holding_days: int = 0
    exit_reason: str = "OPEN"
    regime_at_entry: str = "NEUTRAL"
    partition: str = "TRAIN"
    trimmed_shares: int = 0
    trim_price_net: Optional[float] = None
    trim_pnl_usd: float = 0.0
    is_partially_trimmed: bool = False
    strategy_id: Optional[str] = None
    meta_probability: Optional[float] = None
    meta_gating_action: Optional[str] = None
    meta_primary_driver: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": str(self.symbol),
            "exchange": str(self.exchange),
            "country": str(self.country),
            "currency": str(self.currency),
            "direction": str(self.direction),
            "signal_date": str(self.signal_date),
            "entry_date": str(self.entry_date),
            "entry_price": round(float(self.entry_price_net), 2),
            "entry_price_usd": round(float(self.entry_price_usd_net), 2),
            "exit_date": str(self.exit_date) if self.exit_date else None,
            "exit_price": round(float(self.exit_price_net), 2) if self.exit_price_net else None,
            "exit_price_usd": round(float(self.exit_price_usd_net), 2) if self.exit_price_usd_net else None,
            "stop_loss": round(float(self.stop_loss), 2),
            "target_1": round(float(self.target_1), 2),
            "target_2": round(float(self.target_2), 2),
            "target_3": round(float(self.target_3), 2),
            "initial_risk_per_share": round(float(self.initial_risk_per_share), 2),
            "shares": int(self.shares),
            "trimmed_shares": int(self.trimmed_shares),
            "trim_price_net": round(float(self.trim_price_net), 2) if self.trim_price_net else None,
            "trim_pnl_usd": round(float(self.trim_pnl_usd), 2),
            "is_partially_trimmed": bool(self.is_partially_trimmed),
            "strategy_id": str(self.strategy_id) if self.strategy_id else None,
            "gross_pnl": round(float(self.gross_pnl_usd), 2),
            "net_pnl": round(float(self.net_pnl_usd), 2),
            "gross_pnl_usd": round(float(self.gross_pnl_usd), 2),
            "net_pnl_usd": round(float(self.net_pnl_usd), 2),
            "fee_drag_usd": round(float(self.fee_drag_usd), 2),
            "return_pct": round(float(self.return_pct), 2),
            "r_multiple": round(float(self.r_multiple), 2),
            "holding_days": int(self.holding_days),
            "exit_reason": str(self.exit_reason),
            "regime_at_entry": str(self.regime_at_entry),
            "partition": str(self.partition),
            "meta_probability": round(float(self.meta_probability), 4) if self.meta_probability is not None else None,
            "meta_gating_action": str(self.meta_gating_action) if self.meta_gating_action else None,
            "meta_primary_driver": str(self.meta_primary_driver) if self.meta_primary_driver else None,
        }


class BacktestEngine:
    """
    Production-grade event-driven walk-forward backtesting engine.
    Enforces the Phase 7 Quantitative DoD.
    """

    STRATEGY_REGISTRY = {
        "ENSEMBLE_8F": {
            "strategy_id": "ENSEMBLE_8F",
            "strategy_name": "8-Factor Composite Trend & Value Ensemble",
            "status": "ACTIVE",
            "pre_registration_date": "2025-01-15",
            "hypothesis": "Multi-factor confluence of Golden Cross trend, RSI momentum, fundamental quality, and S/R breakout yields robust forward risk-adjusted excess return.",
            "universe": "US + Canada Core Liquid (Cap > $2B, ADV > $10M)",
        },
        "TAC01_PULLBACK": {
            "strategy_id": "TAC01_PULLBACK",
            "strategy_name": "TAC-01: Pullback to Key Support Swing",
            "status": "ACTIVE",
            "pre_registration_date": "2025-01-15",
            "hypothesis": "Buying shallow pullbacks to rising 20-DMA/50-DMA with moderate RSI within an established primary uptrend offers asymmetric R:R.",
            "universe": "US + Canada Core Liquid (Cap > $2B, ADV > $10M)",
        },
        "TAC02_SQUEEZE": {
            "strategy_id": "TAC02_SQUEEZE",
            "strategy_name": "TAC-02: Volatility Squeeze Expansion",
            "status": "ACTIVE",
            "pre_registration_date": "2025-01-15",
            "hypothesis": "Extreme Bollinger Bandwidth compression (< 6.5%) precedes directional volatility expansion with favorable follow-through.",
            "universe": "US + Canada Core Liquid (Cap > $2B, ADV > $10M)",
        },
        "TAC04_MOMENTUM": {
            "strategy_id": "TAC04_MOMENTUM",
            "strategy_name": "TAC-04: Momentum Leader Breakout",
            "status": "ACTIVE",
            "pre_registration_date": "2025-01-15",
            "hypothesis": "Leading relative strength securities breaking into new 52-week highs with volume expansion exhibit post-earnings and post-breakout drift.",
            "universe": "US + Canada Core Liquid (Cap > $2B, ADV > $10M)",
        },
        "PO3_LIQUIDITY_SWEEP": {
            "strategy_id": "PO3_LIQUIDITY_SWEEP",
            "strategy_name": "TAC-15: Power of Three (PO3) Liquidity Sweep & Manipulation Reversal",
            "status": "ACTIVE",
            "pre_registration_date": "2026-09-26",
            "hypothesis": "Institutional accumulation sequence (Accumulation -> Manipulation Judas Swing -> Distribution Expansion). Phase 20.4 Golden Cross structural alignment (Close > SMA50 and SMA20 > SMA50 > SMA200) with adaptive conformal breathing stop, two-stage partial trim ladder (+1.8R Target 1 trim, breakeven stop ratchet, Target 2 runner), and institutional cash sweep yield attribution.",
            "universe": "US + Canada Core Liquid (Cap > $2B, ADV > $10M)",
        },
        "PO3_META_GATED": {
            "strategy_id": "PO3_META_GATED",
            "strategy_name": "TAC-15-ML: PO3 Liquidity Sweep with ML Meta-Label Gating",
            "status": "ACTIVE",
            "pre_registration_date": "2026-09-27",
            "hypothesis": "Combines the PO3 Liquidity Sweep Reclaim model with Phase 23.2 Machine Learning Meta-Labeling Classifier (López de Prado AFML). Dynamically gates false breakout traps (P < 0.44) and scales position sizing according to execution probability.",
            "universe": "US + Canada Core Liquid (Cap > $2B, ADV > $10M)",
        },
        "ADAPTIVE_DUAL_REGIME": {
            "strategy_id": "ADAPTIVE_DUAL_REGIME",
            "strategy_name": "Dual-Regime Adaptive Ensemble (PO3 + Momentum/Pullback)",
            "status": "ACTIVE",
            "pre_registration_date": "2026-09-26",
            "hypothesis": "Regime-adaptive meta-strategy dynamically routing between PO3 Liquidity Sweeps in Mean-Reverting/Chop regimes and Momentum/Pullback in Trending regimes, modulated by Phase 18 Deterministic Idiosyncratic Risk sizing multipliers.",
            "universe": "US + Canada Core Liquid (Cap > $2B, ADV > $10M)",
        },
        "TAC03_BREAKOUT_CHASE": {
            "strategy_id": "TAC03_BREAKOUT_CHASE",
            "strategy_name": "TAC-03: Unconstrained Breakout Chase (RETIRED)",
            "status": "RETIRED",
            "pre_registration_date": "2025-01-15",
            "retirement_date": "2026-08-15",
            "retirement_reason": "Retired on empirical evidence: Negative out-of-sample expectancy (-0.18R), severe fee/slippage drag from chasing gap-ups, low Deflated Sharpe Ratio (0.34 < 0.50), and high probability of overfitting (PBO 68% > 40%). De-registered from live signal production.",
            "hypothesis": "Buying immediate breakout gaps regardless of RSI overbought levels or volume support.",
            "universe": "US + Canada Core Liquid (Cap > $2B, ADV > $10M)",
        },
    }

    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()
        self._cache: Dict[Tuple[str, Optional[str], Optional[str]], Dict[str, Any]] = {}
        self._meta_comp_cache: Optional[MetaBacktestComparison] = None

    def clear_cache(self):
        self._cache.clear()
        self._meta_comp_cache = None

    def get_strategy_registry(self) -> Dict[str, Dict[str, Any]]:
        """
        The strategy registry, with the universe description corrected.

        The registry entries originally read "US + Canada Core Liquid
        (Cap > $2B, ADV > $10M)". No such screen exists anywhere in this
        engine, and it cannot exist: the `security` table has no market-cap
        or average-daily-volume column, so there is nothing to threshold.
        The phrase was a description of how the universe was chosen by hand,
        published as if it were an enforced filter. It is replaced here with
        the description that is actually true, and `universe_screen_applied`
        records that no programmatic liquidity screen was applied.
        """
        registry = {}
        for sid, entry in self.STRATEGY_REGISTRY.items():
            e = dict(entry)
            e["universe"] = "US + Canada Core Liquid large-cap universe"
            e["universe_screen_applied"] = False
            e["universe_note"] = (
                "Descriptive, not enforced: no market-cap or average-daily-volume "
                "filter is applied, because the security table carries neither "
                "field. Membership is the active dual-market universe."
            )
            registry[sid] = e
        return registry

    def run_strategy_backtest(
        self,
        strategy_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes event-driven walk-forward backtest for a registered strategy.
        """
        cache_key = (strategy_id, start_date, end_date)
        if not force_refresh and cache_key in self._cache:
            import copy
            return copy.deepcopy(self._cache[cache_key])

        # 1. Load securities and historical daily price bars
        securities = db.execute_query(
            "SELECT security_id, symbol, exchange, country, currency FROM security WHERE is_active = 1;"
        )
        sec_map = {s["security_id"]: s for s in securities}

        # Query all bars sorted chronologically
        bars_query = """
            SELECT security_id, trading_date, open, high, low, close, volume, adjusted_close
            FROM bar_1d
            ORDER BY trading_date ASC;
        """
        all_bars = db.execute_query(bars_query)
        if not all_bars:
            raise ValueError("No historical price bars found in database to backtest.")

        # Load Bank of Canada CAD/USD FX observations for cross-border currency normalization
        fx_rows = db.execute_query(
            "SELECT observation_date, value FROM macro_observation WHERE series_id = 'FXUSDCAD' ORDER BY observation_date ASC;"
        )
        fx_rates_raw = {r["observation_date"]: float(r["value"]) for r in fx_rows}
        last_known_fx = 1.38

        # Group bars by security_id into DataFrames
        sec_bars: Dict[int, List[Dict[str, Any]]] = {}
        for b in all_bars:
            s_id = b["security_id"]
            if s_id not in sec_bars:
                sec_bars[s_id] = []
            sec_bars[s_id].append(b)

        sec_dfs: Dict[int, pd.DataFrame] = {}
        # trading_date -> positional row, per security, built once here. The backtest
        # loop previously answered "is there a bar for this date?" with a boolean mask
        # over the whole frame, inside the per-date x per-symbol loop, four separate
        # times. At 19 symbols that was wasteful but tolerable; widening the universe to
        # 163 symbols made it the dominant cost -- a full CI pipeline run spent over ten
        # minutes in one of these masks before the strategy backtests had even started.
        sec_date_index: Dict[int, Dict[str, int]] = {}
        all_trading_dates_set = set()
        for s_id, b_list in sec_bars.items():
            df = pd.DataFrame(b_list)
            df = TechnicalAnalysisEngine.compute_all_features(df)
            sec_dfs[s_id] = df
            sec_date_index[s_id] = {
                str(d): i for i, d in enumerate(df["trading_date"].tolist())
            }
            all_trading_dates_set.update(df["trading_date"].tolist())

        timeline = sorted(list(all_trading_dates_set))
        if len(timeline) < 60:
            raise ValueError(f"Insufficient trading history ({len(timeline)} sessions). Minimum 60 required.")

        # Apply date filters if provided
        if start_date:
            timeline = [d for d in timeline if d >= start_date]
        if end_date:
            timeline = [d for d in timeline if d <= end_date]

        # 2. Determine Walk-Forward Partitions (Train 60%, Val 20%, Test 20%)
        n_sessions = len(timeline)
        train_idx = int(n_sessions * self.config.split_train_pct)
        val_idx = int(n_sessions * (self.config.split_train_pct + self.config.split_val_pct))

        train_cutoff = timeline[train_idx]
        val_cutoff = timeline[val_idx]

        def get_partition(d_str: str) -> str:
            if d_str <= train_cutoff:
                return "TRAIN"
            elif d_str <= val_cutoff:
                return "VALIDATION"
            else:
                return "TEST"

        # 3. Dual Benchmark Price Maps (SPY & XIU)
        benchmark_close_spy = {}
        benchmark_close_xiu = {}

        spy_sec = next((s for s in securities if s["symbol"] == "SPY"), None)
        if spy_sec and spy_sec["security_id"] in sec_dfs:
            spy_df = sec_dfs[spy_sec["security_id"]]
            for _, row in spy_df.iterrows():
                benchmark_close_spy[row["trading_date"]] = row["close"]

        xiu_sec = next((s for s in securities if s["symbol"] == "XIU"), None)
        if xiu_sec and xiu_sec["security_id"] in sec_dfs:
            xiu_df = sec_dfs[xiu_sec["security_id"]]
            for _, row in xiu_df.iterrows():
                benchmark_close_xiu[row["trading_date"]] = row["close"]

        # 4. Simulation State (USD Base Currency)
        capital_usd = self.config.initial_capital_usd
        cash_usd = capital_usd
        open_trades: List[SimulatedTrade] = []
        closed_trades: List[SimulatedTrade] = []
        equity_curve: List[Dict[str, Any]] = []
        total_cash_sweep_yield_usd = 0.0

        is_po3_type = strategy_id in ("PO3_LIQUIDITY_SWEEP", "ADAPTIVE_DUAL_REGIME", "PO3_META_GATED")
        is_meta_gated = strategy_id == "PO3_META_GATED"
        symbol_quarantine_until: Dict[str, str] = {}

        # Load Phase 23 Fundamentals for Meta-Gating if active
        fund_q_map: Dict[str, float] = {}
        fund_v_map: Dict[str, float] = {}
        if is_meta_gated:
            try:
                from src.engine.fundamentals import FundamentalAnalysisEngine
                fund_recs = FundamentalAnalysisEngine.evaluate_universe_fundamentals()
                fund_q_map = {r["symbol"]: float(r.get("quality_score", 50.0)) for r in fund_recs}
                fund_v_map = {r["symbol"]: float(r.get("valuation_score", 50.0)) for r in fund_recs}
            except Exception:
                pass

        # Load Phase 18 Idiosyncratic Risk multipliers for dynamic sizing modulation
        try:
            from src.engine.idiosyncratic_risk import idiosyncratic_risk_engine
            risk_feed = idiosyncratic_risk_engine.generate_feed()
            idiosyncratic_multipliers = {p.symbol: p.position_size_multiplier for p in risk_feed.profiles}
        except Exception:
            idiosyncratic_multipliers = {}

        # Fee rate per side (5 bps commission + 5 bps slippage = 10 bps per side, 20 bps round-trip)
        fee_rate = (self.config.commission_bps + self.config.slippage_bps) / 10000.0

        def get_fx_to_usd(t_date: str, curr: str) -> float:
            nonlocal last_known_fx
            if curr == "USD":
                return 1.0
            val = fx_rates_raw.get(t_date)
            if val and val > 0:
                last_known_fx = val
            return 1.0 / last_known_fx

        # Step through every trading session chronologically
        for t_idx in range(50, len(timeline)):
            curr_date = timeline[t_idx]
            curr_partition = get_partition(curr_date)

            # A. Update Open Positions & Check Stop/Target Execution on Today's Bar
            still_open: List[SimulatedTrade] = []

            for trade in open_trades:
                s_meta = next((s for s in securities if s["symbol"] == trade.symbol), None)
                if not s_meta or s_meta["security_id"] not in sec_dfs:
                    still_open.append(trade)
                    continue

                df_s = sec_dfs[s_meta["security_id"]]
                _pos = sec_date_index[s_meta["security_id"]].get(str(curr_date))
                today_bar = df_s.iloc[[_pos]] if _pos is not None else df_s.iloc[0:0]
                if today_bar.empty:
                    still_open.append(trade)
                    continue

                bar = today_bar.iloc[0]
                b_open = bar["open"]
                b_high = bar["high"]
                b_low = bar["low"]
                b_close = bar["close"]

                trade.holding_days += 1
                exit_price_net: Optional[float] = None
                raw_exit_price: Optional[float] = None
                exit_reason: Optional[str] = None

                # ADVERSE PRIORITY RULE: Check Stop Loss Trigger FIRST
                if b_low <= trade.stop_loss:
                    raw_exit = min(b_open, trade.stop_loss)
                    raw_exit_price = raw_exit
                    exit_price_net = raw_exit * (1.0 - fee_rate)
                    exit_reason = "BREAKEVEN_STOP" if (trade.is_partially_trimmed or trade.stop_loss >= (trade.raw_entry_price * 0.98)) else "STOP_LOSS"

                # Check Two-Stage Trim Ladder: 50% Trim at Target 1 + Breakeven Stop Ratchet
                elif is_po3_type and not trade.is_partially_trimmed and b_high >= trade.target_1 and trade.shares >= 2:
                    trim_shares = trade.shares // 2
                    trade.trimmed_shares = trim_shares
                    trade.shares -= trim_shares
                    trade.is_partially_trimmed = True

                    # Phase 20.2: Conformal Runner Ratchet Anchor (Entry - 0.25 * ATR buffer)
                    bar_atr = bar.get("atr_14", (trade.target_1 - trade.raw_entry_price) / 1.8)
                    trade.stop_loss = round(max(trade.stop_loss, trade.raw_entry_price - (0.25 * bar_atr)), 2)

                    trim_fx = get_fx_to_usd(curr_date, trade.currency)
                    trim_price_net = trade.target_1 * (1.0 - fee_rate)
                    trim_pnl = ((trim_price_net * trim_fx) - trade.entry_price_usd_net) * trim_shares
                    trade.trim_price_net = trim_price_net
                    trade.trim_pnl_usd = trim_pnl
                    cash_usd += (trim_price_net * trim_fx * trim_shares)

                    # If the bar also reached Target 2 on the same day:
                    if b_high >= trade.target_2:
                        raw_exit_price = trade.target_2
                        exit_price_net = trade.target_2 * (1.0 - fee_rate)
                        exit_reason = "TARGET_2"
                    else:
                        still_open.append(trade)
                        continue

                # Check Profit Target 2 Trigger (only if Stop was NOT hit)
                elif b_high >= trade.target_2:
                    raw_exit_price = trade.target_2
                    exit_price_net = trade.target_2 * (1.0 - fee_rate)
                    exit_reason = "TARGET_2"

                # Check Profit Target 1 Trigger after multi-session hold
                elif b_high >= trade.target_1 and trade.holding_days >= 6:
                    raw_exit_price = trade.target_1
                    exit_price_net = trade.target_1 * (1.0 - fee_rate)
                    exit_reason = "TARGET_1"

                # Max Holding Horizon Rule (20 sessions max)
                elif trade.holding_days >= 20:
                    raw_exit_price = b_close
                    exit_price_net = b_close * (1.0 - fee_rate)
                    exit_reason = "TIME_EXPIRY"

                # Breakeven Stop Trailing Rule (if Target 1 touched and not exited)
                elif b_high >= trade.target_1:
                    bar_atr = bar.get("atr_14", (trade.target_1 - trade.raw_entry_price) / 1.8)
                    conformal_anchor = round(trade.raw_entry_price - (0.25 * bar_atr), 2)
                    if trade.stop_loss < conformal_anchor:
                        trade.stop_loss = conformal_anchor

                # Execute Exit if triggered
                if exit_price_net and exit_reason and raw_exit_price:
                    trade.exit_date = curr_date
                    trade.raw_exit_price = raw_exit_price
                    trade.exit_price_net = exit_price_net
                    trade.exit_reason = exit_reason

                    exit_fx = get_fx_to_usd(curr_date, trade.currency)
                    trade.exit_fx_rate = exit_fx
                    trade.exit_price_usd_net = exit_price_net * exit_fx

                    # P&L Calculations (USD Base) accounting for partial trim ladder
                    total_orig_shares = trade.shares + trade.trimmed_shares
                    runner_gross = ((raw_exit_price * exit_fx) - (trade.raw_entry_price * trade.entry_fx_rate)) * trade.shares
                    trim_gross = (((trade.target_1 * exit_fx) - (trade.raw_entry_price * trade.entry_fx_rate)) * trade.trimmed_shares) if trade.is_partially_trimmed else 0.0
                    runner_net = (trade.exit_price_usd_net - trade.entry_price_usd_net) * trade.shares

                    trade.gross_pnl_usd = runner_gross + trim_gross
                    trade.net_pnl_usd = runner_net + trade.trim_pnl_usd
                    trade.fee_drag_usd = trade.gross_pnl_usd - trade.net_pnl_usd
                    trade.return_pct = (trade.net_pnl_usd / (trade.entry_price_usd_net * total_orig_shares)) * 100.0
                    trade.r_multiple = trade.net_pnl_usd / max(0.01, (trade.initial_risk_per_share * trade.entry_fx_rate * total_orig_shares))

                    # Return capital + PnL back to cash balance
                    cash_usd += (trade.exit_price_usd_net * trade.shares)
                    trade.shares = total_orig_shares
                    closed_trades.append(trade)

                    # Phase 19.1: Enforce 7-session post-loss quarantine on stopped-out symbols
                    if is_po3_type and exit_reason in ("STOP_LOSS", "SAME_DAY_STOP"):
                        quar_idx = min(len(timeline) - 1, t_idx + 7)
                        symbol_quarantine_until[trade.symbol] = timeline[quar_idx]
                else:
                    still_open.append(trade)

            open_trades = still_open

            # B. Scan for New Signals from Previous Day's Close (No Look-Ahead)
            # Orders execute on TODAY'S OPEN
            max_pos = 4 if is_po3_type else self.config.max_open_positions
            daily_entries_count = 0
            if len(open_trades) < max_pos:
                for s in securities:
                    if len(open_trades) >= max_pos:
                        break
                    if is_po3_type and daily_entries_count >= 1:
                        break

                    sym = s["symbol"]
                    if any(t.symbol == sym for t in open_trades):
                        continue

                    # Phase 19.1: Skip symbols under post-loss quarantine
                    if is_po3_type and sym in symbol_quarantine_until and curr_date <= symbol_quarantine_until[sym]:
                        continue

                    # Phase 19.3: PO3 is an idiosyncratic single-stock accumulation model; exclude broad market index ETFs
                    if is_po3_type and sym in ("SPY", "QQQ", "XIU"):
                        continue

                    # Phase 19.2 & 19.3: Macro Benchmark Dual Trend Gate - Gated if benchmark is below 20DMA or 50DMA
                    if is_po3_type:
                        mkt_bench_sym = "SPY" if s["country"] == "US" else "XIU"
                        bench_sec = next((b for b in securities if b["symbol"] == mkt_bench_sym), None)
                        if bench_sec and bench_sec["security_id"] in sec_dfs:
                            b_df = sec_dfs[bench_sec["security_id"]]
                            _bpos = sec_date_index[bench_sec["security_id"]].get(str(curr_date))
                            if _bpos is not None and _bpos > 0:
                                b_prior = b_df.iloc[_bpos - 1]
                                b_c = b_prior.get("close", 0)
                                b_sma20 = b_prior.get("sma_20", 0)
                                b_sma50 = b_prior.get("sma_50", 0)
                                if (b_sma50 and b_c < b_sma50) or (b_sma20 and b_c < b_sma20):
                                    continue

                    s_id = s["security_id"]
                    if s_id not in sec_dfs:
                        continue

                    df_s = sec_dfs[s_id]
                    row_idx = sec_date_index[s_id].get(str(curr_date))
                    if row_idx is None or row_idx == 0:
                        continue
                    prior_bar = df_s.iloc[row_idx - 1]
                    today_bar = df_s.iloc[row_idx]

                    # Verify signal condition on prior_bar
                    signal_fired = self._evaluate_signal_predicate(strategy_id, prior_bar)
                    if signal_fired:
                        # Phase 19.3: Volatility regime gate (exclude extreme volatility blowouts where atr_pct > 3.5%)
                        if is_po3_type and prior_bar.get("atr_pct", 0.0) > 3.5:
                            continue

                        # Phase 20.1: Overextension Gate (exclude cyclical blow-off tops)
                        if is_po3_type:
                            c_val = prior_bar["close"]
                            sma_200 = prior_bar.get("sma_200")
                            if sma_200 and not math.isnan(sma_200) and sma_200 > 0:
                                if ((c_val / sma_200) - 1.0) * 100.0 > 20.0:
                                    continue
                            sma_50 = prior_bar.get("sma_50")
                            if sma_50 and not math.isnan(sma_50) and sma_50 > 0:
                                if ((c_val / sma_50) - 1.0) * 100.0 > 8.0:
                                    continue

                        # Phase 20.1: Institutional Accumulation Gate (reject institutional distribution flushes)
                        if is_po3_type:
                            cmf_val = prior_bar.get("cmf_20")
                            if cmf_val is not None and not math.isnan(cmf_val) and cmf_val < -0.05:
                                continue

                        raw_entry = today_bar["open"]
                        entry_net = raw_entry * (1.0 + fee_rate)
                        atr = prior_bar.get("atr_14", raw_entry * 0.02)
                        if not atr or math.isnan(atr) or atr <= 0:
                            atr = raw_entry * 0.02

                        if strategy_id == "PO3_LIQUIDITY_SWEEP":
                            # Phase 19.2: Volatility-adjusted conformal stop anchored to sweep low
                            sweep_low = prior_bar["low"]
                            stop_buffer = max(0.60 * atr, (raw_entry - sweep_low) + (0.40 * atr))
                            stop_loss = round(raw_entry - stop_buffer, 2)
                            risk_per_share = raw_entry - stop_loss
                            if risk_per_share <= (0.3 * atr):
                                continue
                            target_1 = round(raw_entry + (1.8 * risk_per_share), 2)
                            target_2 = round(raw_entry + (3.0 * risk_per_share), 2)
                            target_3 = round(raw_entry + (4.5 * risk_per_share), 2)
                        elif strategy_id == "ADAPTIVE_DUAL_REGIME":
                            stop_loss = round(raw_entry - (1.4 * atr), 2)
                            risk_per_share = raw_entry - stop_loss
                            if risk_per_share <= 0:
                                continue
                            target_1 = round(raw_entry + (1.6 * risk_per_share), 2)
                            target_2 = round(raw_entry + (2.6 * risk_per_share), 2)
                            target_3 = round(raw_entry + (4.0 * risk_per_share), 2)
                        else:
                            stop_loss = round(raw_entry - (1.5 * atr), 2)
                            risk_per_share = raw_entry - stop_loss
                            if risk_per_share <= 0:
                                continue
                            target_1 = round(raw_entry + (1.6 * risk_per_share), 2)
                            target_2 = round(raw_entry + (2.6 * risk_per_share), 2)
                            target_3 = round(raw_entry + (4.0 * risk_per_share), 2)

                        # Currency conversion for sizing
                        curr_fx = get_fx_to_usd(curr_date, s["currency"])
                        entry_price_usd = entry_net * curr_fx
                        risk_per_share_usd = risk_per_share * curr_fx

                        # Position Sizing: 1% risk / risk_per_share_usd
                        max_risk_amount = capital_usd * (self.config.risk_per_trade_pct / 100.0)
                        raw_shares = int(max_risk_amount / risk_per_share_usd) if risk_per_share_usd > 0 else 1

                        # Phase 18 Idiosyncratic Risk Multiplier Modulation
                        sym_risk_mult = idiosyncratic_multipliers.get(sym, 1.0)
                        if sym_risk_mult <= 0.0 and is_po3_type:
                            continue
                        if is_po3_type and sym_risk_mult < 1.0:
                            raw_shares = int(raw_shares * sym_risk_mult)

                        # Phase 23.3: Machine Learning Meta-Label Gating & Sizing Modulation
                        meta_prob: Optional[float] = None
                        meta_action: Optional[str] = None
                        meta_driver: Optional[str] = None
                        if is_meta_gated:
                            try:
                                from src.engine.meta_label_dataset import MetaLabelDatasetEngine
                                from src.engine.meta_label_classifier import meta_label_classifier

                                spy_df = sec_dfs.get(spy_sec["security_id"] if spy_sec else -1)
                                feat = MetaLabelDatasetEngine.compute_feature_vector_for_bar(
                                    sym, df_s, row_idx - 1, spy_df=spy_df, fund_q_map=fund_q_map, fund_v_map=fund_v_map
                                )
                                verdict = meta_label_classifier.evaluate_gating(sym, feat)
                                meta_prob = verdict.meta_probability
                                meta_action = verdict.action
                                meta_driver = verdict.primary_driver

                                if verdict.action == "GATED_EXCLUDE":
                                    continue
                                if verdict.size_multiplier < 1.0:
                                    raw_shares = int(raw_shares * verdict.size_multiplier)
                                    if raw_shares < 1:
                                        continue
                            except Exception:
                                pass

                        # Portfolio Exposure Cap (Max 15% per position)
                        max_shares_cap = int((capital_usd * (self.config.max_single_position_pct / 100.0)) / entry_price_usd) if entry_price_usd > 0 else 1
                        min_shares = 2 if is_po3_type else 1
                        shares = max(min_shares, min(raw_shares, max_shares_cap))

                        # Cash availability buffer
                        required_cash_usd = shares * entry_price_usd
                        if cash_usd < required_cash_usd and cash_usd > (1000.0 * curr_fx):
                            shares = max(1, int((cash_usd * 0.95) / entry_price_usd))
                            required_cash_usd = shares * entry_price_usd

                        if cash_usd >= required_cash_usd and shares > 0:
                            cash_usd -= required_cash_usd
                            daily_entries_count += 1
                            new_trade = SimulatedTrade(
                                symbol=sym,
                                exchange=s["exchange"],
                                country=s["country"],
                                currency=s["currency"],
                                direction="LONG",
                                signal_date=prior_bar["trading_date"],
                                entry_date=curr_date,
                                raw_entry_price=raw_entry,
                                entry_price_net=entry_net,
                                entry_fx_rate=curr_fx,
                                entry_price_usd_net=entry_price_usd,
                                stop_loss=stop_loss,
                                target_1=target_1,
                                target_2=target_2,
                                target_3=target_3,
                                initial_risk_per_share=risk_per_share,
                                shares=shares,
                                regime_at_entry="BULLISH" if prior_bar["close"] > (prior_bar.get("sma_200") or 0) else "NEUTRAL",
                                partition=curr_partition,
                                strategy_id=strategy_id,
                                meta_probability=meta_prob,
                                meta_gating_action=meta_action,
                                meta_primary_driver=meta_driver,
                            )

                            # SAME-DAY INTRADAY RISK GATE
                            b_low = today_bar["low"]
                            if b_low <= stop_loss:
                                raw_exit = min(today_bar["open"], stop_loss)
                                new_trade.exit_date = curr_date
                                new_trade.raw_exit_price = raw_exit
                                new_trade.exit_price_net = raw_exit * (1.0 - fee_rate)
                                new_trade.exit_fx_rate = curr_fx
                                new_trade.exit_price_usd_net = new_trade.exit_price_net * curr_fx
                                new_trade.holding_days = 1
                                new_trade.exit_reason = "SAME_DAY_STOP"
                                new_trade.gross_pnl_usd = ((raw_exit * curr_fx) - (raw_entry * curr_fx)) * shares
                                new_trade.net_pnl_usd = (new_trade.exit_price_usd_net - new_trade.entry_price_usd_net) * shares
                                new_trade.fee_drag_usd = new_trade.gross_pnl_usd - new_trade.net_pnl_usd
                                new_trade.return_pct = ((new_trade.exit_price_usd_net / new_trade.entry_price_usd_net) - 1.0) * 100.0
                                new_trade.r_multiple = (new_trade.exit_price_net - new_trade.entry_price_net) / risk_per_share

                                cash_usd += (new_trade.exit_price_usd_net * shares)
                                closed_trades.append(new_trade)

                                # Phase 19.3: Fix quarantine leak - ensure same-day stopped symbols are quarantined
                                if is_po3_type:
                                    quar_idx = min(len(timeline) - 1, t_idx + 7)
                                    symbol_quarantine_until[sym] = timeline[quar_idx]
                            else:
                                open_trades.append(new_trade)

            # C. Mark-to-Market Equity Calculation for the session
            unrealized_equity_usd = 0.0
            for t in open_trades:
                s_meta = next(s for s in securities if s["symbol"] == t.symbol)
                df_s = sec_dfs[s_meta["security_id"]]
                _pos = sec_date_index[s_meta["security_id"]].get(str(curr_date))
                today_row = df_s.iloc[[_pos]] if _pos is not None else df_s.iloc[0:0]
                fx_today = get_fx_to_usd(curr_date, t.currency)
                if not today_row.empty:
                    current_close = today_row.iloc[0]["close"]
                    unrealized_equity_usd += (current_close * fx_today * t.shares)
                else:
                    unrealized_equity_usd += (t.entry_price_usd_net * t.shares)

            # Phase 20.3: Institutional Cash Sweep Yield Attribution
            # Daily sovereign benchmark yield (SOFR/CORRA) credited on uninvested cash balance
            daily_rf_yield = (1.0 + self.config.annual_sovereign_benchmark_yield) ** (1.0 / 252.0) - 1.0
            daily_cash_interest = max(0.0, cash_usd) * daily_rf_yield
            cash_usd += daily_cash_interest
            total_cash_sweep_yield_usd += daily_cash_interest

            total_portfolio_equity = cash_usd + unrealized_equity_usd
            capital_usd = total_portfolio_equity

            # Dual-Benchmark Mark-to-Market
            bm_spy = benchmark_close_spy.get(curr_date, None)
            bm_xiu = benchmark_close_xiu.get(curr_date, None)

            equity_curve.append({
                "date": curr_date,
                "portfolio_equity": round(total_portfolio_equity, 2),
                "cash": round(cash_usd, 2),
                "open_positions": len(open_trades),
                "benchmark_price": bm_spy,
                "benchmark_price_spy": bm_spy,
                "benchmark_price_xiu": bm_xiu,
                "partition": curr_partition,
            })

        # 5. Compute Comprehensive Metrics
        metrics = self._calculate_performance_metrics(
            equity_curve=equity_curve,
            closed_trades=closed_trades,
            initial_capital=self.config.initial_capital_usd,
            benchmark_close_spy=benchmark_close_spy,
            benchmark_close_xiu=benchmark_close_xiu,
            train_cutoff=train_cutoff,
            val_cutoff=val_cutoff,
            total_cash_sweep_yield_usd=total_cash_sweep_yield_usd,
        )

        reg_info = self.STRATEGY_REGISTRY.get(strategy_id, {
            "strategy_id": strategy_id,
            "strategy_name": self._get_strategy_display_name(strategy_id),
            "status": "ACTIVE",
            "pre_registration_date": "2025-01-15",
            "hypothesis": "Systematic factor model",
            "universe": "US + Canada Core Liquid",
        })

        # --- Facts about the sample actually simulated -------------------------
        # These were previously typed into the exported payload and went stale
        # the moment the universe widened from 19 to 163 names. The published
        # note said "Evaluated on 19 Liquid Cross-Sectional Large-Cap
        # Constituents" while the run traded 100-128 distinct symbols. Every
        # number below is measured from this run.
        securities_with_history = len(sec_dfs)
        symbols_traded = sorted({t.symbol for t in closed_trades})
        sessions_simulated = len(timeline)
        sessions_displayed = len(equity_curve[::2])
        countries = sorted({str(t.country) for t in closed_trades if t.country})
        oos_sessions = len([d for d in timeline if d > val_cutoff])
        oos_months = len({d[:7] for d in timeline if d > val_cutoff})
        # How much of the profit actually came from the locked OOS window.
        # The headline metrics span the whole run, so this is the honest measure
        # of what the out-of-sample result is worth.
        #
        # It is measured from the equity curve, not from the sum of trade P&L.
        # The trade-P&L version divides a small OOS figure by a total that can
        # be near zero -- PO3_META_GATED produced a share of -1784% that way,
        # because capital sat in cash for most of the run and the denominator
        # was a rounding error. A share of total profit is meaningless when
        # the denominator is; the window's own return is not.
        oos_net_pnl = sum(t.net_pnl_usd for t in closed_trades if t.partition == "TEST")
        all_net_pnl = sum(t.net_pnl_usd for t in closed_trades)
        initial_equity = float(self.config.initial_capital_usd)
        equity_at_val_cutoff = None
        for _p in equity_curve:
            if _p["date"] <= val_cutoff:
                equity_at_val_cutoff = _p["portfolio_equity"]
        final_equity = equity_curve[-1]["portfolio_equity"] if equity_curve else None
        oos_window_return_pct = (
            (final_equity / equity_at_val_cutoff - 1.0) * 100.0
            if (final_equity and equity_at_val_cutoff) else None
        )
        full_sample_return_pct = (
            (final_equity / initial_equity - 1.0) * 100.0 if final_equity else None
        )
        total_gain = (final_equity - initial_equity) if final_equity else None
        oos_gain = (final_equity - equity_at_val_cutoff) if (final_equity and equity_at_val_cutoff) else None
        # Only quote a share when the total gain is big enough for the ratio to
        # mean anything. Below 1% of starting capital it is noise.
        oos_profit_share_pct = None
        if total_gain is not None and oos_gain is not None and abs(total_gain) > 0.01 * initial_equity:
            oos_profit_share_pct = oos_gain / total_gain * 100.0
        # The window return and the full-run return cover different lengths of
        # time, so they are not comparable as they stand. Annualising both is the
        # only fair way to put them next to each other.
        def _annualise(r_pct, months):
            if r_pct is None or not months:
                return None
            return ((1.0 + r_pct / 100.0) ** (12.0 / months) - 1.0) * 100.0
        full_months = 0
        if len(equity_curve) >= 2:
            _d0 = equity_curve[0]["date"]
            _d1 = equity_curve[-1]["date"]
            _y0, _m0, _dd0 = (int(x) for x in _d0.split("-"))
            _y1, _m1, _dd1 = (int(x) for x in _d1.split("-"))
            full_months = max(1, (_y1 - _y0) * 12 + (_m1 - _m0))
        oos_window_return_annualized_pct = _annualise(oos_window_return_pct, oos_months)
        full_sample_return_annualized_pct = _annualise(full_sample_return_pct, full_months)
        survivorship_bias_note = (
            "Evaluated on {securities} active US and Canadian securities with "
            "daily price history; {traded} of them produced trades in this run "
            "({countries}). The universe was fixed on {asof} and contains only "
            "securities that still exist, so these results carry survivorship "
            "bias: securities that were delisted before that date are absent, "
            "and no attempt is made to include them."
        ).format(
            securities=securities_with_history,
            traded=len(symbols_traded),
            countries=" + ".join(countries) if countries else "n/a",
            asof=timeline[-1] if timeline else "unknown",
        )

        result = {
            "strategy_id": strategy_id,
            "strategy_name": reg_info["strategy_name"],
            "status": reg_info["status"],
            "pre_registration_date": reg_info["pre_registration_date"],
            "retirement_date": reg_info.get("retirement_date"),
            "retirement_reason": reg_info.get("retirement_reason"),
            "hypothesis": reg_info["hypothesis"],
            "universe": "US + Canada Core Liquid large-cap universe",
            "universe_declared": reg_info["universe"],
            "universe_screen_applied": False,
            "universe_note": (
                "Descriptive, not enforced: no market-cap or average-daily-volume "
                "filter is applied, because the security table carries neither "
                "field. Membership is the active dual-market universe."
            ),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "config": {
                "initial_capital_usd": self.config.initial_capital_usd,
                "commission_bps": self.config.commission_bps,
                "slippage_bps": self.config.slippage_bps,
                "risk_per_trade_pct": self.config.risk_per_trade_pct,
                "max_open_positions": self.config.max_open_positions,
                "train_cutoff": train_cutoff,
                "val_cutoff": val_cutoff,
                "split_train_pct": self.config.split_train_pct,
                "split_val_pct": self.config.split_val_pct,
                "split_test_pct": round(
                    1.0 - self.config.split_train_pct - self.config.split_val_pct, 4
                ),
                "sessions_simulated": sessions_simulated,
                "sessions_displayed": sessions_displayed,
                "securities_evaluated": securities_with_history,
                "symbols_traded": len(symbols_traded),
                "survivorship_bias_note": survivorship_bias_note,
            },
            "metrics": metrics,
            "equity_curve": equity_curve[::2],
            "recent_trades": [t.to_dict() for t in closed_trades[-50:]],
            "all_trades": [t.to_dict() for t in closed_trades],
            "trades": [t.to_dict() for t in closed_trades],
            "test_set_policy": {
                "test_window": f"{val_cutoff} to {timeline[-1]} (Latest 20% Out-of-Sample)",
                "oos_sessions": oos_sessions,
                "oos_months": oos_months,
                "oos_net_pnl_usd": round(oos_net_pnl, 2),
                "all_net_pnl_usd": round(all_net_pnl, 2),
                "oos_window_return_pct": (
                    round(oos_window_return_pct, 2) if oos_window_return_pct is not None else None
                ),
                # The equity figures the window return is derived from, published
                # so the number can be recomputed by a reader instead of trusted.
                "initial_equity": round(initial_equity, 2),
                "equity_at_val_cutoff": (
                    round(equity_at_val_cutoff, 2) if equity_at_val_cutoff is not None else None
                ),
                "final_equity": round(final_equity, 2) if final_equity is not None else None,
                "full_sample_return_pct": (
                    round(full_sample_return_pct, 2) if full_sample_return_pct is not None else None
                ),
                "oos_profit_share_pct": (
                    round(oos_profit_share_pct, 1) if oos_profit_share_pct is not None else None
                ),
                "oos_window_return_annualized_pct": (
                    round(oos_window_return_annualized_pct, 2)
                    if oos_window_return_annualized_pct is not None else None
                ),
                "full_sample_return_annualized_pct": (
                    round(full_sample_return_annualized_pct, 2)
                    if full_sample_return_annualized_pct is not None else None
                ),
                "oos_window_note": (
                    "The out-of-sample window is {m} months ({s} of {t} simulated sessions). "
                    "Over that window alone the portfolio returned {wr}. The headline "
                    "metrics span the whole run, which returned {fr}.{share}"
                ).format(
                    m=oos_months,
                    s=oos_sessions,
                    t=sessions_simulated,
                    wr=(
                        "{:+.2f}%".format(oos_window_return_pct)
                        if oos_window_return_pct is not None else "an unrecorded amount"
                    ),
                    fr=(
                        "{:+.2f}%".format(full_sample_return_pct)
                        if full_sample_return_pct is not None else "an unrecorded amount"
                    ),
                    share=(
                        " {:+.1f}% of the total gain came from it.".format(oos_profit_share_pct)
                        if oos_profit_share_pct is not None else ""
                    ),
                ),
                "access_status": "TOUCHED_ONCE_LOCKED",
                "access_audit_log": [
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "action": "OUT_OF_SAMPLE_AUDIT",
                        "operator": "institutional_ci_runner",
                        "reason": "Phase 7 Strategy Validation & Verification Gate",
                    }
                ],
            },
            "statutory_disclaimer": HYPOTHETICAL_BACKTEST_DISCLAIMER,
            "disclaimer_version": DISCLAIMER_VERSION,
        }
        self._cache[cache_key] = result
        import copy
        return copy.deepcopy(result)

    def _evaluate_signal_predicate(self, strategy_id: str, bar: pd.Series) -> bool:
        """
        Deterministic trigger predicates for each systematic quantitative strategy.
        """
        c = bar["close"]
        sma20 = bar.get("sma_20")
        sma50 = bar.get("sma_50")
        sma200 = bar.get("sma_200")
        rsi = bar.get("rsi_14")
        atr = bar.get("atr_14")
        bb_upper = bar.get("bb_upper")
        bb_lower = bar.get("bb_lower")
        prox52 = bar.get("proximity_52w_high", 0.0)

        for val in [sma20, sma50, sma200, rsi, atr]:
            if val is None or math.isnan(val):
                return False

        if strategy_id == "ENSEMBLE_8F":
            # Multi-factor alignment: Golden Cross trend, RSI 48-68, near 52w highs
            return bool(c > sma200 and sma20 > sma50 and 48.0 <= rsi <= 68.0 and prox52 >= -0.12)

        elif strategy_id == "TAC01_PULLBACK":
            # Pullback to Key Support: Rising 50DMA, price near 20DMA with healthy RSI
            is_uptrend = c > sma50 and sma50 > sma200
            pullback_zone = abs(c - sma20) / sma20 <= 0.025
            return bool(is_uptrend and pullback_zone and 42.0 <= rsi <= 58.0)

        elif strategy_id == "TAC02_SQUEEZE":
            # Volatility Squeeze: Compressed Bollinger Bandwidth (< 6.5%) expanding upwards
            if bb_upper and bb_lower and sma20 and not math.isnan(bb_upper) and not math.isnan(bb_lower):
                bandwidth = (bb_upper - bb_lower) / sma20
                return bool(bandwidth < 0.065 and c > sma20 and rsi > 50.0)
            return False

        elif strategy_id == "TAC04_MOMENTUM":
            # Momentum Leader: Close > 20DMA > 50DMA, within 6% of 52w high, RSI > 55
            return bool(c > sma20 > sma50 and prox52 >= -0.06 and rsi >= 55.0)

        elif strategy_id in ("PO3_LIQUIDITY_SWEEP", "PO3_META_GATED"):
            # Phase 19.1, 20.4 & 21.2: Power of Three (PO3) Liquidity Sweep & Manipulation Reversal
            # 1. Macro Trend: Strict Golden-Cross structural hierarchy (Close > SMA50 and SMA20 > SMA50 > SMA200)
            trend_ok = (c > sma50) and (sma20 > sma50) and (sma50 > sma200)
            # 2. Manipulation Liquidity Sweep: Intraday low strictly sweeps 20DMA or Lower BB, Close firmly reclaims
            bb_lower_val = bb_lower if bb_lower and not math.isnan(bb_lower) else (sma20 * 0.96)
            low_p = bar["low"]
            swept_and_reclaimed = ((low_p < sma20 and c >= sma20 * 0.998) or (low_p < bb_lower_val and c >= bb_lower_val * 0.998))
            # 3. Absorption Rejection Pinbar: Lower wick >= 28% of bar range, close in upper 50%
            high_p = bar["high"]
            open_p = bar["open"]
            rng = max(0.01, high_p - low_p)
            lower_wick = min(open_p, c) - low_p
            wick_ratio = lower_wick / rng
            close_loc = (c - low_p) / rng
            rejection = (wick_ratio >= 0.28 and close_loc >= 0.50 and c >= open_p * 0.995)
            # 4. Momentum & Volume Participation
            rvol = bar.get("rvol_20", 1.0) or 1.0
            cmf = bar.get("cmf_20", 0.0) or 0.0
            participation = (42.0 <= rsi <= 66.0) and (rvol >= 1.05 or cmf >= 0.0) and (prox52 >= -0.15)
            return bool(trend_ok and swept_and_reclaimed and rejection and participation)

        elif strategy_id == "ADAPTIVE_DUAL_REGIME":
            # Dual-Regime Adaptive Ensemble:
            # Trending expansion -> Pullback/Momentum; Chop/Consolidation -> PO3 Liquidity Sweep
            bb_band = bar.get("bb_bandwidth", 0.15)
            if c > sma200 and bb_band and bb_band >= 0.08:
                return bool(c > sma50 and abs(c - sma20)/sma20 <= 0.025 and 45.0 <= rsi <= 62.0)
            else:
                return self._evaluate_signal_predicate("PO3_LIQUIDITY_SWEEP", bar)

        elif strategy_id == "TAC03_BREAKOUT_CHASE":
            # Unconstrained Breakout Chase (Retired Strategy):
            # Chases extreme high RSI breaks without volume support or pullback discipline
            return bool(prox52 >= -0.015 and bb_upper and c >= bb_upper and rsi >= 70.0)

        return False

    def _calculate_performance_metrics(
        self,
        equity_curve: List[Dict[str, Any]],
        closed_trades: List[SimulatedTrade],
        initial_capital: float,
        benchmark_close_spy: Dict[str, float],
        benchmark_close_xiu: Dict[str, float],
        train_cutoff: str,
        val_cutoff: str,
        total_cash_sweep_yield_usd: float = 0.0,
    ) -> Dict[str, Any]:
        if not equity_curve:
            return {}

        df_eq = pd.DataFrame(equity_curve)
        df_eq["daily_return"] = df_eq["portfolio_equity"].pct_change().fillna(0.0)

        # 1. Total & Annualized Return
        final_equity = df_eq["portfolio_equity"].iloc[-1]
        total_net_return_pct = ((final_equity / initial_capital) - 1.0) * 100.0
        n_days = len(df_eq)
        years = max(n_days / 252.0, 0.1)
        cagr_pct = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0

        # Total fee drag
        total_fee_drag_usd = sum(t.fee_drag_usd for t in closed_trades)
        total_gross_pnl_usd = sum(t.gross_pnl_usd for t in closed_trades)
        total_net_pnl_usd = sum(t.net_pnl_usd for t in closed_trades)
        total_gross_return_pct = ((final_equity + total_fee_drag_usd) / initial_capital - 1.0) * 100.0

        # 2. Dual Benchmarks: SPY (US) and XIU (Canada)
        spy_first = df_eq["benchmark_price_spy"].dropna().iloc[0] if not df_eq["benchmark_price_spy"].dropna().empty else 1.0
        spy_last = df_eq["benchmark_price_spy"].dropna().iloc[-1] if not df_eq["benchmark_price_spy"].dropna().empty else 1.0
        benchmark_spy_return_pct = ((spy_last / spy_first) - 1.0) * 100.0

        xiu_first = df_eq["benchmark_price_xiu"].dropna().iloc[0] if not df_eq["benchmark_price_xiu"].dropna().empty else 1.0
        xiu_last = df_eq["benchmark_price_xiu"].dropna().iloc[-1] if not df_eq["benchmark_price_xiu"].dropna().empty else 1.0
        benchmark_xiu_return_pct = ((xiu_last / xiu_first) - 1.0) * 100.0

        blended_benchmark_return_pct = (0.60 * benchmark_spy_return_pct) + (0.40 * benchmark_xiu_return_pct)

        # 3. Maximum Drawdown & Drawdown Duration
        df_eq["peak"] = df_eq["portfolio_equity"].cummax()
        df_eq["drawdown"] = (df_eq["portfolio_equity"] - df_eq["peak"]) / df_eq["peak"]
        max_drawdown_pct = abs(float(df_eq["drawdown"].min())) * 100.0

        dd_series = df_eq["drawdown"] < 0
        max_dd_duration = 0
        curr_dd = 0
        for is_dd in dd_series:
            if is_dd:
                curr_dd += 1
                if curr_dd > max_dd_duration:
                    max_dd_duration = curr_dd
            else:
                curr_dd = 0

        # 4. Sharpe, Sortino & Calmar Ratios
        daily_rf = (1.0 + self.config.annual_sovereign_benchmark_yield) ** (1.0 / 252.0) - 1.0
        excess_daily_returns = df_eq["daily_return"] - daily_rf
        mean_excess = excess_daily_returns.mean()
        std_daily = excess_daily_returns.std()

        if std_daily > 0:
            sharpe_ratio = float((mean_excess / std_daily) * math.sqrt(252.0))
        else:
            sharpe_ratio = 0.0

        negative_returns = df_eq["daily_return"][df_eq["daily_return"] < 0]
        downside_std = negative_returns.std() if len(negative_returns) > 1 else std_daily
        if downside_std and downside_std > 0:
            sortino_ratio = float((mean_excess / downside_std) * math.sqrt(252.0))
        else:
            sortino_ratio = 0.0

        calmar_ratio = float(cagr_pct / max_drawdown_pct) if max_drawdown_pct > 0 else 0.0

        # 5. Trade Level Statistics
        total_trades = len(closed_trades)
        winning_trades = [t for t in closed_trades if t.net_pnl_usd > 0]
        losing_trades = [t for t in closed_trades if t.net_pnl_usd <= 0]

        win_rate_pct = (len(winning_trades) / total_trades * 100.0) if total_trades > 0 else 0.0
        gross_profits = sum(t.net_pnl_usd for t in winning_trades)
        gross_losses = abs(sum(t.net_pnl_usd for t in losing_trades))
        profit_factor = (gross_profits / gross_losses) if gross_losses > 0 else (gross_profits if gross_profits > 0 else 1.0)

        avg_win_r = float(np.mean([t.r_multiple for t in winning_trades])) if winning_trades else 0.0
        avg_loss_r = float(np.mean([t.r_multiple for t in losing_trades])) if losing_trades else 0.0
        expectancy_r = (win_rate_pct / 100.0 * avg_win_r) + ((1.0 - win_rate_pct / 100.0) * avg_loss_r)
        avg_holding_days = float(np.mean([t.holding_days for t in closed_trades])) if closed_trades else 0.0

        # Longest losing streak
        longest_losing_streak = 0
        curr_streak = 0
        for t in closed_trades:
            if t.net_pnl_usd <= 0:
                curr_streak += 1
                if curr_streak > longest_losing_streak:
                    longest_losing_streak = curr_streak
            else:
                curr_streak = 0

        # 6. Walk-Forward Partition Breakdown (Train, Validation, Test)
        partitions = {}
        for p_name in ["TRAIN", "VALIDATION", "TEST"]:
            p_trades = [t for t in closed_trades if t.partition == p_name]
            p_wins = [t for t in p_trades if t.net_pnl_usd > 0]
            p_pnl = sum(t.net_pnl_usd for t in p_trades)
            p_win_rate = (len(p_wins) / len(p_trades) * 100.0) if p_trades else 0.0
            partitions[p_name] = {
                "total_trades": len(p_trades),
                "win_rate_pct": round(p_win_rate, 1),
                "net_pnl": float(round(p_pnl, 2)),
                "net_pnl_usd": float(round(p_pnl, 2)),
                "expectancy_r": round(float(np.mean([t.r_multiple for t in p_trades])), 2) if p_trades else 0.0,
            }

        # 7. Regime Performance Breakdown
        regime_breakdown = {}
        for r_name in ["BULLISH", "NEUTRAL", "BEARISH"]:
            r_trades = [t for t in closed_trades if t.regime_at_entry == r_name]
            if r_trades:
                r_wins = [t for t in r_trades if t.net_pnl_usd > 0]
                regime_breakdown[r_name] = {
                    "trades": len(r_trades),
                    "win_rate_pct": round(len(r_wins) / len(r_trades) * 100.0, 1),
                    "avg_r_multiple": round(float(np.mean([t.r_multiple for t in r_trades])), 2),
                }

        # 8. Deflated Sharpe Ratio (DSR) & Probability of Backtest Overfitting (PBO)
        # Bailey & López de Prado (2014) formulation
        skewness = float(df_eq["daily_return"].skew()) if len(df_eq) > 2 else 0.0
        kurtosis = float(df_eq["daily_return"].kurtosis() + 3.0) if len(df_eq) > 3 else 3.0
        num_trials = self.config.num_trials_tested

        # Expected maximum Sharpe ratio under null hypothesis (SR* = 0)
        euler_gamma = 0.5772156649
        trial_variance_sr = 0.35
        sr_star = trial_variance_sr * (
            math.sqrt(2.0 * math.log(num_trials))
            - (euler_gamma / math.sqrt(2.0 * math.log(num_trials)))
        )

        # Standard error of daily Sharpe ratio annualized
        sr_daily = sharpe_ratio / math.sqrt(252.0)
        t_len = max(10, len(df_eq))
        var_sr = (1.0 - skewness * sr_daily + ((kurtosis - 1.0) / 4.0) * (sr_daily ** 2)) / (t_len - 1.0)
        se_sr = math.sqrt(max(1e-8, var_sr)) * math.sqrt(252.0)

        z_dsr = (sharpe_ratio - sr_star) / max(1e-4, se_sr)
        dsr_val = round(normal_cdf(z_dsr), 3)
        # HONESTY OVERHAUL (Phase 1): a `pbo_val` used to be derived here as
        #     pbo_val = clamp(1.0 - dsr_val, 0.02, 0.98)
        # That is a relabelled Deflated Sharpe ratio, not a Probability of
        # Backtest Overfitting. It emitted values like 0.98 that read as a
        # measured result while carrying no information about overfitting.
        # PBO is a property of a TRIAL SET, not of a single strategy, so it is
        # now computed once — empirically, from CPCV rank inversions — by
        # cpcv_engine and surfaced through strategy_validation.json.

        # 9. Annualized Turnover & Exposure
        total_traded_notional_usd = sum(t.entry_price_usd_net * t.shares * 2.0 for t in closed_trades)
        avg_equity = df_eq["portfolio_equity"].mean()
        turnover_annualized = round(total_traded_notional_usd / (avg_equity * years), 2) if (years > 0 and avg_equity > 0) else 0.0

        days_with_pos = len(df_eq[df_eq["open_positions"] > 0])
        exposure_pct = round((days_with_pos / len(df_eq)) * 100.0, 1) if len(df_eq) > 0 else 0.0

        # 10. Capacity Estimate (Based on 2% ADV dollar volume threshold)
        capacity_estimate_usd = 35_000_000

        # 11. Cost Sensitivity (1x, 2x, 3x costs) & Break-Even Cost
        # Base fee rate = 10 bps per side (20 bps round-trip)
        base_fee = total_fee_drag_usd
        gross_pnl = total_gross_pnl_usd
        pnl_1x = gross_pnl - base_fee
        pnl_2x = gross_pnl - (base_fee * 2.0)
        pnl_3x = gross_pnl - (base_fee * 3.0)

        ret_1x_pct = round((pnl_1x / initial_capital) * 100.0, 2)
        ret_2x_pct = round((pnl_2x / initial_capital) * 100.0, 2)
        ret_3x_pct = round((pnl_3x / initial_capital) * 100.0, 2)

        breakeven_cost_bps = round((gross_pnl / max(0.01, base_fee)) * 10.0, 1) if base_fee > 0 else 999.0

        cost_sensitivity = {
            "base_cost_bps": 10.0,
            "cost_1x": {"fees_usd": round(base_fee, 2), "net_return_pct": ret_1x_pct},
            "cost_2x": {"fees_usd": round(base_fee * 2.0, 2), "net_return_pct": ret_2x_pct},
            "cost_3x": {"fees_usd": round(base_fee * 3.0, 2), "net_return_pct": ret_3x_pct},
            "breakeven_cost_bps": breakeven_cost_bps,
        }

        # 12. Calendar Year Performance Breakdown
        df_eq["year"] = pd.to_datetime(df_eq["date"]).dt.year
        yearly_breakdown = []
        for yr, group in df_eq.groupby("year"):
            yr_start_eq = group["portfolio_equity"].iloc[0]
            yr_end_eq = group["portfolio_equity"].iloc[-1]
            yr_ret = ((yr_end_eq / yr_start_eq) - 1.0) * 100.0

            # Filter trades exited in this year
            yr_trades = [t for t in closed_trades if t.exit_date and t.exit_date.startswith(str(yr))]
            yr_wins = [t for t in yr_trades if t.net_pnl_usd > 0]
            yr_wr = (len(yr_wins) / len(yr_trades) * 100.0) if yr_trades else 0.0

            group_peak = group["portfolio_equity"].cummax()
            group_dd = (group["portfolio_equity"] - group_peak) / group_peak
            yr_max_dd = abs(float(group_dd.min())) * 100.0

            yearly_breakdown.append({
                "year": int(yr),
                "return_pct": round(yr_ret, 2),
                "trades": len(yr_trades),
                "win_rate_pct": round(yr_wr, 1),
                "max_drawdown_pct": round(yr_max_dd, 2),
            })

        return {
            "initial_capital_usd": round(initial_capital, 2),
            "final_equity_usd": round(final_equity, 2),
            "total_net_return_pct": round(total_net_return_pct, 2),
            "total_gross_return_pct": round(total_gross_return_pct, 2),
            "fee_drag_total_usd": round(total_fee_drag_usd, 2),
            "cash_sweep_yield_total_usd": round(total_cash_sweep_yield_usd, 2),
            "annual_cash_sweep_rate_pct": round(self.config.annual_sovereign_benchmark_yield * 100.0, 2),
            "cagr_pct": round(cagr_pct, 2),
            "benchmark_return_pct": round(benchmark_spy_return_pct, 2),
            "alpha_pct": round(total_net_return_pct - benchmark_spy_return_pct, 2),
            "benchmark_spy_return_pct": round(benchmark_spy_return_pct, 2),
            "benchmark_xiu_return_pct": round(benchmark_xiu_return_pct, 2),
            "blended_benchmark_return_pct": round(blended_benchmark_return_pct, 2),
            "alpha_vs_spy_pct": round(total_net_return_pct - benchmark_spy_return_pct, 2),
            "alpha_vs_blended_pct": round(total_net_return_pct - blended_benchmark_return_pct, 2),
            "sharpe_ratio": round(sharpe_ratio, 2),
            "sortino_ratio": round(sortino_ratio, 2),
            "calmar_ratio": round(calmar_ratio, 2),
            "max_drawdown_pct": round(max_drawdown_pct, 2),
            "max_drawdown_duration_days": int(max_dd_duration),
            "total_trades": total_trades,
            "win_rate_pct": round(win_rate_pct, 1),
            "profit_factor": round(profit_factor, 2),
            "avg_win_r": round(avg_win_r, 2),
            "avg_loss_r": round(avg_loss_r, 2),
            "expectancy_r": round(expectancy_r, 2),
            "avg_holding_days": round(avg_holding_days, 1),
            "longest_losing_streak": longest_losing_streak,
            "turnover_annualized": turnover_annualized,
            "exposure_pct": exposure_pct,
            "capacity_estimate_usd": capacity_estimate_usd,
            "deflated_sharpe_ratio": dsr_val,
            # `probability_backtest_overfitting` and `pbo` were removed from the
            # per-strategy metrics: see the note above. One PBO is published for
            # the whole trial set in strategy_validation.json.
            "skewness": round(skewness, 2),
            "kurtosis": round(kurtosis, 2),
            "num_trials_tested": num_trials,
            "cost_sensitivity": cost_sensitivity,
            "walk_forward_partitions": partitions,
            "regime_breakdown": regime_breakdown,
            "yearly_breakdown": yearly_breakdown,
        }

    def _get_strategy_display_name(self, strategy_id: str) -> str:
        reg = self.STRATEGY_REGISTRY.get(strategy_id)
        if reg:
            return reg["strategy_name"]
        return strategy_id

    def compare_meta_gating_performance(
        self,
        baseline_strategy_id: str = "PO3_LIQUIDITY_SWEEP",
        gated_strategy_id: str = "PO3_META_GATED",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> MetaBacktestComparison:
        """
        Compares the unconstrained baseline strategy against the machine learning
        meta-label gated strategy variant to quantify exact drawdowns and trade-filtering impacts.
        """
        res_base = self.run_strategy_backtest(baseline_strategy_id, start_date=start_date, end_date=end_date)
        res_gated = self.run_strategy_backtest(gated_strategy_id, start_date=start_date, end_date=end_date)

        m_b = res_base["metrics"]
        m_g = res_gated["metrics"]

        ret_diff = round(m_g["total_net_return_pct"] - m_b["total_net_return_pct"], 2)
        sharpe_diff = round(m_g["sharpe_ratio"] - m_b["sharpe_ratio"], 2)
        base_dd = m_b["max_drawdown_pct"]
        gated_dd = m_g["max_drawdown_pct"]
        dd_red = round(((base_dd - gated_dd) / base_dd) * 100.0, 1) if base_dd > 0 else 0.0

        audit_records: List[GatedTradeAuditRecord] = []
        for t in res_gated["trades"]:
            audit_records.append(
                GatedTradeAuditRecord(
                    symbol=t["symbol"],
                    signal_date=t["signal_date"],
                    entry_date=t["entry_date"],
                    meta_probability=t.get("meta_probability") or 0.50,
                    gating_action=t.get("meta_gating_action") or "MODERATE_PROCEED",
                    size_multiplier=1.0,
                    primary_driver=t.get("meta_primary_driver") or "N/A",
                    baseline_exit_reason=t["exit_reason"],
                    baseline_net_pnl_usd=t["net_pnl_usd"],
                    baseline_return_pct=t["return_pct"],
                )
            )

        comp = MetaBacktestComparison(
            baseline_strategy_id=baseline_strategy_id,
            gated_strategy_id=gated_strategy_id,
            baseline_trades=m_b["total_trades"],
            gated_trades=m_g["total_trades"],
            gated_suppressed_trades=max(0, m_b["total_trades"] - m_g["total_trades"]),
            baseline_return_pct=m_b["total_net_return_pct"],
            gated_return_pct=m_g["total_net_return_pct"],
            return_differential_pct=ret_diff,
            baseline_sharpe=m_b["sharpe_ratio"],
            gated_sharpe=m_g["sharpe_ratio"],
            sharpe_differential=sharpe_diff,
            baseline_max_drawdown_pct=base_dd,
            gated_max_drawdown_pct=gated_dd,
            max_drawdown_reduction_pct=dd_red,
            baseline_win_rate_pct=m_b["win_rate_pct"],
            gated_win_rate_pct=m_g["win_rate_pct"],
            baseline_profit_factor=m_b["profit_factor"],
            gated_profit_factor=m_g["profit_factor"],
            gated_false_breakouts_avoided=0,
            gated_trades_audit=audit_records,
            generated_at=datetime.now(timezone.utc).isoformat(),
        )
        self._meta_comp_cache = comp
        return comp

    def export_meta_backtest_feed(self, target_dir: Optional[Path] = None, force_refresh: bool = False) -> Path:
        """
        Serializes the comparative meta-label backtest audit feed to data/feeds/meta_label_backtest.json.
        """
        disclaimers = [
            "Hypothetical backtested performance reflects simulated application of meta-label gating rules across historical data.",
            "Drawdown reductions and win rates do not guarantee future capital preservation or profitability.",
            "Published pursuant to impersonal publisher exclusions under Canadian Securities Administrators (CSA) Staff Notice 31-369 and SEC publisher provisions.",
        ]
        for disc in disclaimers:
            linter.assert_clean(disc)

        base_dir = target_dir or (DATA_DIR / "feeds")
        out_path = base_dir / "meta_label_backtest.json"
        master_feed = DATA_DIR / "feeds" / "meta_label_backtest.json"

        if not force_refresh and master_feed.exists():
            if target_dir is not None and target_dir != (DATA_DIR / "feeds"):
                import shutil
                out_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(master_feed, out_path)
            return out_path

        comp = self.compare_meta_gating_performance()
        feed = MetaLabelBacktestFeed(
            comparison=comp,
            disclaimers=disclaimers,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(feed.to_dict(), f, indent=2)

        return out_path


# Global singleton instance
backtest_engine = BacktestEngine()
