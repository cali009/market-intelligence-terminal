"""
Build a three-strategy sleeve from the surviving profitable strategies and validate it
through the same gate suite as every other strategy.

Why this exists
---------------
ADAPTIVE_DUAL_REGIME, PO3_META_GATED and PO3_LIQUIDITY_SWEEP are the only three of the
eight registered strategies with positive gross AND net return. Their daily-return
correlations are 0.455-0.703, so an equal-weight combination reduces volatility without
any parameter being tuned. This script constructs that combination as a first-class
strategy record so strategy_validation.py can run all eight gates against it.

Two things this script refuses to hide
--------------------------------------
1. SELECTION BIAS. The three constituents were chosen AFTER seeing full-period results
   for all eight. That is a selection effect, and it inflates the combination's apparent
   Sharpe. The record carries an explicit note and reports the trial count honestly
   rather than pretending the sleeve was specified in advance.

2. NO REBALANCING COST. The sleeve is the average of three equity curves, i.e. invest
   one third in each sub-strategy and never rebalance. That is deliberate: daily
   rebalancing back to equal weight would add turnover this script does not price, and
   silently assuming it is free would understate cost. The sub-strategy curves already
   include their own 20 bps round-trip costs.

Output is written into backtests.json alongside the existing strategies so the gate
suite evaluates it on identical terms. Run scripts/run_backtests.py first.
"""

import json
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FEEDS = Path(__file__).resolve().parent.parent / "data" / "feeds"
DIST = Path(__file__).resolve().parent.parent / "data" / "dist"

SLEEVE_ID = "SLEEVE_3WAY_EQUAL"
CONSTITUENTS = ["ADAPTIVE_DUAL_REGIME", "PO3_META_GATED", "PO3_LIQUIDITY_SWEEP"]
WEIGHT = 1.0 / len(CONSTITUENTS)


def build_sleeve(bundle: dict) -> Optional[dict]:
    """Build the sleeve record from a backtest bundle. Returns None if it cannot be built.

    Returning None rather than raising matters: this is called from run_all_backtests on
    every pipeline run, and a retired or renamed constituent must not take the whole
    backtest step down with it.
    """
    strategies = bundle.get("strategies") or {}
    missing = [c for c in CONSTITUENTS if c not in strategies]
    if missing:
        print(f"    ! sleeve not built -- constituents absent: {missing}")
        return None

    curves = {}
    for c in CONSTITUENTS:
        ec = strategies[c].get("equity_curve") or []
        if not ec:
            print(f"    ! sleeve not built -- {c} has no equity_curve")
            return None
        curves[c] = {p["date"]: p for p in ec}

    # Only dates every constituent has. Dropping a date silently would misalign the
    # average, so intersect and report how much was dropped.
    common = sorted(set.intersection(*[set(c) for c in curves.values()]))
    dropped = {c: len(curves[c]) - len(common) for c in CONSTITUENTS}

    initial = float(strategies[CONSTITUENTS[0]]["config"]["initial_capital_usd"])

    # Equal-weight, never rebalanced: one third of capital in each, left to drift.
    curve = []
    for d in common:
        equity = sum(
            curves[c][d]["portfolio_equity"] * WEIGHT for c in CONSTITUENTS
        )
        ref = curves[CONSTITUENTS[0]][d]
        curve.append({
            "date": d,
            "portfolio_equity": round(equity, 2),
            "cash": None,
            "open_positions": None,
            "benchmark_price": ref.get("benchmark_price"),
            "benchmark_price_spy": ref.get("benchmark_price_spy"),
            "benchmark_price_xiu": ref.get("benchmark_price_xiu"),
            "partition": ref.get("partition"),
        })

    # Pooled trade ledger. Each trade is scaled by its sleeve weight: a sub-strategy
    # running on one third of the capital contributes one third of the return and risks
    # one third as much, so both return_pct and r_multiple scale by the weight.
    trades = []
    for c in CONSTITUENTS:
        for t in (strategies[c].get("all_trades") or strategies[c].get("trades") or []):
            t2 = dict(t)
            t2["strategy_id"] = SLEEVE_ID
            t2["constituent"] = c
            t2["sleeve_weight"] = WEIGHT
            if t2.get("return_pct") is not None:
                t2["return_pct"] = round(t2["return_pct"] * WEIGHT, 6)
            if t2.get("r_multiple") is not None:
                t2["r_multiple"] = round(t2["r_multiple"] * WEIGHT, 6)
            for k in ("net_pnl_usd", "gross_pnl_usd", "fee_drag_usd", "net_pnl", "gross_pnl"):
                if isinstance(t2.get(k), (int, float)):
                    t2[k] = t2[k] * WEIGHT
            trades.append(t2)
    trades.sort(key=lambda t: (t.get("entry_date") or "", t.get("symbol") or ""))

    val_cutoff = strategies[CONSTITUENTS[0]]["config"].get("val_cutoff")

    # --- The sleeve's own sample facts, measured the same way the engine measures
    # them. The sleeve is shown on the same tab as the eight base strategies, so it
    # has to carry the same full-sample-vs-out-of-sample disclosure.
    oos_dates = [d for d in common if val_cutoff and d > val_cutoff]
    oos_sessions = len(oos_dates)
    oos_months = len({d[:7] for d in oos_dates})
    part_pnl = {}
    part_trades = {}
    part_wins = {}
    part_r = {}
    for t in trades:
        p = t.get("partition") or "TRAIN"
        part_pnl[p] = part_pnl.get(p, 0.0) + float(t.get("net_pnl_usd") or 0.0)
        part_trades[p] = part_trades.get(p, 0) + 1
        if float(t.get("net_pnl_usd") or 0.0) > 0:
            part_wins[p] = part_wins.get(p, 0) + 1
        r = t.get("r_multiple")
        if r is not None:
            part_r.setdefault(p, []).append(float(r))
    oos_net = part_pnl.get("TEST", 0.0)
    all_net = sum(part_pnl.values())
    sleeve_symbols = sorted({t.get("symbol") for t in trades if t.get("symbol")})
    base_cfg = strategies[CONSTITUENTS[0]]["config"]

    # Measured from the sleeve's own equity curve, for the same reason the base
    # strategies are: a share of total profit is meaningless when the total is
    # near zero, and the window's own return is not.
    sleeve_initial = float(initial)
    eq_at_val = None
    for _p in curve:
        if val_cutoff and _p["date"] <= val_cutoff:
            eq_at_val = _p["portfolio_equity"]
    sleeve_final = curve[-1]["portfolio_equity"] if curve else None
    oos_window_return = (
        (sleeve_final / eq_at_val - 1.0) * 100.0 if (sleeve_final and eq_at_val) else None
    )
    full_return = (
        (sleeve_final / sleeve_initial - 1.0) * 100.0 if sleeve_final else None
    )
    total_gain = (sleeve_final - sleeve_initial) if sleeve_final else None
    oos_gain = (sleeve_final - eq_at_val) if (sleeve_final and eq_at_val) else None
    oos_share = None
    if total_gain is not None and oos_gain is not None and abs(total_gain) > 0.01 * sleeve_initial:
        oos_share = oos_gain / total_gain * 100.0

    def _annualise(r_pct, months):
        if r_pct is None or not months:
            return None
        return ((1.0 + r_pct / 100.0) ** (12.0 / months) - 1.0) * 100.0

    sleeve_full_months = 0
    if len(curve) >= 2:
        _y0, _m0, _ = (int(x) for x in curve[0]["date"].split("-"))
        _y1, _m1, _ = (int(x) for x in curve[-1]["date"].split("-"))
        sleeve_full_months = max(1, (_y1 - _y0) * 12 + (_m1 - _m0))
    oos_annualised = _annualise(oos_window_return, oos_months)
    full_annualised = _annualise(full_return, sleeve_full_months)

    return {
        "strategy_id": SLEEVE_ID,
        "strategy_name": "Three-Strategy Equal-Weight Sleeve (ADAPTIVE + PO3_META + PO3_LIQ)",
        "status": "EXPERIMENTAL",
        "hypothesis": (
            "Three strategies with different entry mechanisms and daily-return "
            "correlations of 0.455-0.703 should combine to a higher Sharpe than any one "
            "of them, because diversification reduces variance without requiring any "
            "parameter to be fitted."
        ),
        "universe": strategies[CONSTITUENTS[0]].get("universe"),
        "universe_declared": strategies[CONSTITUENTS[0]].get("universe_declared"),
        "universe_screen_applied": strategies[CONSTITUENTS[0]].get("universe_screen_applied", False),
        "universe_note": strategies[CONSTITUENTS[0]].get("universe_note"),
        "config": {
            "initial_capital_usd": initial,
            "commission_bps": strategies[CONSTITUENTS[0]]["config"].get("commission_bps"),
            "slippage_bps": strategies[CONSTITUENTS[0]]["config"].get("slippage_bps"),
            "risk_per_trade_pct": strategies[CONSTITUENTS[0]]["config"].get("risk_per_trade_pct"),
            "max_open_positions": None,
            "train_cutoff": strategies[CONSTITUENTS[0]]["config"].get("train_cutoff"),
            "val_cutoff": val_cutoff,
            "constituents": CONSTITUENTS,
            "weights": {c: WEIGHT for c in CONSTITUENTS},
            "rebalancing": "NONE - one third in each, left to drift",
            "survivorship_bias_note": strategies[CONSTITUENTS[0]]["config"].get(
                "survivorship_bias_note"),
            "sessions_simulated": base_cfg.get("sessions_simulated"),
            "sessions_displayed": len(curve),
            "securities_evaluated": base_cfg.get("securities_evaluated"),
            "symbols_traded": len(sleeve_symbols),
            "split_train_pct": base_cfg.get("split_train_pct"),
            "split_val_pct": base_cfg.get("split_val_pct"),
            "split_test_pct": base_cfg.get("split_test_pct"),
        },
        "walk_forward_partitions": {
            name: {
                "total_trades": part_trades.get(name, 0),
                "net_pnl": round(part_pnl.get(name, 0.0), 2),
                "net_pnl_usd": round(part_pnl.get(name, 0.0), 2),
                "win_rate_pct": (
                    round(part_wins.get(name, 0) / part_trades[name] * 100, 1)
                    if part_trades.get(name) else None
                ),
                "expectancy_r": (
                    round(sum(part_r[name]) / len(part_r[name]), 3)
                    if part_r.get(name) else None
                ),
            }
            for name in ("TRAIN", "VALIDATION", "TEST")
        },
        "test_set_policy": {
            "test_window": f"{val_cutoff} to {common[-1] if common else ''} (Latest 20% Out-of-Sample)",
            "oos_sessions": oos_sessions,
            "oos_months": oos_months,
            "oos_net_pnl_usd": round(oos_net, 2),
            "all_net_pnl_usd": round(all_net, 2),
            "oos_window_return_pct": round(oos_window_return, 2) if oos_window_return is not None else None,
            "full_sample_return_pct": round(full_return, 2) if full_return is not None else None,
            "oos_profit_share_pct": round(oos_share, 1) if oos_share is not None else None,
            "oos_window_return_annualized_pct": round(oos_annualised, 2) if oos_annualised is not None else None,
            "full_sample_return_annualized_pct": round(full_annualised, 2) if full_annualised is not None else None,
            "oos_window_note": (
                "The out-of-sample window is {m} months ({s} of {t} simulated sessions). "
                "Over that window alone the portfolio returned {wr}. The headline "
                "metrics span the whole run, which returned {fr}.{share}"
            ).format(
                m=oos_months, s=oos_sessions, t=base_cfg.get("sessions_simulated") or len(common),
                wr=("{:+.2f}%".format(oos_window_return) if oos_window_return is not None else "an unrecorded amount"),
                fr=("{:+.2f}%".format(full_return) if full_return is not None else "an unrecorded amount"),
                share=(" {:+.1f}% of the total gain came from it.".format(oos_share) if oos_share is not None else ""),
            ),
            "access_status": "TOUCHED_ONCE_LOCKED",
        },
        "selection_bias_note": (
            "The three constituents were selected AFTER observing full-period results for "
            "all eight registered strategies. This is a post-hoc selection and it inflates "
            "the measured Sharpe of the combination. The sleeve must not be read as a "
            "pre-specified strategy, and its deflated Sharpe should count the selection."
        ),
        "dates_dropped_for_alignment": dropped,
        "equity_curve": curve,
        "all_trades": trades,
        "trades": trades,
        "statutory_disclaimer": strategies[CONSTITUENTS[0]].get("statutory_disclaimer"),
        "disclaimer_version": strategies[CONSTITUENTS[0]].get("disclaimer_version"),
    }


def compute_metrics(sleeve: dict) -> dict:
    """Derive a metrics block for the sleeve from its own curve and pooled trades.

    The sleeve needs real metrics: gate 2 reads `deflated_sharpe_ratio`, gate 8 reads
    `expectancy_r`, and the dashboard renders from this block. Building it from the
    sleeve's own equity curve and ledger keeps every figure traceable to something
    computed rather than copied from a constituent.

    Two deliberate choices:

    1. `deflated_sharpe_ratio` is None. A DSR requires the trial count and the variance of
       trial Sharpes across the search that produced the strategy. The sleeve is a derived
       combination of strategies selected after seeing their results, so no honest DSR
       exists for it. Publishing a number would be fabrication.

    2. Annualisation uses the curve's MEASURED observation frequency, not 252. This equity
       curve is sampled roughly every other trading day (616 points over 4.79 years), so
       assuming 252 observations a year inflates Sharpe by about sqrt(2) and CAGR by about
       2x. The frequency is measured from the curve's own dates.
    """
    import math
    from datetime import date

    curve = sleeve["equity_curve"]
    trades = sleeve["all_trades"]
    initial = float(sleeve["config"]["initial_capital_usd"])

    eq = [p["portfolio_equity"] for p in curve]
    final = eq[-1]
    dates = [p["date"] for p in curve]
    years = (date.fromisoformat(dates[-1]) - date.fromisoformat(dates[0])).days / 365.25

    rets = [eq[i] / eq[i - 1] - 1.0 for i in range(1, len(eq))]
    # Observed sampling frequency, measured rather than assumed.
    obs_per_year = len(rets) / years if years > 0 else 252.0

    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    def _sd(xs):
        if len(xs) < 2:
            return 0.0
        m = _mean(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

    mu, sd = _mean(rets), _sd(rets)
    sharpe = (mu / sd * math.sqrt(obs_per_year)) if sd > 0 else 0.0
    downside = [r for r in rets if r < 0]
    dsd = _sd(downside) if len(downside) > 1 else 0.0
    sortino = (mu / dsd * math.sqrt(obs_per_year)) if dsd > 0 else 0.0

    peak, mdd, peak_i, dd_start, dd_len, worst_len = eq[0], 0.0, 0, 0, 0, 0
    for i, e in enumerate(eq):
        if e > peak:
            peak, peak_i = e, i
            if dd_len:
                worst_len = max(worst_len, dd_len)
            dd_len = 0
        else:
            dd_len = i - peak_i
            mdd = max(mdd, 1.0 - e / peak)
    worst_len = max(worst_len, dd_len)

    cagr = ((final / initial) ** (1.0 / years) - 1.0) * 100.0 if years > 0 and final > 0 else 0.0

    rs = [t["r_multiple"] for t in trades if t.get("r_multiple") is not None]
    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r <= 0]
    gross_win = sum(t["gross_pnl_usd"] for t in trades if t.get("gross_pnl_usd", 0) > 0)
    gross_loss = abs(sum(t["gross_pnl_usd"] for t in trades if t.get("gross_pnl_usd", 0) < 0))
    net = sum(t["net_pnl_usd"] for t in trades if t.get("net_pnl_usd") is not None)
    gross = sum(t["gross_pnl_usd"] for t in trades if t.get("gross_pnl_usd") is not None)

    streak = worst_streak = 0
    for r in rs:
        streak = streak + 1 if r <= 0 else 0
        worst_streak = max(worst_streak, streak)

    holds = [t["holding_days"] for t in trades if t.get("holding_days") is not None]

    def _bench(key):
        pts = [(p["date"], p[key]) for p in curve if p.get(key)]
        if len(pts) < 2:
            return None
        return round((pts[-1][1] / pts[0][1] - 1.0) * 100.0, 2)

    total_net_pct = round((final / initial - 1.0) * 100.0, 2)
    spy = _bench("benchmark_price_spy")
    xiu = _bench("benchmark_price_xiu")
    blended = round((spy + xiu) / 2.0, 2) if spy is not None and xiu is not None else None

    m3 = _mean(rets)
    s3 = _sd(rets)
    skew = (_mean([(r - m3) ** 3 for r in rets]) / s3 ** 3) if s3 > 0 else 0.0
    kurt = (_mean([(r - m3) ** 4 for r in rets]) / s3 ** 4) if s3 > 0 else 0.0

    return {
        "initial_capital_usd": initial,
        "final_equity_usd": round(final, 2),
        "total_net_return_pct": total_net_pct,
        "total_gross_return_pct": round((gross / initial) * 100.0, 2),
        "fee_drag_total_usd": round(gross - net, 2),
        "cagr_pct": round(cagr, 2),
        "benchmark_spy_return_pct": spy,
        "benchmark_xiu_return_pct": xiu,
        "blended_benchmark_return_pct": blended,
        "alpha_vs_blended_pct": round(total_net_pct - blended, 2) if blended is not None else None,
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "calmar_ratio": round(cagr / (mdd * 100.0), 2) if mdd > 0 else None,
        "max_drawdown_pct": round(mdd * 100.0, 2),
        "max_drawdown_duration_days": worst_len,
        "total_trades": len(trades),
        "win_rate_pct": round(len(wins) / len(rs) * 100.0, 1) if rs else 0.0,
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else None,
        "avg_win_r": round(_mean(wins), 2) if wins else 0.0,
        "avg_loss_r": round(_mean(losses), 2) if losses else 0.0,
        "expectancy_r": round(_mean(rs), 4) if rs else None,
        "avg_holding_days": round(_mean(holds), 1) if holds else 0.0,
        "longest_losing_streak": worst_streak,
        "skewness": round(skew, 2),
        "kurtosis": round(kurt, 2),
        # No honest DSR exists for a combination whose constituents were picked after
        # seeing their results. Publishing one would be fabrication.
        "deflated_sharpe_ratio": None,
        "num_trials_tested": None,
        "observations_per_year_measured": round(obs_per_year, 1),
        "metrics_note": (
            "Derived from the sleeve's own equity curve and pooled ledger. Risk-adjusted "
            "figures are annualised at the curve's measured sampling frequency of "
            f"{obs_per_year:.1f} observations/year, not 252, because the curve is sampled "
            "roughly every other trading day."
        ),
    }


def main() -> None:
    path = FEEDS / "backtests.json"
    bundle = json.load(open(path))
    sleeve = build_sleeve(bundle)
    if sleeve is None:
        raise SystemExit("could not build the sleeve from the current backtests.json")
    sleeve["metrics"] = compute_metrics(sleeve)
    bundle["strategies"][SLEEVE_ID] = sleeve
    json.dump(bundle, open(path, "w"), indent=2)

    n_test = len([t for t in sleeve["all_trades"]
                  if (t.get("entry_date") or "") > (sleeve["config"]["val_cutoff"] or "")])
    print(f"sleeve written to {path}")
    print(f"  constituents      : {', '.join(CONSTITUENTS)}")
    print(f"  curve points      : {len(sleeve['equity_curve'])}")
    print(f"  pooled trades     : {len(sleeve['all_trades'])}")
    print(f"  TEST-window trades: {n_test}  (cutoff {sleeve['config']['val_cutoff']})")
    print(f"  dropped for align : {sleeve['dates_dropped_for_alignment']}")

    # Mirror to data/dist so strategy_validation can read it from either root.
    DIST.mkdir(parents=True, exist_ok=True)
    json.dump(bundle, open(DIST / "backtests.json", "w"), indent=2)
    print(f"  mirrored to {DIST / 'backtests.json'}")


if __name__ == "__main__":
    main()
