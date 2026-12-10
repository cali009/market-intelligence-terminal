"""
Exploratory measurement: can the secular-chart method be added to the platform?

This measures three ideas taken from a published chart-analysis video
(@stockdatamarket, NVDA, 2026-12-07) against the platform's own data:

  A. SECULAR LOG TREND (the video's core method)
     A log-linear regression of log(price) on time over a trailing window. The
     video draws a rising secular floor through long-cycle lows and a
     parallel ceiling through the secular high, then asks whether price has
     broken the line. Reproduced here as an OLS fit of log(price) on time, so
     it is deterministic and computable for every symbol rather than eyeballed.

  B. DEATH CROSS (the video's daily confirmation)
     The 50-day average crossing below the 200-day. The platform already
     computes both averages and derives a STRUCTURAL_DOWNTREND state; this
     measures the signal on its own.

  C. DRAWDOWN EPISODE BASE RATES (the video's calibration)
     For every historical peak-to-trough episode, how deep did it get and how
     long did it take to heal? The platform's circuit breakers currently run
     on hard-coded drawdown numbers rather than measured ones, so this asks
     what a measured distribution would say.

Run:
    python3 scripts/validate_chart_methods.py            # full report
    python3 scripts/validate_chart_methods.py --cache /tmp/chart_panel.pkl
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.db import db  # noqa: E402
from src.engine.technicals import TechnicalAnalysisEngine  # noqa: E402
from src.engine.trend_type import OVEREXTENSION_DEPTH_PCT  # noqa: E402

DEFAULT_CACHE = "/tmp/chart_methods_panel.pkl"
SEED = 20260924
N_BOOT = 3000

TSX = {
    "BCE", "BIP-UN", "BNS", "BNY", "BMO", "BMY", "CA", "CM", "CP", "CSU",
    "CTC-A", "CVE", "DOL", "DUK", "EMA", "ENB", "FFH", "FNV", "FSV", "FTS",
    "GIB-A", "GIL", "H", "IBOD-T", "IMO", "K", "L", "MFC", "NA", "NTR",
    "OTEX", "PANW", "PPL", "QSR", "RCI-B", "RY", "SHOP", "SLF", "SU",
    "T", "TD", "TECK-B", "TLW", "TOU", "TRI", "TRP", "WPM", "WSP", "XIU",
}
BENCH = {"US": "SPY", "CA": "XIU"}


# ---------------------------------------------------------------------------
# Secular log trend
# ---------------------------------------------------------------------------

def secular_log_trend(close: np.ndarray, window: int) -> tuple:
    """
    Trailing log-linear fit of log(price) on time.

    Returns (fitted_value_at_t, annualised_growth_pct, slope) where the fit is
    OLS of log(price) on the session index over the trailing `window`
    observations ending at t.

    A straight line on a log axis is a constant compound growth rate, which
    is exactly what the video's hand-drawn secular channel represents.

    Vectorised: for a window of length n the OLS slope of y on x=0..n-1 is
    (sum(x*y) - xbar*sum(y)) / (n(n^2-1)/12), and both sums are obtained from
    cumulative sums, so the whole series costs one pass rather than one fit
    per bar.
    """
    n = len(close)
    if n < window:
        return (np.nan, np.nan, np.nan)
    y = np.log(close)
    cy = np.concatenate(([0.0], np.cumsum(y)))
    x = np.arange(n, dtype=float)
    cxy = np.concatenate(([0.0], np.cumsum(x * y)))

    t = np.arange(n)
    sum_y = cy[t + 1] - cy[t + 1 - window]
    sum_xy = cxy[t + 1] - cxy[t + 1 - window]
    xbar = (t - (window - 1) / 2.0)
    denom = window * (window ** 2 - 1) / 12.0
    slope = (sum_xy - xbar * sum_y) / denom
    ybar = sum_y / window
    # yhat(t) = exp(intercept + slope*t) with intercept = ybar - slope*xbar,
    # so yhat(t) = exp(ybar + slope*(t - xbar)) and t - xbar == (window-1)/2.
    fitted = np.exp(ybar + slope * ((window - 1) / 2.0))
    annual_growth_pct = (np.exp(slope * 252) - 1.0) * 100.0

    valid = np.arange(n) >= window - 1
    out_fit = np.full(n, np.nan)
    out_growth = np.full(n, np.nan)
    out_slope = np.full(n, np.nan)
    out_fit[valid] = fitted[valid]
    out_growth[valid] = annual_growth_pct[valid]
    out_slope[valid] = slope[valid]
    return (out_fit, out_growth, out_slope)


def build_panel() -> pd.DataFrame:
    """Daily feature + forward-outcome panel, with the same warmup rules as
    scripts/validate_trend_type.py so the numbers are directly comparable."""
    syms = [r["symbol"] for r in db.execute_query(
        """SELECT s.symbol FROM bar_1d b JOIN security s ON s.security_id=b.security_id
           GROUP BY s.symbol HAVING COUNT(*)>=1000 ORDER BY s.symbol""")]
    frames = []
    for sym in syms:
        sid = db.execute_query(
            "SELECT security_id FROM security WHERE symbol=? LIMIT 1", (sym,))[0]["security_id"]
        df = pd.DataFrame(db.execute_query(
            "SELECT trading_date,open,high,low,close,volume,adjusted_close FROM bar_1d "
            "WHERE security_id=? ORDER BY trading_date ASC", (sid,)))
        if len(df) < 400:
            continue
        df = TechnicalAnalysisEngine.compute_all_features(df).reset_index(drop=True)
        df = df.iloc[220:].reset_index(drop=True)
        df = df.dropna(subset=["sma_50", "sma_200", "atr_14"]).reset_index(drop=True)

        df["depth_pct"] = (df["close"] / df["sma_200"] - 1) * 100
        df["fwd_min20"] = df["close"].rolling(20).min().shift(-20)
        df["fwd_low20"] = df["low"].rolling(20).min().shift(-20)
        df["mae_pct"] = df["fwd_low20"] / df["close"] - 1
        df["crash"] = (df["fwd_min20"] / df["close"] - 1 <= -0.05).astype(float)
        df["fwd20"] = df["close"].shift(-20) / df["close"] - 1
        df["date"] = pd.to_datetime(df["trading_date"])
        df["sym"] = sym

        # --- Secular log trend over trailing windows -------------------------
        px = df["close"].to_numpy()
        for w in (250, 500, 750):
            vals, growth, _ = secular_log_trend(px, w)
            df[f"secular_{w}"] = vals
            df[f"sec_growth_{w}"] = growth
            df[f"sec_dev_{w}"] = (df["close"] / df[f"secular_{w}"] - 1) * 100

        # --- Controls: is the secular signal just a drawdown proxy? -----------
        df["sma_250"] = df["close"].rolling(250, min_periods=100).mean()
        df["dev_sma250_pct"] = (df["close"] / df["sma_250"] - 1) * 100
        # All-time drawdown from the running peak.
        run_max = df["close"].cummax()
        df["dd_alltime_pct"] = (df["close"] / run_max - 1) * 100
        # 52-week drawdown from the rolling 252-session peak. This is a
        # DIFFERENT quantity from the all-time figure above; the earlier
        # version of this harness labelled the all-time number "dd_52w_pct",
        # which misdescribed it.
        roll_52w_max = df["close"].rolling(252, min_periods=60).max()
        df["dd_52w_pct"] = (df["close"] / roll_52w_max - 1) * 100
        df["ret_20"] = df["close"].pct_change(20) * 100

        # --- Death cross state and event -------------------------------------
        df["death_cross"] = df["sma_50"] < df["sma_200"]
        df["golden_cross"] = df["sma_50"] > df["sma_200"]
        df["dc_event"] = df["death_cross"] & ~df["death_cross"].shift(1).astype(bool).fillna(False)
        # Sessions since the most recent death cross.
        #
        # The group id must INCREMENT at the event bar so that every bar from
        # an event onward shares one group; cumcount within that group is
        # then 0 at the event and 1, 2, 3 ... after it. The previous version
        # used `(~dc_event).cumsum()`, which increments on every NON-event
        # bar instead -- so nearly every group held a single row and
        # sessions_since_dc was 0 or 1 almost everywhere, leaving the
        # post-event baseline empty.
        grp = df["dc_event"].cumsum()
        df["sessions_since_dc"] = df.groupby(grp).cumcount()

        # --- Existing taxonomy label (for conditional comparisons) ------------
        above = df["close"] > df["sma_200"]
        rising = df["sma_200_slope_20d"] > 0
        depth = df["depth_pct"]
        label = np.where(
            above & rising & (depth > OVEREXTENSION_DEPTH_PCT), "Overextended",
            np.where(above & rising, "Bull",
                     np.where(above, "Fading",
                              np.where(rising, "Pullback", "Bear"))))
        df["trend_type"] = label

        frames.append(df)
    P = pd.concat(frames, ignore_index=True)
    P["country"] = P["sym"].map(lambda s: "CA" if s in TSX else "US")
    P["bench"] = P["country"].map(BENCH)
    return P


def load_panel(cache: str) -> pd.DataFrame:
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    P = build_panel()
    P.to_pickle(cache)
    return P


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def cluster_boot(base: pd.DataFrame, a: str, b: str, col: str, n_boot: int = N_BOOT,
                 seed: int = SEED) -> tuple:
    """
    Date-clustered bootstrap of the difference (a - b) in mean `col`.

    Sessions on the same date are correlated across symbols, so the resample
    unit is the date, not the row. Implemented with per-date sufficient
    statistics (sum, count) so each bootstrap iteration is a vectorised sum
    rather than a concatenation of ~1000 frames.
    """
    rng = np.random.default_rng(seed)
    sub = base[base["state"].isin([a, b])]
    if len(sub) < 20:
        return (np.nan, np.nan, np.nan)

    dates = np.sort(sub["date"].unique())
    if len(dates) < 5:
        return (np.nan, np.nan, np.nan)

    # Per-date (sum, count) for each group.
    stats = {}
    for st in (a, b):
        g = sub[sub["state"] == st]
        agg = g.groupby("date")[col].agg(["sum", "count"])
        sums = agg["sum"].reindex(dates).to_numpy(float)
        cnts = agg["count"].reindex(dates).to_numpy(float)
        # Dates with no members of this group contribute nothing, not NaN.
        sums = np.nan_to_num(sums, nan=0.0)
        cnts = np.nan_to_num(cnts, nan=0.0)
        stats[st] = (sums, cnts)

    n = len(dates)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, n, size=n)
        means = {}
        ok = True
        for st in (a, b):
            ssum, scnt = stats[st]
            tot = float(ssum[pick].sum())
            cnt = float(scnt[pick].sum())
            if cnt < 5:
                ok = False
                break
            means[st] = tot / cnt
        if ok:
            diffs.append(means[a] - means[b])

    if not diffs:
        return (np.nan, np.nan, np.nan)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return (float(np.mean(diffs)), float(lo), float(hi))


def profile(base: pd.DataFrame, scope: str, col: str, state_col: str = "state",
            label: str = "") -> None:
    print("\n  %s%s" % (scope, (" -- " + label) if label else ""))
    print("    %-26s %9s %10s %10s %10s" % ("state", "n", "crash%", "MAE%", "fwd20%"))
    for st, g in base.groupby(state_col):
        print("    %-26s %9d %9.2f%% %9.2f%% %9.2f%%" % (
            str(st), len(g), g["crash"].mean() * 100, g["mae_pct"].mean() * 100,
            g["fwd20"].mean() * 100))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    if args.rebuild and os.path.exists(args.cache):
        os.remove(args.cache)

    print("=" * 96)
    print(" SECURAL CHART METHODS -- exploratory measurement on the platform's own data")
    print("=" * 96)

    P = load_panel(args.cache)
    print("\npanel: %d sessions, %d symbols, %s .. %s" % (
        len(P), P["sym"].nunique(),
        P["date"].min().date(), P["date"].max().date()))

    # -----------------------------------------------------------------------
    # A. Secular log trend
    # -----------------------------------------------------------------------
    print("\n" + "=" * 96)
    print(" A. SECULAR LOG TREND -- is price below its long-run compound-growth line?")
    print("=" * 96)

    for w in (250, 500, 750):
        col = f"sec_dev_{w}"
        sub = P.dropna(subset=[col]).copy()
        if len(sub) < 500:
            print("\n  window %d: insufficient data" % w)
            continue
        # Break = price materially below the secular line.
        for thr in (0.0, -10.0, -20.0):
            sub["state"] = np.where(sub[col] <= thr, "below", "above")
            prof = sub.groupby("state").agg(
                n=("crash", "size"), crash=("crash", "mean"),
                mae=("mae_pct", "mean"), fwd=("fwd20", "mean")).reset_index()
            print("\n  window %d, break threshold %+.0f%% (n=%d)" % (w, thr, len(sub)))
            for _, r in prof.iterrows():
                print("    %-10s n=%7d  crash %6.2f%%  MAE %7.2f%%  fwd20 %6.2f%%" % (
                    r["state"], r["n"], r["crash"] * 100, r["mae"] * 100, r["fwd"] * 100))
            d, lo, hi = cluster_boot(sub, "below", "above", "crash")
            sig = "*" if (lo > 0 or hi < 0) else " "
            print("    crash diff (below - above) = %+.2fpp  95%% CI [%+.2f, %+.2f] %s" % (
                d * 100, lo * 100, hi * 100, sig))

    # Does it add information conditional on the existing taxonomy?
    print("\n  -- conditional on the existing 5-state taxonomy (window 500) --")
    sub = P.dropna(subset=["sec_dev_500"]).copy()
    sub["state"] = np.where(sub["sec_dev_500"] <= -10.0, "below", "above")
    for tt in ("Bull", "Overextended", "Fading", "Pullback", "Bear"):
        g = sub[sub["trend_type"] == tt]
        if len(g) < 100:
            continue
        sub2 = g.copy()
        d, lo, hi = cluster_boot(sub2, "below", "above", "crash")
        sig = "*" if (lo > 0 or hi < 0) else " "
        b = g[g["state"] == "below"]
        a = g[g["state"] == "above"]
        print("    %-14s n=%7d (below %5d / above %6d)  crash %5.2f%% vs %5.2f%%  diff %+6.2fpp CI [%+.2f,%+.2f] %s" % (
            tt, len(g), len(b), len(a),
            b["crash"].mean() * 100 if len(b) else float("nan"),
            a["crash"].mean() * 100 if len(a) else float("nan"),
            d * 100, lo * 100, hi * 100, sig))

    # -----------------------------------------------------------------------
    # B. Death cross
    # -----------------------------------------------------------------------
    print("\n" + "=" * 96)
    print(" B. DEATH CROSS (50-day under 200-day)")
    print("=" * 96)
    P["state"] = np.where(P["death_cross"], "death_cross", "not")
    profile(P, "all securities", "crash")
    d, lo, hi = cluster_boot(P, "death_cross", "not", "crash")
    sig = "*" if (lo > 0 or hi < 0) else " "
    print("    crash diff = %+.2fpp  95%% CI [%+.2f, %+.2f] %s" % (
        d * 100, lo * 100, hi * 100, sig))

    print("\n  -- conditional on the existing 5-state taxonomy --")
    for tt in ("Bull", "Overextended", "Fading", "Pullback", "Bear"):
        g = P[P["trend_type"] == tt].copy()
        if len(g) < 100:
            continue
        d, lo, hi = cluster_boot(g, "death_cross", "not", "crash")
        sig = "*" if (lo > 0 or hi < 0) else " "
        b = g[g["state"] == "death_cross"]
        a = g[g["state"] == "not"]
        print("    %-14s n=%7d (dc %5d)  crash %5.2f%% vs %5.2f%%  diff %+6.2fpp CI [%+.2f,%+.2f] %s" % (
            tt, len(g), len(b),
            b["crash"].mean() * 100 if len(b) else float("nan"),
            a["crash"].mean() * 100 if len(a) else float("nan"),
            d * 100, lo * 100, hi * 100, sig))

    # Recent cross-event window
    print("\n  -- 20 sessions after a death-cross EVENT --")
    ev = P[P["dc_event"] & (P["sessions_since_dc"] <= 20)].copy()
    ev["state"] = "post_dc"
    base = P[P["sessions_since_dc"] > 60].copy()
    base["state"] = "baseline"
    both = pd.concat([ev, base], ignore_index=True)
    d, lo, hi = cluster_boot(both, "post_dc", "baseline", "crash")
    sig = "*" if (lo > 0 or hi < 0) else " "
    print("    post-event n=%d  crash %.2f%%   baseline n=%d  crash %.2f%%" % (
        len(ev), ev["crash"].mean() * 100 if len(ev) else float("nan"),
        len(base), base["crash"].mean() * 100 if len(base) else float("nan")))
    print("    diff = %+.2fpp  95%% CI [%+.2f, %+.2f] %s" % (d * 100, lo * 100, hi * 100, sig))

    # -----------------------------------------------------------------------
    # C. Drawdown episode base rates
    # -----------------------------------------------------------------------
    print("\n" + "=" * 96)
    print(" C. DRAWDOWN EPISODE BASE RATES (peak-to-trough on daily closes)")
    print("=" * 96)

    episodes = []
    for sym, g in P.groupby("sym"):
        px = g["close"].to_numpy()
        dates = g["date"].to_numpy()
        if len(px) < 250:
            continue
        peak = px[0]
        peak_i = 0
        in_dd = False
        trough = px[0]
        trough_i = 0
        for i in range(1, len(px)):
            if px[i] >= peak:
                if in_dd:
                    depth = (trough / peak - 1) * 100
                    rec_i = None
                    for j in range(trough_i, i + 1):
                        if px[j] >= peak:
                            rec_i = j
                            break
                    episodes.append({
                        "sym": sym, "peak_date": dates[peak_i], "trough_date": dates[trough_i],
                        "depth_pct": depth,
                        "recovery_sessions": (rec_i - peak_i) if rec_i is not None else None,
                        "peak_to_trough_sessions": trough_i - peak_i,
                        "recovered": rec_i is not None,
                    })
                    in_dd = False
                peak = px[i]
                peak_i = i
                trough = px[i]
                trough_i = i
            else:
                in_dd = True
                if px[i] < trough:
                    trough = px[i]
                    trough_i = i
        if in_dd:
            depth = (trough / peak - 1) * 100
            episodes.append({
                "sym": sym, "peak_date": dates[peak_i], "trough_date": dates[trough_i],
                "depth_pct": depth, "recovery_sessions": None,
                "peak_to_trough_sessions": trough_i - peak_i, "recovered": False,
            })

    E = pd.DataFrame(episodes)
    print("\n  %d drawdown episodes across %d symbols" % (len(E), E["sym"].nunique()))
    for thr in (20.0, 40.0):
        g = E[E["depth_pct"] <= -thr]
        rec = g[g["recovered"]]
        print("\n  episodes >= %.0f%% deep: %d" % (thr, len(g)))
        if len(g):
            print("    depth      : median %.1f%%  mean %.1f%%  worst %.1f%%" % (
                g["depth_pct"].median(), g["depth_pct"].mean(), g["depth_pct"].min()))
            print("    peak->trough: median %d sessions" % g["peak_to_trough_sessions"].median())
        if len(rec):
            r = rec["recovery_sessions"]
            print("    recovery    : median %d sessions (%.1f months)   mean %d   worst %d" % (
                r.median(), r.median() / 21.0, r.mean(), r.max()))
            print("    recovered   : %d of %d (%.0f%%)" % (
                len(rec), len(g), 100.0 * len(rec) / len(g)))

    # -----------------------------------------------------------------------
    # D. What the platform publishes today vs. what the video would publish
    # -----------------------------------------------------------------------
    print("\n" + "=" * 96)
    print(" D. THE BENCHMARKS TODAY (SPY / XIU) -- secular deviation and drawdown")
    print("=" * 96)
    for sym in ("SPY", "XIU"):
        g = P[P["sym"] == sym].sort_values("date")
        if not len(g):
            continue
        last = g.iloc[-1]
        px = g["close"].to_numpy()
        run_max = np.maximum.accumulate(px)
        dd = (px / run_max - 1) * 100
        cur_dd = dd[-1]
        print("\n  %s (%s)  close %.2f  as of %s" % (
            sym, last["country"], last["close"], last["date"].date()))
        for w in (250, 500, 750):
            dev = last.get(f"sec_dev_{w}")
            grw = last.get(f"sec_growth_{w}")
            line = last.get(f"secular_{w}")
            if pd.notna(dev):
                print("    secular(%3d) line %8.2f  deviation %+7.2f%%  compound growth %+7.1f%%/yr" % (
                    w, line, dev, grw))
        print("    current drawdown %.2f%%   200-day %.2f   death cross: %s" % (
            cur_dd, last["sma_200"], bool(last["death_cross"])))

    # -----------------------------------------------------------------------
    # E. Is the secular signal just a drawdown proxy?
    # -----------------------------------------------------------------------
    print("\n" + "=" * 96)
    print(" E. CONTROLS -- does the secular break add anything beyond a plain drawdown?")
    print("=" * 96)

    sub = P.dropna(subset=["sec_dev_500"]).copy()
    sub["state"] = np.where(sub["sec_dev_500"] <= -10.0, "below", "above")

    controls = [
        ("depth vs 250-day SMA <= -10%", "dev_sma250_pct", -10.0, "above"),
        ("52-week drawdown <= -10%", "dd_52w_pct", -10.0, "above"),
        ("all-time drawdown <= -10%", "dd_alltime_pct", -10.0, "above"),
        ("20-day return <= -10%", "ret_20", -10.0, "above"),
    ]
    for label, col, thr, other in controls:
        c = sub.dropna(subset=[col]).copy()
        c["ctrl"] = np.where(c[col] <= thr, "stress", "calm")
        print("\n  -- within %s --" % label)
        for ctrl in ("stress", "calm"):
            g = c[c["ctrl"] == ctrl]
            if len(g) < 50:
                continue
            b = g[g["state"] == "below"]
            a = g[g["state"] == "above"]
            if len(b) < 20 or len(a) < 20:
                print("    %-8s n=%6d  (too few in one stratum)" % (ctrl, len(g)))
                continue
            d, lo, hi = cluster_boot(g, "below", "above", "crash")
            sig = "*" if (lo > 0 or hi < 0) else " "
            print("    %-8s n=%6d  secular-below %5.2f%% (n=%5d) vs above %5.2f%% (n=%5d)  diff %+6.2fpp CI [%+.2f,%+.2f] %s" % (
                ctrl, len(g), b["crash"].mean() * 100, len(b), a["crash"].mean() * 100, len(a),
                d * 100, lo * 100, hi * 100, sig))

    # -----------------------------------------------------------------------
    # F. Year stability
    # -----------------------------------------------------------------------
    print("\n" + "=" * 96)
    print(" F. YEAR STABILITY -- conditional on the taxonomy (window 500, -10% threshold)")
    print("=" * 96)
    sub["year"] = sub["date"].dt.year
    for yr in sorted(sub["year"].unique()):
        g = sub[sub["year"] == yr]
        if len(g) < 500:
            continue
        print("\n  year %d (n=%d)" % (yr, len(g)))
        for tt in ("Bull", "Overextended", "Pullback", "Bear"):
            gg = g[g["trend_type"] == tt]
            if len(gg) < 100:
                continue
            b = gg[gg["state"] == "below"]
            a = gg[gg["state"] == "above"]
            if len(b) < 20 or len(a) < 20:
                continue
            d, lo, hi = cluster_boot(gg, "below", "above", "crash")
            sig = "*" if (lo > 0 or hi < 0) else " "
            print("    %-14s n=%7d  below %5.2f%% (n=%5d) vs above %5.2f%% (n=%5d)  diff %+6.2fpp CI [%+.2f,%+.2f] %s" % (
                tt, len(gg), b["crash"].mean() * 100, len(b), a["crash"].mean() * 100, len(a),
                d * 100, lo * 100, hi * 100, sig))

    # -----------------------------------------------------------------------
    # F2. US / CA split (Step 2 found the sign can flip between markets)
    # -----------------------------------------------------------------------
    print("\n  -- US vs CA split (conditional on taxonomy) --")
    for ctry in ("US", "CA"):
        print("\n    %s" % ctry)
        g = sub[sub["country"] == ctry]
        for tt in ("Bull", "Overextended", "Pullback", "Bear"):
            gg = g[g["trend_type"] == tt]
            if len(gg) < 100:
                continue
            b = gg[gg["state"] == "below"]
            a = gg[gg["state"] == "above"]
            if len(b) < 20 or len(a) < 20:
                continue
            d, lo, hi = cluster_boot(gg, "below", "above", "crash")
            sig = "*" if (lo > 0 or hi < 0) else " "
            print("      %-14s n=%7d  below %5.2f%% (n=%5d) vs above %5.2f%% (n=%5d)  diff %+6.2fpp CI [%+.2f,%+.2f] %s" % (
                tt, len(gg), b["crash"].mean() * 100, len(b), a["crash"].mean() * 100, len(a),
                d * 100, lo * 100, hi * 100, sig))

    # -----------------------------------------------------------------------
    # G. Benchmark-own panel (the deployment point for a market-level label)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 96)
    print(" G. BENCHMARK-OWN PANEL -- SPY and XIU on their own forward risk")
    print("=" * 96)
    for sym in ("SPY", "XIU"):
        g = sub[sub["sym"] == sym].copy()
        if len(g) < 200:
            continue
        print("\n  %s (n=%d)" % (sym, len(g)))
        for thr in (-5.0, -10.0, -15.0, -20.0):
            g2 = g.copy()
            g2["state"] = np.where(g2["sec_dev_500"] <= thr, "below", "above")
            b = g2[g2["state"] == "below"]
            a = g2[g2["state"] == "above"]
            if len(b) < 10:
                print("    thr %+5.0f%%  (never fires: %d sessions)" % (thr, 0))
                continue
            d, lo, hi = cluster_boot(g2, "below", "above", "crash")
            sig = "*" if (lo > 0 or hi < 0) else " "
            print("    thr %+5.0f%%  below n=%5d crash %5.2f%% MAE %6.2f%%   above n=%5d crash %5.2f%%  diff %+6.2fpp CI [%+.2f,%+.2f] %s" % (
                thr, len(b), b["crash"].mean() * 100, b["mae_pct"].mean() * 100,
                len(a), a["crash"].mean() * 100, d * 100, lo * 100, hi * 100, sig))

    # -----------------------------------------------------------------------
    # H. Threshold sweep and reachability
    # -----------------------------------------------------------------------
    print("\n" + "=" * 96)
    print(" H. THRESHOLD SWEEP AND REACHABILITY (window 500)")
    print("=" * 96)
    print("\n  %-9s %9s %8s %10s %12s %10s" % (
        "threshold", "sessions", "symbols", "crash%", "vs Bull", "episodes"))
    bull = sub[sub["trend_type"] == "Bull"]
    bull_crash = bull["crash"].mean() * 100
    for thr in (-5.0, -8.0, -10.0, -12.0, -15.0, -20.0, -25.0, -30.0):
        g = sub[sub["sec_dev_500"] <= thr]
        if len(g) < 30:
            print("  %+8.0f%% %9d %8s %10s %12s %10s" % (
                thr, len(g), "-", "unreachable", "-", "-"))
            continue
        # Distinct episodes, counted PER SECURITY.
        #
        # The previous version counted distinct DATES across the whole panel,
        # so a threshold hit simultaneously by fifty securities on the same
        # day counted as one episode -- which is why almost every threshold
        # reported "1 episode". A secular break is a per-security event, so
        # it has to be counted per security: a new episode starts for a
        # symbol when it re-breaks after a gap of more than 30 calendar days
        # without the signal.
        ep = 0
        for sym, sg in g.groupby("sym"):
            last = None
            for d in sorted(sg["date"].unique()):
                if last is None or (d - last).days > 30:
                    ep += 1
                last = d
        print("  %+8.0f%% %9d %8d %9.2f%% %+11.2fpp %10d" % (
            thr, len(g), g["sym"].nunique(), g["crash"].mean() * 100,
            g["crash"].mean() * 100 - bull_crash, ep))

    print("\n" + "=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
