"""Validate the Step 2 `trend_type` market taxonomy at its deployment point.

WHAT THIS VALIDATES
--------------------
`trend_type` is computed on the country benchmark (SPY for US, XIU for CA) and
fanned out to every dossier in that country. So the honest test of the
taxonomy is NOT "does this label separate stocks that happen to be in that
state" -- it is:

    1. classify each BENCHMARK session with the taxonomy,
    2. join that label onto every DOSSIER security session on the same date,
    3. measure the dossier securities' forward outcomes per benchmark label.

The benchmark's own forward risk is reported alongside, because a market label
also describes the market.

Resampling unit is the DATE. Every security on a given date carries the same
benchmark label, so their outcomes are mechanically correlated; resampling
securities would understate the uncertainty enormously.

FORWARD WINDOWS (corrected)
----------------------------
The original forward window used `shift(-1).rolling(20).min()`, which looks
BACKWARD and invalidated the first round of separation claims. The correct
windows are:

    fwd_min20 = close.rolling(20).min().shift(-20)
    fwd_low20 = low.rolling(20).min().shift(-20)
    mae_pct   = fwd_low20 / close - 1
    crash     = fwd_min20 / close - 1 <= -5%
    fwd20     = close.shift(-20) / close - 1

WARMUP
------
Rows before index 200 are dropped. `sma_200` is computed with
`min_periods=20`, so early rows carry a PARTIAL 200-day mean, and
`sma_200_slope_20d` is hard-coded to 0.0 whenever the 20-session lag is not
available. Both contaminated the "flat slope" bucket in the first pass.

Usage:
    python3 scripts/validate_trend_type.py            # full report
    python3 scripts/validate_trend_type.py --cache /tmp/trend_panel.pkl
"""
import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.db import db  # noqa: E402
from src.engine.technicals import TechnicalAnalysisEngine  # noqa: E402
from src.engine.trend_type import OVEREXTENSION_DEPTH_PCT, TREND_TYPES  # noqa: E402

DEFAULT_CACHE = "/tmp/trend_type_panel.pkl"
SEED = 20260924
N_BOOT = 3000

# TSX-listed names -> Canadian benchmark (XIU). Everything else -> US (SPY).
# SPY is AMEX-listed and therefore US; keep this set exact.
TSX = {
    "BCE", "BIP-UN", "BNS", "BNY", "BMO", "BMY", "CA", "CM", "CP", "CSU",
    "CTC-A", "CVE", "DOL", "DUK", "EMA", "ENB", "FFH", "FNV", "FSV", "FTS",
    "GIB-A", "GIL", "H", "IBOD-T", "IMO", "K", "L", "MFC", "NA", "NTR",
    "OTEX", "PANW", "PPL", "QSR", "RCI-B", "RY", "SHOP", "SLF", "SU",
    "T", "TD", "TECK-B", "TLW", "TOU", "TRI", "TRP", "WPM", "WSP", "XIU",
}
BENCH = {"US": "SPY", "CA": "XIU"}

LABELS = ("Bull", "Overextended", "Fading", "Pullback", "Bear")


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

def build_panel() -> pd.DataFrame:
    """Build the daily feature + forward-outcome panel for every universe member."""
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
        frames.append(df)
    P = pd.concat(frames, ignore_index=True)
    P["above"] = P["close"] > P["sma_200"]
    P["sup"] = P["sma_200_slope_20d"] > 0
    return P


def load_panel(cache: str) -> pd.DataFrame:
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    P = build_panel()
    P.to_pickle(cache)
    return P


def classify(row, overextension_depth_pct: float = OVEREXTENSION_DEPTH_PCT) -> str:
    """Mirror of src/engine/trend_type.py, expressed against the panel columns."""
    if row["above"]:
        if row["sup"]:
            return ("Overextended" if row["depth_pct"] > overextension_depth_pct
                    else "Bull")
        return "Fading"
    if row["sup"]:
        return "Pullback"
    return "Bear"


def attach_labels(P: pd.DataFrame,
                  overextension_depth_pct: float = OVEREXTENSION_DEPTH_PCT) -> pd.DataFrame:
    """Label every session with its BENCHMARK's state on that date."""
    P = P.copy()
    P["country"] = np.where(P["sym"].isin(TSX), "CA", "US")
    for country, symbol in BENCH.items():
        b = P[P["sym"] == symbol].set_index("date")[["above", "sup", "depth_pct"]]
        b["lab"] = b.apply(lambda r: classify(r, overextension_depth_pct), axis=1)
        m = P["country"] == country
        P.loc[m, "lab"] = P.loc[m, "date"].map(b["lab"]).fillna("")
    return P[P["lab"] != ""].copy()


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _cluster_boot(base: pd.DataFrame, a: str, b: str, col: str,
                  rng: np.random.Generator, n_boot: int = N_BOOT):
    """Date-clustered bootstrap of mean(B) - mean(A)."""
    df = base.dropna(subset=[col])
    if df.empty:
        return (np.nan,) * 3
    g = df.groupby(["date", "lab"])[col].agg(["sum", "count"]).reset_index()
    days = np.sort(df["date"].unique())
    piv = g.pivot(index="date", columns="lab", values=["sum", "count"]).fillna(0).reindex(days)
    if "sum" not in piv.columns.get_level_values(0):
        return (np.nan,) * 3

    def get(label):
        s = piv[("sum", label)].to_numpy() if label in piv["sum"].columns else np.zeros(len(days))
        c = piv[("count", label)].to_numpy() if label in piv["count"].columns else np.zeros(len(days))
        return s, c

    sa, ca = get(a)
    sb, cb = get(b)
    if ca.sum() < 30 or cb.sum() < 30:
        return (np.nan,) * 3
    point = sb.sum() / cb.sum() - sa.sum() / ca.sum()
    k = len(days)
    draws = rng.integers(0, k, size=(n_boot, k))
    ma = sa[draws].sum(axis=1) / np.maximum(ca[draws].sum(axis=1), 1e-12)
    mb = sb[draws].sum(axis=1) / np.maximum(cb[draws].sum(axis=1), 1e-12)
    lo, hi = np.percentile(mb - ma, [2.5, 97.5])
    return point, lo, hi


def sig(ci) -> str:
    if not np.isfinite(ci[0]):
        return "n/a"
    return "SIG" if (ci[1] > 0 or ci[2] < 0) else "ns "


def _profile(base: pd.DataFrame, scope: str) -> str:
    parts = []
    for lab in LABELS:
        g = base[base["lab"] == lab]
        if len(g) == 0:
            continue
        parts.append("%s: n=%d, crash %.1f%%, MAE %+.2f%%, fwd20 %+.2f%%" % (
            lab, len(g), g["crash"].mean() * 100, g["mae_pct"].mean() * 100,
            g["fwd20"].mean() * 100))
    return "   %-7s %s" % (scope, " | ".join(parts))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    P = load_panel(args.cache)
    P = P.dropna(subset=["mae_pct", "fwd20"]).reset_index(drop=True)
    if "date" not in P.columns:
        P["date"] = pd.to_datetime(P["trading_date"])
    P["country"] = np.where(P["sym"].isin(TSX), "CA", "US")
    PP = attach_labels(P)
    B = PP[PP["sym"].isin(BENCH.values())].copy()

    print("=" * 100)
    print("STEP 2 -- trend_type taxonomy validation at the deployment point")
    print("  overextension threshold: close > SMA200 * %.0f%%" % OVEREXTENSION_DEPTH_PCT)
    print("=" * 100)
    print("panel: %d sessions, %d symbols, %s .. %s" % (
        len(P), P["sym"].nunique(), P["date"].min().date(), P["date"].max().date()))

    for title, base in (("DOSSIER RISK (securities carrying the label)", PP),
                        ("BENCHMARK OWN RISK (SPY / XIU)", B)):
        print("\n-- %s --" % title)
        for scope in ("POOLED", "US", "CA"):
            sub = base if scope == "POOLED" else base[base["country"] == scope]
            if len(sub):
                print(_profile(sub, scope))

    pairs = [("Bull", "Overextended"), ("Bull", "Fading"), ("Bull", "Pullback"),
             ("Bull", "Bear"), ("Fading", "Pullback"), ("Pullback", "Bear")]
    for title, base in (("DOSSIER", PP), ("BENCHMARK", B)):
        print("\n-- %s pairwise contrasts, date-clustered bootstrap (B minus A) --" % title)
        for a, b in pairs:
            line = "   %-12s vs %-12s" % (b, a)
            for scope in ("POOLED", "US", "CA"):
                sub = base if scope == "POOLED" else base[base["country"] == scope]
                if not len(sub):
                    continue
                cr = _cluster_boot(sub, a, b, "crash", rng)
                ma = _cluster_boot(sub, a, b, "mae_pct", rng)
                fw = _cluster_boot(sub, a, b, "fwd20", rng)
                line += " | %s dCr %+6.2fpp %s dMAE %+5.2fpp %s dF20 %+5.2fpp %s" % (
                    scope[:2], cr[0] * 100, sig(cr), ma[0] * 100, sig(ma),
                    fw[0] * 100, sig(fw))
            print(line)

    print("\n-- within-year robustness (2023 and 2025 are the only years where")
    print("   every label co-exists at SPY) --")
    for year in (2023, 2025):
        sub = PP[PP["date"].dt.year == year]
        line = "   %d:" % year
        for a, b in pairs:
            cr = _cluster_boot(sub, a, b, "crash", rng)
            line += " | %s dCr %+6.2f %s" % (b, cr[0] * 100, sig(cr))
        print(line)

    print("\n-- reachability at the deployment point --")
    for symbol in BENCH.values():
        b = B[B["sym"] == symbol].sort_values("date")
        b["grp"] = (b["lab"] != b["lab"].shift()).cumsum()
        eps = b.groupby("grp").agg(lab=("lab", "first"), n=("lab", "size"))
        counts = b["lab"].value_counts().to_dict()
        ep = eps[eps["n"] >= 3]["lab"].value_counts().to_dict()
        print("   %s: %s" % (symbol, " | ".join(
            "%s %d sessions / %d episodes" % (l, counts.get(l, 0), ep.get(l, 0)) for l in LABELS)))

    print("\n-- overextension threshold sweep (deployment point) --")
    for thr in (6, 8, 10, 12):
        PX = attach_labels(P.copy(), overextension_depth_pct=thr)
        BX = PX[PX["sym"].isin(BENCH.values())]
        n_spy = int(((BX["sym"] == "SPY") & (BX["lab"] == "Overextended")).sum())
        n_xiu = int(((BX["sym"] == "XIU") & (BX["lab"] == "Overextended")).sum())
        cr = _cluster_boot(PX, "Bull", "Overextended", "crash", rng)
        fw = _cluster_boot(PX, "Bull", "Overextended", "fwd20", rng)
        print("   thr=+%-3d%% SPY n=%-5d XIU n=%-5d dCrash %+5.2fpp %s dFwd20 %+5.2fpp %s" % (
            thr, n_spy, n_xiu, cr[0] * 100, sig(cr), fw[0] * 100, sig(fw)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
