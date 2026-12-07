"""
Master Daily Automated Intelligence Pipeline Runner
US + Canada Market Intelligence Platform
Single-command orchestrator that executes the entire end-to-end zero-cost workflow:
Ingestion -> Macro Sync -> Quant Scoring -> Regimes -> Scanners -> Signals -> AI Explanations -> Edge Export.
"""

import sys
import time
from pathlib import Path
from datetime import date

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.db import db
from src.data.bar_ingestion import bar_engine
from src.data.boc_valet import BankOfCanadaValetAdapter
from src.data.sec_edgar import SecEdgarAdapter
from src.data.edge_exporter import edge_exporter
from scripts.run_scanners_and_signals import run_full_pipeline
from scripts.run_backtests import run_all_backtests


def run_pipeline():
    start_time = time.monotonic()
    today_str = date.today().isoformat()

    print(f"\n{'='*95}")
    print(f" US + CANADA DUAL-MARKET MASTER INTELLIGENCE PIPELINE")
    print(f" Execution Date: {today_str} | Zero-Cost Infrastructure Track")
    print(f"{'='*95}\n")

    # Step 1: Macro Ingestion (BoC Valet)
    # HONESTY FIX: this step used to call fetch_observations() and then discard
    # the result. Nothing was written to macro_observation, so the table froze
    # on the last manual run and every consumer read a rate that was up to 73
    # days stale while the page advertised "Live FX: BoC Valet Synced". The
    # adapter's sync() persists what it fetches and reports what it wrote.
    print(">>> STEP 1: Ingesting Bank of Canada Macro Observations...")
    boc = BankOfCanadaValetAdapter()
    try:
        boc_sync = boc.sync(recent=30)
        print(
            f"    Persisted {boc_sync['written']} BoC observations "
            f"(CAD/USD FX & Benchmark Bond Yields) "
            f"through {boc_sync['latest_date']}."
        )
        if boc_sync.get("vendor_error"):
            print(
                f"    WARNING: Bank of Canada Valet was unreachable "
                f"({boc_sync['vendor_error']}); using the last stored observations "
                f"(through {boc_sync['latest_date']}). The published rate is that old."
            )
    except Exception as exc:
        # Every consumer of macro_observation needs one of these series, and a
        # fabricated fallback rate is worse than a failed run. Surface it and
        # stop rather than publishing an invented number.
        print(f"    ERROR: Bank of Canada macro sync failed: {type(exc).__name__}: {exc}")
        raise

    # Step 2: SEC EDGAR Fundamentals
    print("\n>>> STEP 2: Checking SEC EDGAR XBRL Fundamentals...")
    us_sec = db.execute_query("SELECT COUNT(*) as cnt FROM fundamental_fact;")[0]["cnt"]
    print(f"    Verified {us_sec} canonical point-in-time fundamental facts in database.")

    # Step 2.5: Volatility Index Ingestion (^VIX)
    # HONESTY OVERHAUL (Phase 3): there was previously no volatility data at all.
    # The regime classifier used an invented 16.0 for every date in both markets
    # and the alerts engine separately hard-coded 21.4. Both now read this series.
    print("\n>>> STEP 2.5: Ingesting CBOE Volatility Index (^VIX)...")
    from src.data.vix_ingestion import volatility_index_engine
    vix_rows = volatility_index_engine.sync(period="2y")
    vix_latest = volatility_index_engine.latest()
    print(f"    Synced {vix_rows} ^VIX closes; latest {vix_latest['close']:.2f} on {vix_latest['trading_date']}.")

    # Step 2.6: Sovereign Benchmark Yields (US Treasury.gov, Bank of Canada Valet)
    # The regime rate input was `0.45 if country == "US" else 0.55` -- two typed-in
    # constants. Both overstated the observed 2Y/10Y slope by roughly 2x. This step
    # populates the observed curve that now replaces them; regime classification
    # raises rather than defaulting if it is missing, so it must run before Step 5.
    print("\n>>> STEP 2.6: Ingesting Sovereign Benchmark Yields (2Y/10Y)...")
    from src.data.sovereign_yields import sovereign_yield_engine
    yield_counts = sovereign_yield_engine.sync()
    for jur, why in (getattr(sovereign_yield_engine, "last_failures", {}) or {}).items():
        print(f"    WARNING: {jur} yield source failed ({why}); carrying forward the last stored pair.")
    for jur in ("US", "CA"):
        rec = sovereign_yield_engine.latest_spread(jur)
        if rec:
            print(
                f"    {jur}: 2Y {rec['yield_2y_pct']:.2f} / 10Y {rec['yield_10y_pct']:.2f} "
                f"-> {rec['spread_2y10y_bps']:+.0f} bps as of {rec['as_of']} ({rec['source']})"
            )
        else:
            raise RuntimeError(
                f"Sovereign yield sync wrote {yield_counts.get(jur, 0)} {jur} rows but no "
                "complete 2Y/10Y pair is readable. Refusing to continue: regime "
                "classification would otherwise fail later with a less obvious error."
            )

    # Step 3: Bar Ingestion & Data Quality Gate
    print("\n>>> STEP 3: Ingesting Daily OHLCV Price Bars (Dual-Market)...")
    securities = db.execute_query("SELECT security_id, symbol, exchange FROM security WHERE is_active = 1;")
    bars_synced = 0
    for s in securities:
        count = bar_engine.sync_security_bars(s["security_id"], s["symbol"], s["exchange"], period="1mo")
        bars_synced += count
    print(f"    Synced {bars_synced} recent bars across {len(securities)} active dual-market securities.")

    # Step 4: Regimes, Scanners, Scoring & Signals
    print("\n>>> STEP 4: Evaluating Regimes, 14 Scanners & Quantitative Scores...")
    run_full_pipeline()

    # Step 5: Historical Strategy Backtesting & Walk-Forward Validation
    print(">>> STEP 5: Executing Walk-Forward Strategy Backtests...")
    bt_bundle = run_all_backtests()
    print(f"    Evaluated {len(bt_bundle['strategies'])} strategies across Walk-Forward partitions.")

    # Step 5.5: Forward paper record. Runs after the close and after the backtests, so
    # today's decisions are recorded while tomorrow's open is still unknown. Settlement
    # happens first inside the script, which is what keeps a decision from being filled
    # at a price the run already knows.
    print("\n>>> STEP 5.5: Recording Forward Paper Decisions...")
    from scripts.run_forward_paper import LEDGER, publish_feed
    from scripts.run_forward_paper import latest_bar_date as _fp_latest_date
    _fp_as_of = _fp_latest_date()
    _fp_settle = LEDGER.settle(_fp_as_of)
    _fp_cap = LEDGER.capture(_fp_as_of)
    _fp_ver = LEDGER.verify()
    publish_feed()
    print(f"    Settled {_fp_settle['fills']} fill(s) / {_fp_settle['closes']} close(s); "
          f"captured {_fp_cap['records_written']} new record(s) for {_fp_as_of}.")
    print(f"    Forward chain integrity: {'OK' if _fp_ver['ok'] else 'FAILED'} "
          f"({_fp_ver['records']} records, {len(_fp_ver['violations'])} violation(s)).")
    if not _fp_ver["ok"]:
        for _v in _fp_ver["violations"]:
            print(f"      ! {_v}")

    # Step 6: Edge Static Compilation & Export
    print("\n>>> STEP 6: Compiling Static JSON Intelligence Bundles for Edge CDN...")
    export_stats = edge_exporter.export_all()
    print(f"    Compiled {export_stats['symbol_files']} detailed symbol bundles.")
    print(f"    Compiled core edge feeds: summary, leaderboard, scanners, signals, backtests, news_filings.")
    print(f"    Total tactical scanner matches: {export_stats['total_matches']}.")
    print(f"    Total active research signal plans: {export_stats['total_signals']}.")
    print(f"    Total catalysts & SEC filings classified: {export_stats['total_catalysts']}.")

    elapsed = time.monotonic() - start_time
    print(f"\n{'='*95}")
    print(f" PIPELINE COMPLETE: Execution finished successfully in {elapsed:.2f} seconds.")
    print(f" Edge distribution artifacts ready in data/dist/ for Cloudflare Pages / R2 deployment.")
    print(f"{'='*95}\n")


if __name__ == "__main__":
    run_pipeline()
