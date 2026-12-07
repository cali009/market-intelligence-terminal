# Fix: the Portfolio Intelligence tab was converting CAD holdings at a stale exchange rate

**Status:** complete, verified, deployed.
**Scope:** the Bank of Canada macro persistence path, the portfolio engine's FX
provenance, and the Portfolio Intelligence tab's rendering of both.

---

## 1. The defect

The Portfolio Intelligence tab (Phase 9) publishes three reference books that
mix USD and CAD holdings. Every CAD position is converted to the book's base
currency at the `FXUSDCAD` rate read from the `macro_observation` table.

That table was never being written to by the daily pipeline.

`scripts/run_daily_pipeline.py` Step 1 read:

```python
boc = BankOfCanadaValetAdapter()
boc_obs = boc.fetch_observations(["FXUSDCAD", "BD.CDN.10YR.DQ.YLD", "BD.CDN.2YR.DQ.YLD"], recent=5)
print(f"    Synced {len(boc_obs)} BoC observations (CAD/USD FX & Benchmark Bond Yields).")
```

It fetched the observations, printed a count, and discarded them. The
`INSERT` existed — in `scripts/sync_macro_and_fundamentals.py` — but that script
is called by nothing in the repository, the pipeline, or CI. It had been run by
hand at some point and had left `macro_observation` holding **10 rows per
series, dated 2026-09-24**, and it never moved again.

The consequence was a rate that was 73 days old behind a live-looking page:

| | |
|---|---|
| Published `cad_usd_rate` | **1.4136** (observed 2026-09-24) |
| Actually observed at the time | **1.4213** (2026-12-04), **1.4239** (2026-12-07) |
| Drift | 0.54% |
| CAD notional misstated by | **≈ $695 on a $175k book (0.43%)** |
| Tab badge said | `Live FX: BoC Valet Synced` |

The tab displayed **no as-of date at all**, so a reader had no way to tell a
current rate from one frozen for ten weeks. The disclaimer named the rate
(`1.4136`) but not its date.

Five other engines read the same stale table: cross-border parity, the
fundamentals engine, the news engine, the backtester and the macro-regime
engine.

### The second defect: a fabricated fallback

`src/engine/portfolio.py` carried:

```python
self.default_fx_rate = 1.4136  # CAD per USD fallback
```

returned whenever the `macro_observation` table could not be read. A database
fault or an empty table therefore published an invented exchange rate as
though it had been observed — and it was the *same* number the alerts engine
had already been stripped of, which `tests/test_alerts.py` pins as a retired
fabricated figure (`assert payload.get("fx_usdcad") != 1.4136`).

The browser had two more copies of the constant: a static `FX: 1.4136` badge
and a `1.4136` fallback in the currency-toggle and CSV-import paths.

---

## 2. What changed

### 2.1 Persistence — `src/data/boc_valet.py`

`BankOfCanadaValetAdapter` gained `sync()`, which fetches **and** upserts into
`macro_observation`, following the pattern already used by
`SovereignYieldEngine.sync()` and `VolatilityIndexEngine.sync()`:

```
INSERT INTO macro_observation (series_id, observation_date, knowledge_at, value, source, provenance_metadata)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT(series_id, observation_date) DO UPDATE SET ...
```

`provenance_metadata` is now stored as **valid JSON**. It was previously
`str(dict)`, which produced a Python repr with single quotes — not parseable
as JSON, despite the column being documented as "JSON string".

`sync()` also adds three readers:

- `latest_observation(series_id)` → the value **with its observation date**, or `None`
- `latest_observation_date(series_id)` → the date, or `None`
- `observation_age_days(series_id)` → whole days since that observation, or `None`

**Vendor-outage behaviour** follows the house rule: a BoC outage does not abort
the sync. The previously stored rows remain the fallback and the sync reports
`vendor_error` so the caller can publish the age of what it is using. Only a
total failure that leaves nothing stored at all raises — at that point there is
genuinely no rate input.

### 2.2 One implementation, not two

`scripts/sync_macro_and_fundamentals.py` carried its own copy of the same
`INSERT`, with its own `ON CONFLICT` clause and its own `str(dict)`
provenance. It now delegates to `boc.sync()`, so the persistence logic lives in
exactly one place. The script is not called by the pipeline or CI — it remains
a standalone utility for a manual run — but it now writes the same rows with
the same provenance, and reports the same vendor-outage behaviour.

### 2.3 The pipeline — `scripts/run_daily_pipeline.py`

Step 1 now calls `boc.sync(recent=30)` and prints what was written and the date
written through. A vendor failure prints a warning naming the age of the
fallback; a total failure re-raises rather than publishing an invented rate.

The old message, `Synced N BoC observations`, was itself misleading — it
implied a persistence that never happened. The new one reports rows written.

### 2.4 The portfolio engine — `src/engine/portfolio.py`

- **The fallback constant is gone.** `get_cad_usd_rate()` now raises
  `RuntimeError` when no `FXUSDCAD` observation is stored, naming the series
  and the remedy. A portfolio whose CAD leg is converted at an invented rate is
  not a portfolio figure.
- `get_cad_usd_quote()` returns the rate **with** its observation date, source
  and age.
- `fx_exposure` now publishes `cad_usd_rate_observation_date`,
  `cad_usd_rate_source` and `cad_usd_rate_age_days`.
- The DUAL-CURRENCY disclaimer names the observation date, and states the age
  when it is non-zero.

### 2.5 The tab — `web/index.html`

- The header badge no longer claims `Live FX: BoC Valet Synced`. It renders
  the rate and the date: **`FX: 1.4239 CAD/USD · 2026-12-07`**. A rate more
  than seven days old turns the badge amber.
- The FX panel shows the conversion rate, its observation date and its source.
- The three hard-coded `1.4136` fallbacks are gone. When no observed rate is
  published, no currency conversion is applied and the badge says
  `FX rate unavailable` — the book is not silently converted at a constant.

---

## 3. Verification

### Tests — `tests/test_macro_fx_provenance.py` (14 tests, all passing)

| Contract | Test |
|---|---|
| `sync()` persists what it fetches, per series | `test_sync_persists_fetched_observations` |
| A repeat sync updates in place rather than duplicating | `test_sync_is_idempotent_on_repeat` |
| `provenance_metadata` is valid JSON, not a Python repr | `test_sync_stores_provenance_as_valid_json` |
| A vendor outage falls back to stored rows and reports the error | `test_vendor_outage_falls_back_to_stored_rows` |
| A total failure with nothing stored is fatal | `test_total_failure_with_nothing_stored_is_fatal` |
| `latest_observation` returns `None`, never a constant | `test_latest_observation_returns_none_when_nothing_stored` |
| The age is measured from the stored date | `test_observation_age_days_is_measured_from_the_stored_date` |
| The portfolio engine refuses to fabricate a rate | `test_portfolio_refuses_to_fabricate_an_fx_rate` |
| The rate used is the stored observation | `test_portfolio_fx_rate_comes_from_a_stored_observation` |
| The published feed carries date, source and age | `test_published_portfolio_feed_carries_fx_provenance` |
| The disclaimer names the observation date | `test_published_fx_disclaimer_names_the_observation_date` |
| The published rate equals the newest stored observation | `test_published_fx_rate_is_the_observed_one_not_the_retired_constant` |
| The UI makes no unsourced live-rate claim | `test_ui_does_not_claim_live_fx_without_a_date` |

### Measured results

- `macro_observation`: 30 rows per series → **40**, spanning 2026-09-10 → **2026-12-07**
- Published `cad_usd_rate`: **1.4136** → **1.4239**, observed **2026-12-07**, age 0 days
- Portfolio market value: $175,466.98 → **$178,139.07** (the stale rate was
  overstating the CAD leg's USD value by ≈ $2,672)
- Portfolio tab in the browser: 8 holdings rows, 4 KPI cards, circuit-breaker
  banner, correlation clusters, FX panel and stress replays all rendered,
  **0 console errors, 0 uncaught exceptions**
- FX badge: `FX: 1.4239 CAD/USD · 2026-12-07`
- Honesty self-check: **12/12**
- Compliance linter: **66 files, 0 violations**
- All 163 Quant Intel dossiers unchanged (103 US `Pullback`, 60 CA `Bull`)

### Regression check

The five portfolio test failures were re-proven pre-existing by running the
same suites against a pristine checkout of `origin/main` with the origin
database:

| Suite | pristine `origin/main` | this branch |
|---|---|---|
| `test_portfolio_release.py` | 2 failed, 6 passed | 2 failed, 6 passed |
| `test_portfolio*.py` (5 files) | 3 failed, 40 passed, 1 xfailed | 3 failed, 40 passed, 1 xfailed |

Identical. This change introduces no new failures.

---

## 4. Remaining known defects (not addressed here)

- **`src/engine/sovereign_yield_curve.py` still publishes 22 hardcoded yields.**
  The live curve reports a CA−US 10Y spread of −73 bps, while the observed
  2026-12-03 data implies −124 bps (US 10Y 5.08%, CA 10Y 3.84%). Treasury.gov
  publishes all eleven tenors and Bank of Canada Valet publishes 2Y–10Y, so the
  curve can be built from observation; it has not been.
- **`days_to_liquidate` reads `0.01 d` for every holding.** The
  `max(0.01, …)` floor binds because the positions are tiny relative to
  liquidity — AAPL's true value is 0.00002 d against $42M ADV. The arithmetic is
  right; the presentation is not.
- **Every holding publishes exit score 75 with `PROFIT_TARGET_HIT`**, because
  `profit_target` is `cost_basis × 1.15` and the reference books were seeded
  with cost bases far below current prices.

---

## 5. Files touched

| File | Change |
|---|---|
| `src/data/boc_valet.py` | `sync()`, `latest_observation()`, `latest_observation_date()`, `observation_age_days()`, JSON provenance |
| `scripts/run_daily_pipeline.py` | Step 1 persists; reports rows written and the date |
| `scripts/sync_macro_and_fundamentals.py` | Delegates to `boc.sync()`; the duplicate INSERT is gone |
| `src/engine/portfolio.py` | No fallback constant; fails closed; publishes rate date/source/age; disclaimer names the date |
| `web/index.html` | Provenance badge; FX panel shows date; three hard-coded `1.4136` fallbacks removed |
| `tests/test_macro_fx_provenance.py` | New — 14 contracts |
| `scripts/portfolio_tab_probe.mjs` | New — drives the shipped bundle and asserts the FX provenance renders |
| `data/market_intel.db` | `macro_observation` backfilled and current |
| `data/feeds/portfolio.json`, `public/api/portfolio.json` | Regenerated with the observed rate and its date |
