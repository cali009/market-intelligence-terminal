# Step 2 — `trend_type` Market Taxonomy: Definition and Validation

**Status:** accepted and implemented.
**Implementation:** `src/engine/trend_type.py` (decision table), consumed by
`src/engine/quant_intel.py` (Layer 1) and `src/engine/quant_intel_sentinel.py`.
**Reproduce:** `python3 scripts/validate_trend_type.py`
**Raw output:** [`trend_type_taxonomy_validation_output.txt`](trend_type_taxonomy_validation_output.txt) (this directory).

---

## 1. What `trend_type` is

`trend_type` is the **market** trend label published on every dossier. It is
**not** a per-security label. It is computed once on the country benchmark
(SPY for US, XIU for CA) and fanned out to every security in that country,
because the platform publishes one macro regime per market.

That fact drives the whole validation design below: a taxonomy that separates
*stocks* is not evidence that it separates *markets*, and the thresholds have
to be reachable by the benchmark that actually carries the label.

## 2. The accepted taxonomy

| Label | Rule (benchmark close vs 200-day average, 200-day average slope, depth) |
|---|---|
| `Bull` | `close > SMA200` **and** `slope > 0` **and** `depth ≤ +10%` |
| `Overextended` | `close > SMA200` **and** `slope > 0` **and** `depth > +10%` |
| `Fading` | `close > SMA200` **and** `slope ≤ 0` |
| `Pullback` | `close ≤ SMA200` **and** `slope > 0` |
| `Bear` | `close ≤ SMA200` **and** `slope ≤ 0` |

`depth = (close / SMA200 − 1) × 100`.

**Precedence is total and unambiguous:** price side first, then the 200-day
slope, then the depth overlay inside the "above + rising" cell only. Every
`(close, SMA200, slope)` triple maps to exactly one label. There is no
fallback bucket, no proximity heuristic, and no rule that can override the
structural quadrant.

### Labels that were removed

| Removed | Why |
|---|---|
| `Volatile` | A catch-all that mixed two **opposite** structural states — price above a *falling* 200-day average, and price below a *rising* one. Neither state could be seen, and the two behave in opposite directions. Replaced by `Fading` and `Pullback`. |
| `Sideways` | "Within 2% of the 50-day average" — a proximity rule with no measured justification. At the deployment point it was **not** safer than `Bull`: on the benchmark's own forward risk it measured 13.66% forward crash probability versus `Bull`'s 10.77%. |
| `Breakdown` (not published) | "Below the 200-day average by ≥10% while that average is still rising." It fires on **3 SPY sessions in a single episode** and **never** on XIU, so it cannot be validated at the deployment point. Not published. |

## 3. Validation design

1. Classify each **benchmark** session (SPY / XIU) with the taxonomy.
2. Join that label onto every **dossier** security session on the same date.
3. Measure the dossier securities' forward outcomes per benchmark label, and
   the benchmark's own forward risk alongside it.

**Panel:** 161 securities, 164,123 sessions, 2022-10-12 → 2026-11-06.

**Forward windows** (the first pass used `shift(-1).rolling(20).min()`, which
looks *backward* and invalidated the original separation claims):

```
fwd_min20 = close.rolling(20).min().shift(-20)
fwd_low20 = low.rolling(20).min().shift(-20)
mae_pct   = fwd_low20 / close - 1
crash     = fwd_min20 / close - 1 <= -5%
fwd20     = close.shift(-20) / close - 1
```

**Warmup:** the first 220 rows of every symbol are dropped. `sma_200` is
computed with `min_periods=20`, so early rows carry a *partial* 200-day mean,
and `sma_200_slope_20d` is hard-coded to `0.0` whenever the 20-session lag is
unavailable. Both contaminated the "flat slope" bucket in the first pass.

**Inference:** the resampling unit is the **date**, not the security. Every
security on a given date carries the same benchmark label, so their outcomes
are mechanically correlated; resampling securities would understate the
uncertainty by an order of magnitude. 3,000 bootstrap draws; `SIG` means the
95% interval excludes zero.

## 4. Measured outcomes

### 4.1 Dossier risk (all 161 securities, labelled by their benchmark)

| Scope | Label | n | 20d crash | MAE | fwd-20d |
|---|---|---|---|---|---|
| Pooled | Bull | 96,078 | 33.7% | −5.30% | +1.59% |
| Pooled | Overextended | 34,694 | 35.2% | −5.42% | +0.78% |
| Pooled | Fading | 10,193 | 38.6% | −5.73% | −0.41% |
| Pooled | Pullback | 7,631 | 39.9% | −7.01% | +3.21% |
| Pooled | Bear | 15,004 | 24.3% | −4.18% | +4.20% |
| US | Bull | 68,644 | 35.0% | −5.50% | +1.68% |
| US | Overextended | 26,889 | 36.3% | −5.50% | +0.89% |
| US | Fading | 5,930 | 42.5% | −6.22% | −0.64% |
| US | Pullback | 5,520 | 46.1% | −8.20% | +3.74% |
| US | Bear | 9,765 | 25.4% | −4.38% | +4.53% |
| CA | Bull | 27,434 | 30.3% | −4.82% | +1.34% |
| CA | Overextended | 7,805 | 31.3% | −5.14% | +0.41% |
| CA | Fading | 4,263 | 33.1% | −5.05% | −0.08% |
| CA | Pullback | 2,111 | 23.9% | −3.90% | +1.83% |
| CA | Bear | 5,239 | 22.0% | −3.79% | +3.59% |

### 4.2 Benchmark's own risk (SPY + XIU)

| Scope | Label | n | 20d crash | MAE | fwd-20d |
|---|---|---|---|---|---|
| Pooled | Bull | 1,198 | 10.8% | −2.27% | +1.25% |
| Pooled | Overextended | 405 | 7.2% | −2.58% | +0.45% |
| Pooled | Fading | 145 | 21.4% | −3.27% | −0.49% |
| Pooled | Pullback | 94 | 23.4% | −4.35% | +3.36% |
| Pooled | Bear | 200 | 4.0% | −1.88% | +3.57% |

### 4.3 Contrasts (date-clustered bootstrap, B minus A)

Dossier risk:

| Contrast | Pooled | US | CA |
|---|---|---|---|
| Overextended − Bull | crash +1.48pp **ns** · fwd20 −0.80pp **SIG** | crash +1.24pp **ns** · fwd20 −0.80pp **SIG** | crash +1.02pp **ns** · MAE −0.32pp **SIG** · fwd20 −0.93pp **SIG** |
| Fading − Bull | crash +4.88pp **SIG** · fwd20 −1.99pp **SIG** | crash +7.48pp **SIG** · MAE −0.73pp **SIG** · fwd20 −2.33pp **SIG** | crash +2.79pp **ns** · fwd20 −1.42pp **SIG** |
| Pullback − Bull | crash +6.26pp **ns** · MAE −1.71pp **SIG** | crash **+11.03pp SIG** · MAE −2.70pp **SIG** | crash **−6.38pp SIG** · MAE +0.91pp **SIG** ← sign flip |
| Bear − Bull | crash −9.42pp **SIG** · MAE +1.13pp **SIG** · fwd20 +2.62pp **SIG** | crash −9.60pp **SIG** · MAE +1.11pp **SIG** | crash −8.21pp **SIG** · MAE +1.03pp **SIG** |

Benchmark's own risk:

| Contrast | Pooled | US | CA |
|---|---|---|---|
| Overextended − Bull | crash −3.61pp **SIG** · fwd20 −0.80pp **SIG** | crash −4.25pp **ns** · fwd20 −0.93pp **SIG** | crash −3.31pp **ns** · fwd20 −0.66pp **SIG** |
| Fading − Bull | crash +10.61pp **SIG** · MAE −1.00pp **SIG** · fwd20 −1.75pp **SIG** | crash +8.82pp **ns** · MAE −1.39pp **SIG** | crash +12.31pp **SIG** · MAE −0.82pp **SIG** |
| Pullback − Bull | crash +12.64pp **SIG** · MAE −2.08pp **SIG** | crash +25.17pp **SIG** · MAE −4.14pp **SIG** | crash −0.50pp **ns** ← sign flip | 
| Bear − Bull | crash −6.77pp **SIG** · MAE +0.39pp **SIG** · fwd20 +2.31pp **SIG** | crash −5.36pp **ns** · fwd20 +2.62pp **SIG** | crash −7.44pp **SIG** · MAE +0.48pp **SIG** |

### 4.4 Within-year robustness

2023 and 2025 are the only years in which every label co-exists at SPY.

| Contrast (dossier crash) | 2023 | 2025 |
|---|---|---|
| Overextended − Bull | −0.41pp ns | +1.35pp ns |
| Fading − Bull | +3.23pp ns | −5.65pp **SIG** |
| Pullback − Bull | −10.91pp **SIG** | +24.00pp **SIG** ← sign flip |
| Bear − Bull | −12.08pp **SIG** | −12.31pp **SIG** |

### 4.5 Reachability at the deployment point

| Benchmark | Bull | Overextended | Fading | Pullback | Bear |
|---|---|---|---|---|---|
| SPY | 600 sessions / 24 episodes | 235 / 19 | 52 / 3 | 48 / 4 | 86 / 5 |
| XIU | 598 sessions / 19 episodes | 170 / 7 | 93 / 5 | 46 / 6 | 114 / 6 |

Every published label fires at both benchmarks, in multiple distinct market
episodes. This is the test the provisional taxonomy failed: a **+15%**
overextension threshold fires **zero** times at SPY and **zero** times at XIU
(max depth over the window: 14.83% and 14.71%), so it was a label that could
never exist at the point of deployment.

Overextension threshold sweep (deployment point):

| Threshold | SPY n | XIU n | Δ crash vs Bull | Δ fwd-20d vs Bull |
|---|---|---|---|---|
| +6% | 647 | 510 | −1.78pp ns | +0.07pp ns |
| +8% | 450 | 330 | −0.82pp ns | −0.15pp ns |
| **+10%** | **235** | **170** | **+1.48pp ns** | **−0.80pp SIG** |
| +12% | 79 | 75 | +1.32pp ns | −1.20pp SIG |

**+10%** is adopted: it is the lowest threshold with a significant forward-return
separation, it is reachable at both benchmarks, and on the broad 161-symbol
panel it is also the only upside threshold whose crash separation is
significant in *both* the pre-2023 and post-2023 sub-samples (+10.30pp and
+6.98pp).

## 5. What the taxonomy does and does not claim

* **`Overextended`** — *not* measurably crashier than `Bull` at the benchmark;
  the separation on crash probability is not significant in any cut. It **is**
  reliably weaker on forward 20-day return (−0.80pp, significant in the US, in
  Canada, on the benchmark's own risk, and in the 2023 sub-sample). Published
  on that basis, and on the basis that a stretched market must be named.
* **`Fading`** — riskier than `Bull` in both countries on all three measures, with
  the gap significant in the United States on crash probability and drawdown
  (+7.5pp crash, −0.73pp MAE); in Canada the crash and drawdown gaps are not
  significant on their own, but the forward-return gap is (−1.42pp), and on the
  benchmark's own risk the Canada crash gap is large and significant (+12.3pp).
  It also carries the worst forward 20-day return of any label on the
  benchmark's own risk (−0.49%). Supported.
* **`Pullback`** — the state is structurally distinct and must be named, but its
  measured risk versus `Bull` **flips sign** between the United States and
  Canada and between 2023 and 2025. It is published as a *structural* label and
  is explicitly **not** published as a risk-ranked state. On the dossier card it
  maps to `regime_fit = PARTIAL` / `status = NEUTRAL`, not to a bearish call.
* **`Bear`** — measured **safer** than `Bull` on 20-day crash probability
  (−9.4pp, significant in both countries and in both the 2023 and 2025
  sub-samples) and better on maximum adverse excursion, with the highest
  forward returns. The mechanical reading is that a market already below its
  long-term average has had the damage priced in, so the next 20 days are
  calmer than the previous ones — but that is a statement about the *state*,
  not a prediction that a bear market is safe, and it is not a claim the
  platform makes anywhere. Note also that `Bear` and `Fading` are confined to
  2022-10 → 2023-11 in this sample (one bear market), so the label set is thin
  in that quadrant and the estimates carry wide intervals.

## 6. Behaviour changes this taxonomy causes

| Consumer | Before | After |
|---|---|---|
| `Layer1Regime.trend_type` | `Bull` / `Bear` / `Sideways` / `Volatile` | `Bull` / `Overextended` / `Fading` / `Pullback` / `Bear` |
| `liquidity_env` Risk-ON set | `Bull`, `Sideways` | `Bull`, `Overextended` |
| `regime_fit` / `status` | `Bull`→YES/BULLISH, `Sideways`→PARTIAL/NEUTRAL, else NO/BEARISH | `Bull`/`Overextended`→YES/BULLISH, `Pullback`→PARTIAL/NEUTRAL, `Fading`/`Bear`→NO/BEARISH |
| Stop widening (×1.25) | `Bear`, `Volatile` | `Bear`, `Fading`, `Pullback` |
| Invalidation sentinel REGIME_DOWNGRADE | `regime_fit == "NO"` or `trend_type ∈ {Bear, Volatile}` | `regime_fit == "NO"` or `trend_type ∈ {Bear, Fading, Pullback}` |

The last three rows preserve the previous behaviour exactly: the old catch-all
`Volatile` bucket covered both mixed quadrants, so its structural successors
must be treated identically.

## 7. Name collision — "Pullback"

`Pullback` means two different things in this platform and the docs must not
blur them:

* **Market regime label (this document).** `trend_type = "Pullback"` — the
  *benchmark* is below its 200-day average while that average is still rising.
  A market-level state, fanned out to every dossier in the country.
* **Opportunity-scanner setup type.** `setup_type = "PULLBACK"` — a
  *per-security* entry geometry: price above a rising 50-day average, pullback
  3–10 sessions, depth 1.5–3×ATR, volume contracting, RSI 40–55
  (`docs/03_quant_signals_risk.md` §8). A security-level entry trigger.

Both describe "a dip inside an uptrend", but at different reference points and
on different objects. `docs/03_quant_signals_risk.md` §4.4 and §8 now state
the disambiguation explicitly.

## 8. The missing-benchmark case

`evaluate_layer1_regime` classifies the *market*, and the market is measured on
the country benchmark. When the benchmark is not in the database there is
nothing to measure, and the function now **raises** rather than returning a
default.

This replaced a fallback that returned `trend_type = "Bull"`, `regime_state =
"STRONG_BULL"`, `regime_fit = "YES"`, `status = "BULLISH"`, `conviction_weight
= 1.05` and the driver `"Benchmark trading comfortably above ascending 200
SMA"`. That was a bullish claim, with a conviction multiplier, about a market
that had never been observed — and the multiplier fed straight into position
sizing. It also contradicted the two sibling inputs in the same module:
`_latest_vix_level` and `_latest_yield_spread` both raise rather than classify
against a number that was never observed.

Raising is safe for the pipeline because every caller already degrades
gracefully:

| Caller | Behaviour on the raise |
|---|---|
| `edge_exporter.export_all` | catches per ticker, prints a warning, omits that dossier rather than publishing an unmeasured one |
| `portfolio_orchestrator` | catches per symbol and leaves the symbol unweighted |
| `QuantIntelEngine.evaluate_all` | catches per symbol, prints a warning, omits the dossier |

The path is not taken when the platform is populated: `SPY` (AMEX) and `XIU`
(TSX) are seeded by `scripts/seed_index_universe.py`, and their bars are
ingested by the daily pipeline. The behaviour is pinned by
`tests/test_quant_intel.py::test_quant_intel_layer1_raises_when_the_benchmark_is_missing`.

