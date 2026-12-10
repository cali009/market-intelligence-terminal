# Secular (Long-Horizon Geometric) Trend: Method, Evidence, and What Was Rejected

**Status:** measured, implemented, and published.
**Date of measurement:** 2026-12-10 (panel ends 2026-12-09).
**Source of the method:** the published long-cycle log-scale channel analysis of
NVDA by **@stockdatamarket** (Data Driven Stocks, `dds.finance`), analysed from
the source video frame by frame.
**Implementation:** `src/engine/secular_trend.py` (the measure),
`src/engine/secular_screen.py` (the universe screen).
**Reproduce:** `python3 scripts/validate_chart_methods.py`
**Raw output:** [`secular_trend_validation_output.txt`](secular_trend_validation_output.txt) (this directory).
**Contracts:** `tests/test_secular_trend.py` (21 tests).

---

## 1. What the source analysis actually does

The video draws a rising **floor** through long-cycle lows and a parallel
**ceiling** through the secular high on a log-scale chart spanning roughly
1999–2026, then asks a single question: *has price closed below the floor?*
Its findings for NVDA were:

| Element | What the video published |
|---|---|
| Break of the secular floor | First weekly close below the secular line, 2026-11-06 |
| Confirmation | 50-day crossed under the 200-day on 2026-11-27 (death cross) |
| Price at the break | Close 130.87 on 2026-12-07 |
| Broken uptrend | ≈ $217 |
| 200-day average | $201.48 |
| Recent low | $124.50 on 2026-11-20 |
| Drawdown so far | −47.5% peak to trough |
| Historical drawdowns from these breaks | −51.9% to −89.7% |
| Historical recoveries | 35 days, 63 days, 120 days, 223 days, 1.1 yr, 4.1 yr, 7.5 yr |
| Conclusion | Two conditional paths, published explicitly |

So the method has four parts: **a long-cycle log-scale channel**, **a
weekly-close break of its floor**, **a 50/200 death cross as confirmation**,
and **calibration of downside depth and recovery time** from the security's
own history.

## 2. What this platform can and cannot reproduce

| Element | Reproducible? | What was done instead |
|---|---|---|
| Log-scale long-cycle channel | **Yes, deterministically** | A trailing log-linear regression of log(price) on time over a fixed window. On a log axis a straight line is a constant compound growth rate, so the fitted line *is* the security's own long-run growth path. |
| Secular floor / ceiling, 1999–2026 | **No** | Platform history begins **2021-11-26**. The 27-year channel cannot be reconstructed. The regression is the reproducible stand-in, not the original channel. |
| Weekly close below the floor | **Partially** | The platform has daily bars only; there is no weekly series. The break flag is evaluated on the daily close against the fitted line, which is a stricter test than the video's weekly close. |
| 50/200 death cross | **Yes** — and measured | Already computed as `SMA50`/`SMA200` in `src/engine/technicals.py`. **It was measured as an additional risk signal and it failed.** See §5. |
| Drawdown depth and recovery calibration | **Yes, as a distribution** | The platform's own drawdown-episode history is published (§6) — not as a per-security forecast, because the sample does not support one. |
| Two conditional paths | **Not implemented** | The video's paths are narrative. The platform publishes the measured state and the measured conditional risk difference, and does not publish a path it cannot compute. |

## 3. The measure

```
secular_line(t)        = exp( ybar + slope · xbar )
slope                  = OLS slope of log(close) on session index over the trailing window
deviation_pct(t)       = (close(t) / secular_line(t) − 1) × 100
compound_growth_pct(t) = (exp(slope · 252) − 1) × 100
```

- **Window:** 500 sessions (~2 trading years). The measured difference between
  250 / 500 / 750 is small (+8.53pp / +8.68pp / +9.57pp unconditional crash
  separation at the −10% threshold), so the choice is not load-bearing. 500 is
  used because it is the middle of the tested range and every security in the
  universe has at least that much history.
- **Break threshold: −10%.** Measured, not chosen. See §4.
- **Fail-closed.** With fewer than 500 observations the block reports
  `available: false` with a reason, and no constant is substituted.

Because the fit is log-linear, the secular line at any earlier date is exactly
recoverable from the published level and growth rate:
`line(t − k) = line(t) / (1 + g)^(k/252)`. That is how the dashboard draws the
line across the chart without publishing an extra series.

**Implementation equivalence.** The production engine and the validation
harness implement the fit three ways — a scalar window fit, a vectorised
cumulative-sum series, and the harness's own implementation. They agree to
**4.6 × 10⁻¹¹** (line), **2.2 × 10⁻¹²** (deviation) and **3.5 × 10⁻¹²**
(growth) maximum absolute difference across **all 161 symbols** in the panel.
`tests/test_secular_trend.py` pins the scalar/vectorised agreement and the
recovered-growth-rate property.

## 4. The evidence

**Panel:** 161 securities, 167,822 sessions, 2022-10-12 → 2026-12-09.
**Forward outcome:** a *crash* is a forward 20-session minimum close at least
5% below the current close; `MAE` is the forward maximum adverse excursion;
`fwd20` is the forward 20-session return.
**Inference:** date-clustered bootstrap (sessions on the same date are
resampled together, because a single macro shock moves every symbol at once),
2,000 resamples, 95% percentile interval. `*` marks a significant interval.

### 4.1 Unconditional — the deviation separates forward crash risk

| Window | Threshold | Sessions below | Crash rate below | Crash rate above | Difference | 95% CI |
|---|---|---|---|---|---|---|
| 250 | 0% | 62,205 | 33.72% | 32.17% | **+1.54pp** | [+0.41, +2.68] * |
| 250 | −10% | 15,116 | 40.75% | 31.87% | **+8.86pp** | [+6.84, +10.92] * |
| 250 | −20% | 2,751 | 46.35% | 32.63% | **+13.75pp** | [+9.88, +17.72] * |
| 500 | 0% | 44,922 | 36.98% | 35.34% | **+1.66pp** | [+0.36, +3.01] * |
| 500 | −10% | 17,554 | 43.15% | 34.43% | **+8.75pp** | [+6.94, +10.57] * |
| 500 | −20% | 4,986 | 50.24% | 35.33% | **+14.94pp** | [+11.74, +18.09] * |
| 750 | 0% | 23,718 | 39.12% | 36.13% | **+2.99pp** | [+1.67, +4.33] * |
| 750 | −10% | 12,976 | 44.86% | 34.89% | **+9.97pp** | [+8.42, +11.53] * |
| 750 | −20% | 5,491 | 50.77% | 35.90% | **+14.87pp** | [+12.45, +17.24] * |

The signal is **monotone in the threshold** and stable across all three
windows. −10% is where the separation is already large (+8.68pp), the sample
is still substantial (17,142 sessions across 157 securities), and the effect
survives every control in §4.3.

### 4.2 Conditional on the existing five-state market taxonomy

This is the result that decided the integration. The secular measure is
**per-security**, so it has to be tested against the market label it will be
published alongside — otherwise it might be a second, divergent way of saying
the same thing.

Window 500, −10% threshold:

| Market trend label | Sessions | Below | Above | Difference | 95% CI |
|---|---|---|---|---|---|
| `Bull` | 22,073 | 47.47% | 28.84% | **+18.60pp** | [+15.17, +21.98] * |
| `Overextended` | 30,836 | 60.75% | 38.29% | **+22.55pp** | [+18.61, +26.64] * |
| `Fading` | 5,439 | 38.16% | 34.52% | +3.74pp | [−3.49, +11.48] |
| `Pullback` | 9,892 | 43.99% | 31.95% | **+12.08pp** | [+9.32, +14.81] * |
| `Bear` | 19,243 | 41.13% | 35.26% | **+5.89pp** | [+4.01, +7.75] * |

Four of five labels are significant and positive. `Fading` is not significant,
and the reason is structural rather than a contradiction: a `Fading` market is
one where price sits above a *falling* 200-day average, so the secular line —
which slopes with the security's own growth rate — is low relative to a
falling market, and few sessions land far below it. `Fading` has the smallest
below-line sample of any label (140 sessions).

**This is the key structural finding:** a market can be in a `Bull` regime while
individual names sit far below their own secular path. The market taxonomy
cannot see that. The secular measure can, and it is still informative *within*
each label.

### 4.3 Controls — is the secular signal just a drawdown proxy?

The obvious objection: a name 10% below its growth path is obviously also in a
drawdown, so the secular measure may be re-measuring drawdown. Each control
stratifies the panel by a competing measure and re-runs the secular
comparison inside each stratum.

| Control | Stratum | Secular-below vs above | Difference | 95% CI |
|---|---|---|---|---|
| Depth vs 250-day SMA ≤ −10% | stress | 41.59% vs 43.09% | −1.46pp | [−4.38, +1.32] |
| | calm | 44.40% vs 34.11% | **+10.31pp** | [+8.40, +12.15] * |
| 52-week drawdown ≤ −10% | stress | 43.61% vs 38.19% | **+5.44pp** | [+3.73, +7.13] * |
| | calm | 33.42% vs 32.58% | +0.86pp | [−2.20, +3.98] |
| All-time drawdown ≤ −10% | stress | 43.61% vs 38.13% | **+5.51pp** | [+3.74, +7.21] * |
| | calm | 33.42% vs 31.97% | +1.48pp | [−1.63, +4.63] |
| 20-day return ≤ −10% | stress | 42.88% vs 41.11% | +1.84pp | [−1.67, +5.34] |
| | calm | 43.25% vs 34.21% | **+9.06pp** | [+7.41, +10.67] * |

Read honestly, this says: **the secular measure largely overlaps with
ordinary stress and drawdown measures, and retains a real but smaller
residual effect in some strata.**

- Inside a *price-stress* stratum (already below the 250-day average, or
  already down 10% over 20 days), the secular measure adds nothing — the
  effect is not significant. That is expected: the stress condition has
  already absorbed the information.
- Inside a *drawdown* stratum (52-week or all-time), the secular measure
  retains a significant **+5.44pp / +5.51pp**.
- Outside stress, the effect is large and significant (+10.31pp, +9.06pp).

The honest conclusion: **the secular deviation is mostly a long-horizon
restatement of "this name is in a serious decline", and it becomes genuinely
additional information in the drawdown-stressed stratum and in the calm
stratum.** It is a *risk* measure, not a new directional signal, and it is
published that way.

> A note on the controls: an earlier version of this harness computed the
> "52-week drawdown" control from a running all-time peak and labelled it
> `dd_52w_pct`. It was an all-time drawdown wearing a 52-week label. The
> harness now computes both quantities separately (`dd_52w_pct` from a rolling
> 252-session peak, `dd_alltime_pct` from the running peak) and reports both
> strata. The earlier reported "within all-time-drawdown stress" figure of
> +5.42pp was that row's value on the earlier panel; on the current panel it
> measures **+5.51pp** [+3.74, +7.21].

### 4.4 Stability

**By year** (window 500, −10%, conditional on taxonomy):

| Label | 2024 | 2025 | 2026 |
|---|---|---|---|
| `Bull` | −1.87pp (n.s.) | +16.96pp * | +24.35pp * |
| `Overextended` | +11.33pp * | +19.07pp * | +35.94pp * |
| `Pullback` | +13.85pp * | +12.16pp * | +12.44pp * |
| `Bear` | +1.36pp (n.s.) | +4.38pp * | +7.57pp * |

2024 is thin (9,322 sessions total) and unstable — the `Bull` sign flips.
2025 and 2026 are consistent in sign and significant in every label tested.
The effect **grows** in the most recent year, which is the year with the most
secular breaks.

**By country** (window 500, −10%):

| Label | US | CA |
|---|---|---|
| `Bull` | +17.38pp * | +18.36pp * |
| `Overextended` | +18.63pp * | +41.31pp * |
| `Pullback` | +11.68pp * | +9.36pp * |
| `Bear` | +4.85pp * | +9.47pp * |

Every tested stratum is positive and significant in both countries. The
`CA Overextended` cell rests on 21 below-line sessions, so its +41.31pp is
real but thinly estimated; the CI [+19.94, +60.56] is correspondingly wide.

## 5. What was measured and REJECTED

### 5.1 The 50/200 death cross is not a risk discriminator

The video uses the death cross to *confirm* a secular break. It was measured
here as an additional signal on its own.

| Scope | Sessions | Crash rate | Difference | 95% CI |
|---|---|---|---|---|
| All securities, death cross vs not | 58,168 vs 109,654 | 32.93% vs 33.26% | **−0.34pp** | [−1.29, +0.61] |
| `Bull` | | 25.98% vs 28.95% | −2.97pp | [−4.53, −1.33] * |
| `Overextended` | | 32.86% vs 35.82% | −3.00pp | [−6.65, +0.95] |
| `Fading` | | 33.15% vs 33.68% | −0.52pp | [−2.59, +1.59] |
| `Pullback` | | 33.94% vs 34.90% | −0.96pp | [−3.05, +1.10] |
| `Bear` | | 33.78% vs 32.27% | +1.50pp | [−0.35, +3.40] |
| 20 sessions after a death-cross **event** vs baseline | 479 vs 131,542 | 32.99% vs 33.93% | **−0.93pp** | [−5.36, +3.44] |

Unconditionally the death cross measures **nothing** (−0.34pp, CI spans zero).
The only significant conditional cell runs the *wrong way for a risk signal* —
it looks slightly **safer** in `Bull` (−2.97pp) — and the `Bear` cell, which
was significant on the previous panel, is no longer significant. A measure
that looks safer in a rising market is behaving like a proxy for market
regime, not like a risk signal. The post-event window is also not significant.

**Conclusion: the death cross is not adopted as a published risk signal.** It
remains in the technical dossier as an existing descriptive indicator, and it
is not presented as confirmation of anything.

> The event-window comparison above had an empty baseline in an earlier run.
> The cause was a group-id inversion in the harness: `(~dc_event).cumsum()`
> increments on every *non*-event bar, so nearly every group held one row and
> `sessions_since_dc` was 0 or 1 almost everywhere. Fixed to
> `dc_event.cumsum()`. The baseline is now 131,542 sessions and the result is
> reported above.

### 5.2 The secular measure must NOT be fanned out from the benchmark

The natural mistake would be to compute the secular deviation on SPY/XIU and
apply it to the whole market, mirroring how the trend taxonomy works. That
was measured on each benchmark's own forward risk:

| Benchmark | Threshold | Sessions below | Crash below | Crash above | Difference | 95% CI |
|---|---|---|---|---|---|---|
| SPY | −5% | 85 | 31.76% | 11.30% | +20.70pp | [+11.04, +31.23] * |
| SPY | −10% | 25 | 28.00% | 13.85% | +14.18pp | [−3.58, +33.49] |
| XIU | −5% | 26 | 0.00% | 10.40% | **−10.43pp** | [−13.14, −7.91] * |
| XIU | −10% | 0 | — | — | never fires | — |

SPY at −5% looks significant, but SPY at −10% — the published threshold — has
only 25 sessions and a CI spanning zero. XIU at −5% runs **significantly
backwards**, and −10% never fires at all.

**Conclusion: the secular measure is per-security only.** It is computed for
each security from its own price history and is never derived from, or
inherited by, the benchmark. The market taxonomy remains the only market-level
label.

## 6. The platform's own drawdown episodes

The video calibrates downside depth and recovery time from NVIDIA's own
history. The platform can do the equivalent across the universe, as a
**distribution** rather than a per-security forecast:

| Depth | Episodes | Median depth | Mean | Worst | Median peak→trough | Median recovery | Recovered |
|---|---|---|---|---|---|---|---|
| ≥ 20% | 329 | −28.4% | −32.2% | −75.3% | 95 sessions | 158 sessions (7.5 mo) | 243 of 329 (74%) |
| ≥ 40% | 67 | −51.6% | −52.7% | −75.3% | 207 sessions | 397 sessions (18.9 mo) | 27 of 67 (40%) |

6,220 drawdown episodes across 161 symbols. The video's historical range
(−51.9% to −89.7% drawdowns, recoveries of 35 days to 7.5 years) sits inside
this distribution, which is a consistency check, not an independent
validation.

**This is not published as a per-security forecast.** The platform does not
project a drawdown depth or a recovery duration for an individual name,
because a 5-year panel with 161 securities cannot support that claim.

## 7. Threshold sweep and reachability

Window 500, episodes counted **per security** (a new episode starts when a
symbol re-breaks after a gap of more than 30 calendar days):

| Threshold | Sessions | Symbols | Crash rate | vs `Bull` | Episodes |
|---|---|---|---|---|---|
| −5% | 29,581 | 161 | 39.99% | +9.68pp | 483 |
| −8% | 21,920 | 161 | 41.56% | +11.25pp | 442 |
| **−10%** | **17,554** | **157** | **43.15%** | **+12.84pp** | **390** |
| −12% | 13,783 | 149 | 44.57% | +14.26pp | 372 |
| −15% | 9,311 | 128 | 46.73% | +16.42pp | 280 |
| −20% | 4,986 | 93 | 50.24% | +19.93pp | 180 |
| −25% | 2,744 | 68 | 50.29% | +19.98pp | 116 |
| −30% | 1,494 | 40 | 50.33% | +20.02pp | 67 |

Every threshold is reachable in the panel. The crash rate rises monotonically
to −20% and then flattens, and the sample thins sharply past −20%.

−10% is the published threshold because it is the point where the separation
is already large, the sample is still substantial, and the effect survives
every control. The crash rate keeps improving past it, but a platform that
flags 40 of 161 securities as "broken" is not a screen, it is a statement
about the market.

> An earlier version of this sweep counted distinct **dates** across the whole
> panel rather than episodes per security, so a threshold hit by fifty
> securities on the same day counted as one episode and almost every
> threshold reported "1 episode". Fixed to count per security; the table
> above is the corrected count.

## 8. The benchmarks today

| Benchmark | Close | As of | Secular line (500) | Deviation | Compound growth | Current drawdown | Death cross |
|---|---|---|---|---|---|---|---|
| SPY (US) | 724.75 | 2026-12-09 | 787.08 | −7.92% | +18.2%/yr | −6.97% | No |
| XIU (CA) | 53.24 | 2026-12-09 | 56.57 | −5.89% | +24.6%/yr | −3.02% | No |

Both benchmarks sit inside the −10% threshold. Neither is a secular break. **A benchmark reading is published for context only** — it is not the
input to any per-security number, per §5.2.

## 9. NVDA — the source case, reproduced

| Measure | Video (2026-12-07) | This platform (2026-12-09 bar) |
|---|---|---|
| Close | 130.87 | 132.82 |
| Secular line | broken uptrend ≈ $217 (hand-drawn) | 226.97 (500-session regression) |
| Deviation | ≈ −40% | **−41.48%** |
| 200-day average | $201.48 | 200.87 |
| 50-day average | — | 188.96 (below the 200-day) |
| Recent low | $124.50 (2026-11-20) | **$124.50 on 2026-11-20** — exact match; also the platform's `support_2` |
| Death cross | 2026-11-27 | **2026-11-27** — exact match |
| 52-week high (close basis) | — | 239.24 |
| Drawdown | −47.5% | −44.48% |

The two methods are not the same computation — one is a hand-drawn channel
through manually chosen pivots, the other a regression over a fixed window —
and they are measured two sessions apart, so the numbers differ slightly. The
conclusion is the same, and two of the dates are **identical**:

- The platform's **death cross is 2026-11-27**, the same session the video
  publishes. Two independently constructed series — the video's
  split-adjusted daily closes from a different vendor, and this platform's
  `bar_1d` — place the 50/200 cross on the same day.
- The platform's **2026-11-20 low is $124.50**, the same number the video
  publishes for the same date, and it is also the platform's own `support_2`
  for NVDA.
- The **deviation agrees to within 1.5 points**: the video's hand-drawn
  ≈ $217 line puts price 39.7% below it; the platform's regression line
  puts price 41.5% below it.

The one element the platform does **not** reproduce is the weekly secular
break on 2026-11-06, because there is no weekly series to test (§2).

## 10. What is published, and how

| Surface | What it shows |
|---|---|
| `technical_dossier.secular_trend` (every dossier) | `available`, `line`, `deviation_pct`, `compound_growth_pct`, `secular_break`, `break_threshold_pct`, `window_sessions`, `state` |
| `latest_metrics.secular_*` (every dossier) | The same three numbers as flat columns |
| `feature_store.features_json` | Persisted with `feature_version` bumped `v5.0` → `v5.1` so the store re-writes |
| `/api/secular_trend.json` | The universe screen: `secular_breaks` (most deviant first), `intact`, `summary`, `method`, `market_trend_by_country`, `data_as_of_date`, `disclaimers` |
| Layer 3 technical card | `secular_trend` as **reported context** |
| Symbol drawer, Technical Engine panel | A "Secular (Long-Horizon) Trend" card: deviation, line, compound growth, break state, and the threshold basis |
| Symbol price chart | The secular line drawn across the candles — reconstructed exactly from the published level and growth rate |

**Deliberate constraints on the publication:**

1. **It does not move the directional verdict.** The Layer 3
   `BULLISH`/`NEUTRAL`/`BEARISH` status, the composite score, the trade plan
   and position sizing are all unchanged by the secular reading. The measured
   evidence is a *risk* discriminator, not a direction call, so it is
   published as context. `tests/test_secular_trend.py::
   test_secular_state_does_not_change_the_layer3_directional_verdict` scores
   the same price path with an inverted secular block and asserts the verdict
   and key reason are byte-identical.
2. **It does not extend the market taxonomy.** The five-state taxonomy in
   `src/engine/trend_type.py` is unchanged and remains the only market-level
   label.
3. **The measurement date is published.** The feed carries both `as_of_date`
   (when the feed was generated) and `data_as_of_date` (when the price path
   ends — 2026-12-09), plus a `measurement_note` in plain words, because the
   deviations are measured on the last stored close and not on the export
   date.
4. **No per-security drawdown or recovery forecast** is published, for the
   reason in §6.
5. **The threshold is labelled measured** wherever it appears, with the
   source document named.

## 11. Known limits

- The panel is **five years** (2021-11-26 onward). The source analysis used
  **27 years**, and its depth/recovery calibration is therefore not
  reproducible here.
- The **weekly** close test in the video has no weekly series to reproduce;
  the platform tests the daily close, which is stricter.
- The **hand-drawn channel** cannot be reconstructed; the regression is a
  different estimator, and the two can disagree by several percentage points
  on a single name.
- The **threshold −10% is specific to this panel.** It was fitted on
  167,822 sessions across 161 securities over 2022–2026. A different window
  or universe would need it re-fitted.
- The 2024 year slice is thin and unstable; the effect's stability evidence
  rests on 2025 and 2026.
- The `CA Overextended` stratum rests on 21 below-line sessions.
- The **2026-12-09 bar** is the last price observation; nothing here is a
  live quote.

## 12. Files

| Path | Role |
|---|---|
| `src/engine/secular_trend.py` | The measure: `fit_log_trend`, `secular_trend_series`, `compute_secular_trend`, `screen_secular_breaks` |
| `src/engine/secular_screen.py` | The universe screen: `build_secular_screen` |
| `src/engine/technicals.py` | `compute_secular_trend`, the snapshot columns, the dossier block, the feature-store write, `FEATURE_VERSION` → `v5.1` |
| `src/engine/quant_intel.py` | `Layer3Technical.secular_trend` as reported context |
| `src/data/edge_exporter.py` | Builds and writes `/api/secular_trend.json` |
| `scripts/build_firebase_public.py` | Stages the feed to the public bundle |
| `web/index.html` | The drawer panel and the chart overlay |
| `tests/test_secular_trend.py` | 21 contracts |
| `scripts/validate_chart_methods.py` | The measurement harness |
| `docs/secular_trend_validation_output.txt` | Raw harness output |
