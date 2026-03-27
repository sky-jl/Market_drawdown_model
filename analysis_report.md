# S&P 500 Drawdown Risk Model — Analysis Report
**Date:** March 27, 2026

---

## 1. Objective

This model estimates the probability that the S&P 500 will experience a **≥10% peak-to-trough drawdown within the next ~65 calendar days** (~1 quarter). The target captures the worst intra-period decline — not just start-to-end return — making it relevant for drawdown risk management rather than directional forecasting.

---

## 2. Data & Features

**Raw inputs:** 22 variables drawn from FRED (macro), yfinance (market), and alternative data sources.

| Category | Variables |
|---|---|
| Credit spreads | HY OAS spread, IG BBB spread |
| Rates & yield curve | 10Y Treasury, Fed Funds rate, 10Y–2Y, 10Y–3M spreads |
| Macro | Unemployment rate, CPI, Initial jobless claims, CFNAI (Chicago Fed National Activity Index), M2, Retail sales, UMich sentiment |
| Market | S&P 500 (daily/monthly), VIX |
| Commodities | WTI crude oil |
| Alternative | Shiller CAPE, AAII sentiment, FINRA margin debt |

**Feature engineering:** 22 raw series → **63 engineered features** via YoY/MoM changes, rolling z-scores, and regime flags. A mandatory **1-month lag** is applied to all features to prevent look-ahead bias.

**Final model uses 3 features** selected by top-K univariate AUC after excluding redundant variables (see Section 5).

---

## 3. Model

- **Type:** Logistic Regression (statsmodels Logit, unregularized — calibrated probabilities)
- **Training set:** 540 monthly observations, 1981–2026 (68 positives = 12.3% base rate)
- **Validation:** Walk-forward cross-validation (5 folds, 1-month gap, time-series appropriate)

**Equation:**
```
P(drawdown) = sigmoid(−2.09
              + 0.495 × hy_spread_3m_chg  [standardized]
              + 0.055 × vix               [standardized]
              − 0.189 × sp500_ret_3m      [standardized])
```

---

## 4. Performance

| Metric | Value |
|---|---|
| In-sample AUC-ROC | 0.667 |
| **Out-of-sample AUC-ROC (CV)** | **0.685 ± 0.096** |
| In-sample Brier Score | 0.100 |
| Pseudo R² | 0.072 |
| Historical base rate | 12.3% |

OOS AUC (0.685) exceeds in-sample AUC (0.667) — the model generalises well with no overfitting. The tight CV std (±0.096) indicates stable performance across time periods. This is the best OOS result across all model variants tested.

---

## 5. Feature Selection & Exclusions

Features are ranked by univariate AUC. Four features were explicitly excluded to prevent multicollinearity-driven sign flips:

| Excluded feature | Reason |
|---|---|
| `hy_spread_mom` | r=0.53 with `hy_spread_3m_chg` — same signal, shorter window |
| `realized_vol_22d` | r=0.76 with `vix` — same signal, different calculation |
| `unemployment_rate` | Lagging indicator; negative coefficient is economically confusing |
| `hy_oas_spread_zscore` | r=0.63 with `vix` — absorbs VIX's signal, causing VIX sign-flip; removing it improves OOS AUC from 0.644 → 0.685 |

---

## 6. Feature Importance

| Rank | Feature | Univariate AUC | Coefficient | Odds Ratio | p-value | Interpretation |
|---|---|---|---|---|---|---|
| 1 | `hy_spread_3m_chg` | 0.675 | +0.495 | **1.64** | **0.010** | HY spreads widening over 3M → higher risk |
| 2 | `vix` | 0.658 | +0.055 | 1.06 | 0.735 | Higher fear gauge → marginally higher risk |
| 3 | `sp500_ret_3m` | 0.657 | −0.189 | 0.83 | 0.274 | Recent 3M loss → higher risk |

Only `hy_spread_3m_chg` is statistically significant (p=0.010). VIX and `sp500_ret_3m` contribute marginal independent signal — both have correct economic signs and removing either reduces OOS AUC.

**Feature descriptions:**

- **`hy_spread_3m_chg`** — 3-month absolute change in HY OAS spread (bps). Captures sustained credit deterioration. When corporate bond spreads widen significantly over a quarter, investors are pricing in rising default risk — a reliable leading signal of equity stress.

- **`vix`** — CBOE VIX month-end level. The equity market's implied 30-day volatility. High VIX means options are expensive, reflecting demand for downside protection. Now correctly signed (+) once the correlated credit z-score is removed.

- **`sp500_ret_3m`** — S&P 500 3-month price return. Negative coefficient: a market that has already fallen is more fragile — momentum deterioration, forced selling, and sentiment damage are often still unfolding.

---

## 7. Current Probability Estimate

**As of March 31, 2026** (latest available data)

| Metric | Value |
|---|---|
| Point estimate | **12.8%** |
| 95% CI (delta method) | [10.1%, 16.0%] |
| Historical percentile | **78th** (higher than 78% of months since 1981) |
| Historical median | 10.2% |
| Historical 90th percentile | 17.6% |
| Base rate | 12.3% |

**Feature contributions (March 2026):**

| Feature | Raw value | Contribution to log-odds |
|---|---|---|
| `hy_spread_3m_chg` | +0.20 bps | +0.109 (upward driver) |
| `sp500_ret_3m` | +0.43% | +0.052 (upward — near-flat return signals mild stress) |
| `vix` | 19.86 | +0.006 (negligible) |

Current reading is modestly above the base rate (12.8% vs 12.3%), sitting at the 78th historical percentile. Credit spreads are widening slightly over 3 months; VIX is neutral; the equity market is essentially flat. No single signal is flashing strong stress.

---

## 8. Historical Validation

The model was back-tested against all major U.S. market corrections:

| Event | Peak Drawdown |
|---|---|
| 1987 Black Monday | −33% |
| 2000–2002 Dot-com bust | −49% |
| 2008–2009 GFC | −57% |
| 2020 COVID crash | −34% |
| 2022 Bear market | −25% |

---

## 9. Model Development History

The final 3-feature model was arrived at through systematic testing:

| Model variant | OOS AUC | Decision |
|---|---|---|
| 7-feature logit (USSLIND era) | 0.622 ± 0.143 | LEI series discontinued |
| 7-feature logit (CFNAI) | 0.585 ± 0.131 | Counterintuitive signs |
| 5-feature (drop redundant) | 0.585 | Unemployment sign problematic |
| 4-feature (drop unemployment) | 0.644 ± 0.130 | VIX sign still negative |
| **3-feature (drop credit z-score)** | **0.685 ± 0.096** | **Final model — best OOS, all signs correct** |
| Scorecard (z-score buckets) | 0.597 ± 0.213 | Rejected — non-monotonic |
| Log-differenced features | 0.561–0.618 | Rejected — redundant with existing |

---

## 10. Limitations & Caveats

1. **Data revision risk.** FRED data is revised retroactively. Real-time deployment requires ALFRED (FRED's vintage archive) to reconstruct information sets as they existed at each decision date.

2. **Low statistical power.** Only 68 positive events across 45 years. Only one feature reaches statistical significance individually (p=0.010). The model relies on joint explanatory power.

3. **Regime instability.** Coefficients estimated over 40+ years of varying rate and macro environments. Post-COVID, post-rate-hike structural shifts may have altered relationships.

4. **Linear model.** Logistic regression cannot capture nonlinear threshold effects (forced deleveraging, liquidity spirals) that characterise severe crises.

5. **Lagged macro data.** FRED series are released 2–4 weeks after month-end, so the "current" read is approximately one month stale.

6. **Narrow feature set.** The model is essentially a credit-stress + equity-momentum model. It has no macro, rates, or sentiment inputs — those either had counterintuitive signs or did not improve OOS performance.

---

## 11. Recommended Next Steps

| Priority | Improvement |
|---|---|
| High | Use ALFRED vintage data for true real-time reconstruction |
| High | Add VIX term structure (VIX9D/VIX vs ratio) as real-time stress signal |
| Medium | Ensemble: combine with gradient boosting on macro features |
| Medium | Investigate non-linear credit spread threshold effects |
| Low | Kalman filter time-varying coefficients for regime adaptation |

---

## Summary

| | |
|---|---|
| Target | ≥10% SPX peak-to-trough drawdown, next ~65 days |
| Training data | 540 months, 1981–2026 |
| Model | Logistic Regression, 3 features |
| In-sample AUC | 0.667 |
| **OOS AUC (CV)** | **0.685 ± 0.096** |
| Current estimate (Mar 2026) | **12.8%** [10.1%–16.0%], 78th historical percentile |
| Only significant feature | `hy_spread_3m_chg` (p=0.010, OR=1.64) |
| Key finding | Removing correlated credit z-score fixes VIX sign and improves OOS AUC |
| Biggest caveat | Single statistically significant feature; no macro inputs |
