# Market Drawdown Prediction Model

A logistic regression model that estimates the probability of a **peak-to-trough S&P 500 drawdown** (5%, 10%, or 20%) occurring within the next quarter, using monthly macro, financial, and economic variables.

---

## Project Structure

```
Market_correction_model/
├── data/
│   ├── raw/                    # Downloaded raw series (gitignored)
│   └── processed/              # Merged monthly master dataset (gitignored)
├── notebooks/
│   ├── 01_data_collection.ipynb      # Download & inspect all data
│   ├── 02_eda_and_target.ipynb       # EDA, target definition, univariate analysis
│   ├── 03_modeling.ipynb             # Model training, CV, evaluation
│   ├── 04_results_and_docs.ipynb     # Interpretation, SHAP, limitations
│   └── 05_current_probability.ipynb  # Current market probability estimate
├── src/
│   ├── config.py           # Single source of truth: THRESHOLD, FORWARD_DAYS, TOP_K
│   ├── data_collector.py   # FRED + yfinance + manual CSV loaders
│   ├── target.py           # Drawdown label computation
│   ├── features.py         # Feature engineering, lags, z-scores
│   ├── model.py            # Logit pipeline, CV, statsmodels inference
│   └── utils.py            # Plotting helpers
├── results/
│   ├── figures/            # Saved charts
│   └── model_output/       # CV results, coefficients, SHAP
├── .env.example            # API key template
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. FRED API Key

```bash
cp .env.example .env
# Edit .env and add your key:
# FRED_API_KEY=your_32_character_key_here
```

Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html

### 3. (Optional) Manual data files

Two data sources require manual download and placement in `data/raw/`:

| File | Source |
|---|---|
| `data/raw/aaii_sentiment.csv` | https://www.aaii.com/sentimentsurvey/sent_results |
| `data/raw/finra_margin_debt.csv` | https://www.finra.org/investors/learn-to-invest/advanced-investing/margin-statistics |

---

## Quick Start

Run notebooks in order:

```bash
jupyter notebook notebooks/01_data_collection.ipynb
```

Or run data collection from the command line:

```bash
python src/data_collector.py
python src/target.py
python src/features.py
```

For the current probability estimate only (after notebooks 01–03 have been run):

```bash
jupyter notebook notebooks/05_current_probability.ipynb
```

---

## Configuration

All model parameters live in `src/config.py` — the single source of truth:

```python
THRESHOLD        = -0.10   # drawdown threshold: -0.05 = 5%, -0.10 = 10%, -0.20 = 20%
FORWARD_DAYS     = 65      # forward window in calendar days (~1 quarter)
TOP_K            = 3       # number of features after univariate AUC filter
EXCLUDE_FEATURES = [...]   # redundant features excluded to prevent sign-flips
```

**To change the drawdown threshold** (e.g. to predict 20% bear markets):
1. Edit `THRESHOLD = -0.20` in `src/config.py`
2. Re-run notebooks 02, 03, and 05 in order

You do **not** need to re-run notebook 01 (raw data is unchanged).

---

## Variable List

### Target
- **`drawdown_next_q`**: 1 if max peak-to-trough drawdown over the next 65 calendar days exceeds `THRESHOLD`; else 0
- **Base rate**: ~44% at -5%, ~12% at -10%, ~6% at -20%

### Features (63 engineered from 22 raw series)

| Group | Key Variables |
|---|---|
| Yield curve | 10Y-2Y spread, 10Y-3M spread, 10Y yield, Fed funds rate, real fed funds |
| Credit | HY OAS spread, IG BBB spread, HY-IG differential |
| Equity/Vol | VIX, S&P 500 returns (1M/3M/6M/12M), realized vol, VIX regime flags |
| Valuation | Shiller CAPE, earnings yield, equity risk premium, CAPE percentile |
| Macro | Unemployment, initial jobless claims, CFNAI (economic activity index), mfg employment, M2, CPI, retail sales |
| Sentiment | UMich consumer sentiment, AAII bull-bear spread |
| Additional | DXY (USD), WTI crude oil, FINRA margin debt |

All features are **lagged 1 month** to prevent look-ahead bias.

Transforms applied per variable type:
- **YoY change** for slow-moving levels (unemployment, CPI, M2)
- **MoM change** for fast-moving series (VIX, jobless claims)
- **Rolling z-score** (36-month window) for cross-era comparability

---

## Model

- **Algorithm**: Logistic Regression (statsmodels Logit, unregularized)
- **Features**: 3 — `hy_spread_3m_chg`, `vix`, `sp500_ret_3m`
- **Feature selection**: Univariate AUC filter, top `TOP_K` after explicit exclusions for redundancy
- **Validation**: `TimeSeriesSplit` walk-forward CV (5 folds, 1-month gap)
- **Metrics**: AUC-ROC, Brier score
- **OOS AUC-ROC**: 0.685 ± 0.096 (walk-forward CV, at -10% threshold)

---

## Key Limitations

1. Logit assumes linearity in log-odds
2. FRED data reflects revised (not real-time) values
3. Corrections are rare (~12% at -10%, ~6% at -20%) — class imbalance
4. Macro relationships shift across rate regimes
5. No real-time ISM PMI; uses manufacturing employment as proxy
6. Multicollinearity among macro variables (mitigated by L2 regularization)

See `notebooks/04_results_and_docs.ipynb` for full limitations and improvement roadmap.
