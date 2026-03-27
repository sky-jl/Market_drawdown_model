# ── Model Configuration ─────────────────────────────────────────────────────
# Single source of truth for target definition and model parameters.
# Change values here — all notebooks import from this file.

# Target variable
THRESHOLD    = -0.1    # drawdown threshold: -0.05 = 5%, -0.10 = 10%, -0.20 = 20%
FORWARD_DAYS = 65      # forward window in calendar days (~1 quarter)

# Model
TOP_K = 3              # number of features after univariate AUC filter

# Features to exclude from selection:
#   hy_spread_mom      → r=0.53 with hy_spread_3m_chg (redundant, sign-flips)
#   realized_vol_22d   → r=0.76 with vix (redundant, sign-flips)
#   unemployment_rate  → lagging indicator; negative coef causes confusion;
#                        removing improves OOS AUC
#   hy_oas_spread_zscore → r=0.63 with vix; absorbs VIX signal causing sign-flip;
#                          dropping it gives better OOS AUC (0.644 → 0.685)
EXCLUDE_FEATURES = ['hy_spread_mom', 'realized_vol_22d', 'unemployment_rate', 'hy_oas_spread_zscore']
