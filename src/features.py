"""
features.py
-----------
Feature engineering pipeline for the Market Drawdown Prediction Model.

Transforms raw monthly data (from data/processed/master.csv) into
model-ready features. All features are lagged by 1 month so that
no future information leaks into the prediction.

Feature groups produced:
  1. Yield curve: levels, spreads, momentum
  2. Credit markets: spreads, momentum
  3. Equity / volatility: returns, realized vol, VIX regime
  4. Valuation: CAPE, earnings yield, equity risk premium
  5. Macro: YoY/MoM transforms of level series
  6. Sentiment: UMich, AAII spread (if available)
  7. Additional: DXY, WTI, margin debt
  8. Rolling z-scores for cross-sectional normalization

Usage:
    from src.features import build_features
    X = build_features()   # returns DataFrame ready for modeling
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"

# Rolling window for z-score normalization (months)
ZSCORE_WINDOW = 36


def _yoy(s: pd.Series) -> pd.Series:
    """Year-over-year % change."""
    return s.pct_change(12)


def _mom(s: pd.Series) -> pd.Series:
    """Month-over-month % change."""
    return s.pct_change(1)


def _rolling_zscore(s: pd.Series, window: int = ZSCORE_WINDOW) -> pd.Series:
    """Rolling z-score: (x - rolling_mean) / rolling_std."""
    mu = s.rolling(window, min_periods=window // 2).mean()
    sigma = s.rolling(window, min_periods=window // 2).std()
    return (s - mu) / sigma.replace(0, np.nan)


def _pctile_rank(s: pd.Series, window: int = 120) -> pd.Series:
    """Rolling percentile rank (0–1) over a historical window."""
    return s.rolling(window, min_periods=window // 2).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )


def _realized_vol(daily_prices: pd.Series, window_days: int = 22) -> pd.Series:
    """
    Monthly realized volatility: annualized std of daily log returns,
    computed over the trailing `window_days` trading days, then resampled to ME.
    """
    log_ret = np.log(daily_prices / daily_prices.shift(1))
    rolling_vol = log_ret.rolling(window_days).std() * np.sqrt(252)
    return rolling_vol.resample("ME").last().rename("realized_vol_22d")


def build_features(save: bool = True) -> pd.DataFrame:
    """
    Load master.csv, engineer all features, lag by 1 month, and return
    a clean feature DataFrame.

    Parameters
    ----------
    save : bool
        If True, save to data/processed/features.csv.

    Returns
    -------
    pd.DataFrame
        Feature matrix indexed by month-end dates.
    """
    master = _load_master()
    daily = _load_daily()

    feats = pd.DataFrame(index=master.index)

    # ── 1. Yield curve ─────────────────────────────────────────────────────────
    feats["yield_spread_10y2y"]      = master["yield_spread_10y2y"]
    feats["yield_spread_10y3m"]      = master["yield_spread_10y3m"]
    feats["treasury_10y"]            = master["treasury_10y"]
    feats["fed_funds_rate"]          = master["fed_funds_rate"]
    feats["real_fed_funds"]          = master["fed_funds_rate"] - _yoy(master["cpi"]) * 100
    feats["spread_10y2y_mom"]        = _mom(master["yield_spread_10y2y"])
    feats["spread_10y2y_3m_chg"]     = master["yield_spread_10y2y"].diff(3)
    feats["inversion_flag"]          = (master["yield_spread_10y2y"] < 0).astype(int)

    # ── 2. Credit markets ──────────────────────────────────────────────────────
    feats["hy_oas_spread"]           = master["hy_oas_spread"]
    feats["ig_bbb_spread"]           = master["ig_bbb_spread"]
    feats["hy_ig_diff"]              = master["hy_oas_spread"] - master["ig_bbb_spread"]
    feats["hy_spread_mom"]           = _mom(master["hy_oas_spread"])
    feats["hy_spread_3m_chg"]        = master["hy_oas_spread"].diff(3)
    feats["hy_stress_flag"]          = (master["hy_oas_spread"] > 500).astype(int)

    # ── 3. Equity / volatility ─────────────────────────────────────────────────
    sp500 = master["sp500"]
    feats["sp500_ret_1m"]            = sp500.pct_change(1)
    feats["sp500_ret_3m"]            = sp500.pct_change(3)
    feats["sp500_ret_6m"]            = sp500.pct_change(6)
    feats["sp500_ret_12m"]           = sp500.pct_change(12)
    feats["sp500_above_200d_ma"]     = (sp500 > sp500.rolling(12).mean()).astype(int)

    # VIX (prefer FRED series, fall back to yfinance)
    vix = master.get("vix", master.get("vix_yf", pd.Series(dtype=float, index=master.index)))
    feats["vix"]                     = vix
    feats["vix_mom"]                 = _mom(vix)
    feats["vix_3m_chg"]              = vix.diff(3)
    feats["vix_high_regime"]         = (vix > 25).astype(int)
    feats["vix_extreme_regime"]      = (vix > 35).astype(int)

    # Realized vol from daily prices
    if daily is not None and "sp500_close" in daily.columns:
        rv = _realized_vol(daily["sp500_close"])
        feats["realized_vol_22d"] = rv.reindex(feats.index)
    else:
        feats["realized_vol_22d"] = np.nan

    # ── 4. Valuation ───────────────────────────────────────────────────────────
    cape = master.get("shiller_cape", pd.Series(dtype=float, index=master.index))
    feats["shiller_cape"]            = cape
    feats["earnings_yield"]          = 1.0 / cape.replace(0, np.nan)
    feats["cape_pctile_10y"]         = _pctile_rank(cape, window=120)
    feats["equity_risk_premium"]     = feats["earnings_yield"] - master["treasury_10y"] / 100

    # ── 5. Macro ───────────────────────────────────────────────────────────────
    feats["unemployment_rate"]       = master["unemployment_rate"]
    feats["unemployment_yoy"]        = master["unemployment_rate"].diff(12)  # level change, not pct
    feats["unemployment_mom"]        = master["unemployment_rate"].diff(1)
    feats["initial_claims"]          = master["initial_claims"]
    feats["initial_claims_yoy"]      = _yoy(master["initial_claims"])
    feats["initial_claims_mom"]      = _mom(master["initial_claims"])
    feats["lei"]                     = master["lei"]
    feats["lei_mom"]                 = _mom(master["lei"])
    feats["lei_3m_chg"]              = master["lei"].diff(3)
    feats["lei_declining_flag"]      = (master["lei"].diff(3) < 0).astype(int)
    feats["mfg_employment"]          = master["mfg_employment"]
    feats["mfg_employment_yoy"]      = _yoy(master["mfg_employment"])
    feats["m2_yoy"]                  = _yoy(master["m2_money_supply"])
    feats["cpi_yoy"]                 = _yoy(master["cpi"])
    feats["retail_sales_yoy"]        = _yoy(master["retail_sales"])
    feats["retail_sales_mom"]        = _mom(master["retail_sales"])

    # ── 6. Sentiment ───────────────────────────────────────────────────────────
    if "umich_sentiment" in master.columns:
        feats["umich_sentiment"]     = master["umich_sentiment"]
        feats["umich_sentiment_mom"] = _mom(master["umich_sentiment"])
    if "aaii_bull_bear_spread" in master.columns:
        feats["aaii_bull_bear"]      = master["aaii_bull_bear_spread"]
        feats["aaii_bull_bear_mom"]  = _mom(master["aaii_bull_bear_spread"])

    # ── 7. Additional ──────────────────────────────────────────────────────────
    if "dxy_usd_index" in master.columns:
        feats["dxy"]                 = master["dxy_usd_index"]
        feats["dxy_yoy"]             = _yoy(master["dxy_usd_index"])
        feats["dxy_3m_chg"]          = master["dxy_usd_index"].pct_change(3)

    if "wti_crude_oil" in master.columns:
        feats["wti_oil"]             = master["wti_crude_oil"]
        feats["wti_yoy"]             = _yoy(master["wti_crude_oil"])
        feats["wti_3m_chg"]          = master["wti_crude_oil"].pct_change(3)

    if "margin_debt" in master.columns:
        feats["margin_debt_yoy"]     = _yoy(master["margin_debt"])
        feats["margin_debt_mom"]     = _mom(master["margin_debt"])

    # ── 8. Rolling z-scores ────────────────────────────────────────────────────
    # Normalize key spread/level features for model stability
    for col in ["hy_oas_spread", "vix", "yield_spread_10y2y", "shiller_cape",
                "unemployment_rate", "lei"]:
        if col in feats.columns:
            feats[f"{col}_zscore"] = _rolling_zscore(feats[col])

    # ── Lag all features by 1 month (prevent look-ahead) ──────────────────────
    feats = feats.shift(1)

    # ── Drop rows with too many NaNs ───────────────────────────────────────────
    # Keep rows where at least 50% of features are non-null
    min_valid = int(feats.shape[1] * 0.5)
    feats = feats.dropna(thresh=min_valid)

    if save:
        feats.to_csv(PROCESSED_DIR / "features.csv")
        print(f"Features saved to data/processed/features.csv  ({feats.shape})")

    print(f"Feature matrix: {feats.shape[0]} rows × {feats.shape[1]} features")
    print(f"Date range: {feats.index[0].date()} → {feats.index[-1].date()}")
    return feats


def get_feature_groups() -> dict:
    """
    Return a dict mapping group name → list of feature column name prefixes.
    Useful for group-level analysis and selective feature inclusion.
    """
    return {
        "yield_curve": ["yield_spread", "treasury_10y", "fed_funds", "real_fed_funds", "inversion"],
        "credit":      ["hy_oas", "ig_bbb", "hy_ig", "hy_spread", "hy_stress"],
        "equity_vol":  ["sp500_ret", "sp500_above", "vix", "realized_vol"],
        "valuation":   ["shiller_cape", "earnings_yield", "cape_pctile", "equity_risk"],
        "macro":       ["unemployment", "initial_claims", "lei", "mfg_employment",
                        "m2_yoy", "cpi_yoy", "retail_sales"],
        "sentiment":   ["umich_sentiment", "aaii_bull_bear"],
        "additional":  ["dxy", "wti_oil", "margin_debt"],
    }


def _load_master() -> pd.DataFrame:
    path = PROCESSED_DIR / "master.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run DataCollector().build_master() first."
        )
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    df.index = pd.to_datetime(df.index) + pd.offsets.MonthEnd(0)
    return df.sort_index()


def _load_daily() -> pd.DataFrame | None:
    path = RAW_DIR / "market_data_daily.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    return df.sort_index()


if __name__ == "__main__":
    X = build_features()
    print(X.describe().T[["count", "mean", "std", "min", "max"]].to_string())
