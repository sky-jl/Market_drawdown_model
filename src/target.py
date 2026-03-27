"""
target.py
---------
Defines and computes the binary target variable for the Market Drawdown Prediction Model.

Target definition:
    drawdown_next_q = 1  if the maximum peak-to-trough drawdown of the S&P 500
                          over the NEXT `forward_days` calendar days exceeds `threshold`
    drawdown_next_q = 0  otherwise

Key design choices:
  - Uses DAILY prices within the forward window to capture intra-period drawdowns
    (monthly close-to-close would miss corrections that recover by month-end).
  - "Peak-to-trough" = rolling maximum from the START of each forward window, not
    the current price, so a correction that starts from a new high is properly counted.
  - All labels are forward-looking; the corresponding feature row uses only data
    available AT the observation date (enforced in features.py via 1-month lag).
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


def compute_max_drawdown(prices: pd.Series) -> float:
    """
    Compute the maximum peak-to-trough drawdown within a price series.

    Parameters
    ----------
    prices : pd.Series
        Daily closing prices (must be sorted ascending by date).

    Returns
    -------
    float
        Maximum drawdown as a negative decimal (e.g. -0.12 = -12%).
        Returns 0.0 if prices has fewer than 2 observations.
    """
    if len(prices) < 2:
        return 0.0
    rolling_peak = prices.cummax()
    drawdowns = (prices - rolling_peak) / rolling_peak
    return float(drawdowns.min())


def label_drawdowns(
    daily_prices: pd.Series,
    monthly_dates: pd.DatetimeIndex,
    forward_days: int = 65,
    threshold: float = -0.05,
) -> pd.Series:
    """
    For each month-end date in `monthly_dates`, look forward `forward_days`
    calendar days in `daily_prices` and compute the maximum peak-to-trough
    drawdown. Return 1 if the drawdown exceeds `threshold`, else 0.

    Parameters
    ----------
    daily_prices : pd.Series
        Daily S&P 500 closing prices with DatetimeIndex.
    monthly_dates : pd.DatetimeIndex
        Month-end dates at which features are observed.
    forward_days : int
        Number of calendar days to look ahead (default 65 ≈ 1 quarter).
    threshold : float
        Drawdown threshold, negative (default -0.05 = -5%).

    Returns
    -------
    pd.Series
        Binary labels indexed by `monthly_dates`.
        NaN for dates where a full forward window is unavailable.
    """
    daily_prices = daily_prices.sort_index().dropna()
    labels = {}

    for date in monthly_dates:
        window_start = date + pd.Timedelta(days=1)
        window_end = date + pd.Timedelta(days=forward_days)
        window = daily_prices.loc[
            (daily_prices.index >= window_start) & (daily_prices.index <= window_end)
        ]
        # Require at least 30 trading days in the window
        if len(window) < 30:
            labels[date] = np.nan
            continue
        max_dd = compute_max_drawdown(window)
        labels[date] = 1 if max_dd <= threshold else 0

    s = pd.Series(labels, name="drawdown_next_q")
    s.index = pd.to_datetime(s.index)
    return s


def build_target(
    forward_days: int = 65,
    threshold: float = -0.05,
    save: bool = True,
) -> pd.Series:
    """
    Load S&P 500 daily prices and the master monthly dates, compute labels,
    and optionally save to data/processed/target.csv.

    Parameters
    ----------
    forward_days : int
        Calendar days in the forward window (default 65 ≈ 1 quarter).
    threshold : float
        Drawdown threshold (default -0.05).
    save : bool
        Whether to write results to CSV.

    Returns
    -------
    pd.Series
        Binary target series indexed by month-end dates.
    """
    # Load daily S&P 500
    daily_path = RAW_DIR / "market_data_daily.csv"
    if not daily_path.exists():
        raise FileNotFoundError(
            f"{daily_path} not found. Run DataCollector().download_market_data() first."
        )
    daily = pd.read_csv(daily_path, index_col="date", parse_dates=True)
    sp500 = daily["sp500_close"].dropna().sort_index()

    # Load master to get monthly observation dates
    master_path = PROCESSED_DIR / "master.csv"
    if not master_path.exists():
        raise FileNotFoundError(
            f"{master_path} not found. Run DataCollector().build_master() first."
        )
    master = pd.read_csv(master_path, index_col="date", parse_dates=True)
    monthly_dates = master.index

    labels = label_drawdowns(sp500, monthly_dates, forward_days=forward_days, threshold=threshold)

    if save:
        out = labels.to_frame()
        out["forward_days"] = forward_days
        out["threshold"] = threshold
        out.to_csv(PROCESSED_DIR / "target.csv")
        print(f"Target saved to data/processed/target.csv")

    n_pos = int(labels.sum())
    n_total = int(labels.notna().sum())
    print(
        f"Target: {n_pos}/{n_total} positive ({100*n_pos/n_total:.1f}%) "
        f"| threshold={threshold:.0%}, forward_days={forward_days}"
    )
    return labels


def drawdown_summary(daily_prices: pd.Series) -> pd.DataFrame:
    """
    Identify all peak-to-trough drawdown episodes >= 5% in a price series.
    Useful for EDA and validating the target variable.

    Returns a DataFrame with columns: peak_date, trough_date, drawdown_pct, recovery_date.
    """
    prices = daily_prices.dropna().sort_index()
    episodes = []
    in_drawdown = False
    peak_val = prices.iloc[0]
    peak_date = prices.index[0]
    trough_val = peak_val
    trough_date = peak_date

    for date, price in prices.items():
        if price > peak_val:
            if in_drawdown:
                dd_pct = (trough_val - peak_val) / peak_val
                if dd_pct <= -0.05:
                    episodes.append({
                        "peak_date": peak_date,
                        "trough_date": trough_date,
                        "drawdown_pct": round(dd_pct * 100, 2),
                        "recovery_date": date,
                    })
                in_drawdown = False
            peak_val = price
            peak_date = date
            trough_val = price
            trough_date = date
        elif price < trough_val:
            trough_val = price
            trough_date = date
            in_drawdown = True

    return pd.DataFrame(episodes)


if __name__ == "__main__":
    labels = build_target()
    print(labels.value_counts())
