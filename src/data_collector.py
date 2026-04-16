"""
data_collector.py
-----------------
Downloads and caches all raw data series for the Market Drawdown Prediction Model.

Data sources:
  - FRED (via fredapi): macro, rates, credit, sentiment
  - yfinance: S&P 500 daily prices, VIX
  - Shiller CAPE: Yale/Shiller online Excel spreadsheet
  - AAII sentiment: local CSV (manual download from https://www.aaii.com/sentimentsurvey/sent_results)
  - FINRA margin debt: local CSV (manual download from https://www.finra.org/investors/learn-to-invest/advanced-investing/margin-statistics)

Usage:
    from src.data_collector import DataCollector
    dc = DataCollector()
    dc.run_all()            # download everything and save to data/raw/
    master = dc.build_master()  # merge and resample to monthly, save to data/processed/master.csv
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ── date range ─────────────────────────────────────────────────────────────────
START_DATE = "1980-01-01"
END_DATE = None  # None = today

# ── FRED series catalogue ──────────────────────────────────────────────────────
# Format: {series_id: (friendly_name, resample_method)}
# resample_method: 'last' | 'mean' | 'sum'
FRED_SERIES = {
    # Yield curve / rates
    "T10Y2Y":    ("yield_spread_10y2y",  "last"),
    "T10Y3M":    ("yield_spread_10y3m",  "last"),
    "DGS10":     ("treasury_10y",        "last"),
    "FEDFUNDS":  ("fed_funds_rate",      "last"),
    # Credit markets
    "BAMLH0A0HYM2":  ("hy_oas_spread",   "last"),
    "BAMLC0A4CBBB":  ("ig_bbb_spread",   "last"),
    # Volatility
    "VIXCLS":    ("vix",                 "last"),
    # Macro
    "UNRATE":    ("unemployment_rate",   "last"),
    "ICSA":      ("initial_claims",      "mean"),   # weekly → monthly mean
    "CFNAI":     ("lei",                 "last"),   # Chicago Fed National Activity Index (USSLIND discontinued Feb 2020)
    "MANEMP":    ("mfg_employment",      "last"),
    "M2SL":      ("m2_money_supply",     "last"),
    "CPIAUCSL":  ("cpi",                 "last"),
    "RSAFS":     ("retail_sales",        "last"),
    # Sentiment
    "UMCSENT":   ("umich_sentiment",     "last"),
    # Additional
    "DTWEXBGS":  ("dxy_usd_index",       "last"),   # Broad goods & services USD index (DTWEXM discontinued Dec 2019)
    "DCOILWTICO": ("wti_crude_oil",      "last"),
}


class DataCollector:
    def __init__(self):
        load_dotenv(ROOT / ".env")
        self.api_key = os.getenv("FRED_API_KEY")
        self._fred = None

    @property
    def fred(self):
        if self._fred is None:
            try:
                from fredapi import Fred
                if not self.api_key:
                    raise ValueError(
                        "FRED_API_KEY not set. Copy .env.example to .env and add your key.\n"
                        "Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html"
                    )
                self._fred = Fred(api_key=self.api_key)
            except ImportError:
                raise ImportError("Install fredapi: pip install fredapi")
        return self._fred

    # ── FRED ───────────────────────────────────────────────────────────────────
    def fetch_fred_series(self, series_id: str, name: str, resample: str) -> pd.Series:
        print(f"  FRED  {series_id} → {name}")
        s = self.fred.get_series(series_id, observation_start=START_DATE)
        s.name = name
        s.index = pd.to_datetime(s.index)
        # Resample to month-end
        if resample == "last":
            s = s.resample("ME").last()
        elif resample == "mean":
            s = s.resample("ME").mean()
        elif resample == "sum":
            s = s.resample("ME").sum()
        return s

    def download_fred(self) -> pd.DataFrame:
        print("Downloading FRED series...")
        frames = {}
        for series_id, (name, resample) in FRED_SERIES.items():
            try:
                frames[name] = self.fetch_fred_series(series_id, name, resample)
            except Exception as e:
                print(f"  WARNING: {series_id} failed — {e}")
        df = pd.DataFrame(frames)
        df.index.name = "date"
        df.to_csv(RAW_DIR / "fred_data.csv")
        print(f"  Saved {df.shape[1]} FRED series to data/raw/fred_data.csv")
        return df

    # ── yfinance ───────────────────────────────────────────────────────────────
    def download_market_data(self) -> pd.DataFrame:
        print("Downloading market data from yfinance...")
        tickers = {"^GSPC": "sp500", "^VIX": "vix_yf"}
        frames = {}
        for ticker, name in tickers.items():
            print(f"  yfinance {ticker} → {name}")
            raw = yf.download(ticker, start=START_DATE, progress=False, auto_adjust=True)
            if raw.empty:
                print(f"  WARNING: {ticker} returned empty data")
                continue
            # Flatten MultiIndex columns if present
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            frames[name + "_close"] = raw["Close"]
            if name == "sp500":
                frames["sp500_open"]  = raw["Open"]
                frames["sp500_high"]  = raw["High"]
                frames["sp500_low"]   = raw["Low"]
                frames["sp500_volume"] = raw["Volume"]

        df = pd.DataFrame(frames)
        df.index = pd.to_datetime(df.index)
        df.index.name = "date"
        df.to_csv(RAW_DIR / "market_data_daily.csv")
        print(f"  Saved daily market data to data/raw/market_data_daily.csv")
        return df

    # ── Shiller CAPE ──────────────────────────────────────────────────────────
    def download_shiller_cape(self) -> pd.Series:
        """
        Downloads Robert Shiller's online data spreadsheet from Yale.
        Returns monthly CAPE (Cyclically Adjusted P/E) series.
        """
        print("Downloading Shiller CAPE data...")
        url = "http://www.econ.yale.edu/~shiller/data/ie_data.xls"
        try:
            df = pd.read_excel(url, sheet_name="Data", header=7, engine="xlrd")
            # Column layout: Date, P, D, E, CPI, Fraction, Rate GS10, Price, Dividend, Earnings, CPI.1, CAPE
            df = df.iloc[:, [0, 10]].copy()
            df.columns = ["date_raw", "cape"]
            df = df.dropna(subset=["cape"])
            # Date is stored as YYYY.MM (e.g. 1990.01)
            df["date_raw"] = df["date_raw"].astype(str)
            df = df[df["date_raw"].str.match(r"^\d{4}\.\d")]
            df["date"] = pd.to_datetime(
                df["date_raw"].apply(lambda x: x[:4] + "-" + x[5:7].zfill(2) + "-01"),
                errors="coerce"
            )
            df = df.dropna(subset=["date"])
            s = df.set_index("date")["cape"].astype(float)
            s.index = s.index + pd.offsets.MonthEnd(0)
            s = s[s.index >= START_DATE]
            s.name = "shiller_cape"
            s.to_csv(RAW_DIR / "shiller_cape.csv")
            print(f"  Saved Shiller CAPE ({len(s)} obs) to data/raw/shiller_cape.csv")
            return s
        except Exception as e:
            print(f"  WARNING: Shiller CAPE download failed — {e}")
            print("  Tip: download manually from http://www.econ.yale.edu/~shiller/data/ie_data.xls")
            print("       and save the CAPE column as data/raw/shiller_cape.csv")
            return pd.Series(name="shiller_cape", dtype=float)

    # ── Manual CSVs ───────────────────────────────────────────────────────────
    def load_aaii_sentiment(self) -> pd.Series:
        """
        Load AAII Bull-Bear spread from manually downloaded CSV.
        Download from: https://www.aaii.com/sentimentsurvey/sent_results
        Expected columns: Date, Bullish, Neutral, Bearish  (or similar)
        """
        path = RAW_DIR / "aaii_sentiment.csv"
        if not path.exists():
            print(f"  SKIP: {path} not found.")
            print("  Download from https://www.aaii.com/sentimentsurvey/sent_results")
            return pd.Series(name="aaii_bull_bear_spread", dtype=float)
        print(f"  Loading AAII sentiment from {path}")
        df = pd.read_csv(path, parse_dates=[0], index_col=0)
        df.index = pd.to_datetime(df.index, errors="coerce")
        df = df.dropna(how="all")
        # Try to find bullish and bearish columns (case-insensitive)
        cols = {c.lower(): c for c in df.columns}
        bull_col = cols.get("bullish") or cols.get("bull")
        bear_col = cols.get("bearish") or cols.get("bear")
        if bull_col and bear_col:
            def _to_float(s):
                # Handle '36.00%' or '0.36' or '36.0' formats
                s = s.astype(str).str.replace('%', '', regex=False).str.strip()
                vals = pd.to_numeric(s, errors='coerce')
                # If values look like they're already in 0–1 range, scale to 0–100
                if vals.median() < 2:
                    vals = vals * 100
                return vals
            spread = _to_float(df[bull_col]) - _to_float(df[bear_col])
        else:
            print(f"  WARNING: Could not find Bullish/Bearish columns in {path}. Columns: {list(df.columns)}")
            return pd.Series(name="aaii_bull_bear_spread", dtype=float)
        spread.name = "aaii_bull_bear_spread"
        spread = spread.resample("ME").last()
        return spread

    def load_margin_debt(self) -> pd.Series:
        """
        Load FINRA margin debt from manually downloaded CSV.
        Download from: https://www.finra.org/investors/learn-to-invest/advanced-investing/margin-statistics
        Expected columns: Date, DebitBalances (or similar)
        """
        path = RAW_DIR / "finra_margin_debt.csv"
        if not path.exists():
            print(f"  SKIP: {path} not found.")
            print("  Download from https://www.finra.org/investors/learn-to-invest/advanced-investing/margin-statistics")
            return pd.Series(name="margin_debt", dtype=float)
        print(f"  Loading margin debt from {path}")
        df = pd.read_csv(path, parse_dates=[0], index_col=0)
        df.index = pd.to_datetime(df.index, errors="coerce")
        df.columns = df.columns.str.lower().str.strip()
        # Find debit balances column
        debt_col = next((c for c in df.columns if "debit" in c or "margin" in c), df.columns[0])
        s = pd.to_numeric(df[debt_col].astype(str).str.replace(',', '', regex=False), errors='coerce')
        s.name = "margin_debt"
        s = s.resample("ME").last()
        return s

    # ── Master builder ─────────────────────────────────────────────────────────
    def build_master(self) -> pd.DataFrame:
        """
        Merge all raw series to a single monthly DataFrame.
        Saves to data/processed/master.csv.
        """
        print("\nBuilding master dataset...")

        fred_df = self._load_or_download_fred()
        market_daily = self._load_or_download_market()
        cape = self._load_or_download_cape()
        aaii = self.load_aaii_sentiment()
        margin = self.load_margin_debt()

        # Monthly S&P 500 close (month-end)
        sp500_monthly = (
            market_daily["sp500_close"]
            .resample("ME").last()
            .rename("sp500")
        )
        vix_monthly = (
            market_daily.get("vix_yf_close", pd.Series(dtype=float))
            .resample("ME").last()
            .rename("vix_yf")
        )

        # Combine — deduplicate each part's index before concat
        def _dedup(p):
            return p[~p.index.duplicated(keep="last")]

        parts = [fred_df, sp500_monthly, vix_monthly, cape, aaii, margin]
        master = pd.concat([_dedup(p) for p in parts if not p.empty], axis=1)
        master.index = pd.to_datetime(master.index)
        master.index.name = "date"
        master = master.sort_index()
        master = master[master.index >= START_DATE]

        master.to_csv(PROCESSED_DIR / "master.csv")
        print(f"\nMaster dataset: {master.shape[0]} rows × {master.shape[1]} cols")
        print(f"Date range: {master.index[0].date()} → {master.index[-1].date()}")
        print(f"Saved to data/processed/master.csv")
        return master

    def run_all(self):
        """Download everything from remote sources."""
        self.download_fred()
        self.download_market_data()
        self.download_shiller_cape()
        print("\nRemote downloads complete.")
        print("To add AAII sentiment: save CSV to data/raw/aaii_sentiment.csv")
        print("To add margin debt:    save CSV to data/raw/finra_margin_debt.csv")

    # ── internal helpers ───────────────────────────────────────────────────────
    def _load_or_download_fred(self) -> pd.DataFrame:
        path = RAW_DIR / "fred_data.csv"
        if path.exists():
            df = pd.read_csv(path, index_col="date", parse_dates=True)
            df.index = df.index + pd.offsets.MonthEnd(0)
            return df
        return self.download_fred()

    def _load_or_download_market(self) -> pd.DataFrame:
        path = RAW_DIR / "market_data_daily.csv"
        if path.exists():
            df = pd.read_csv(path, index_col="date", parse_dates=True)
            return df
        return self.download_market_data()

    def _load_or_download_cape(self) -> pd.Series:
        path = RAW_DIR / "shiller_cape.csv"
        if path.exists():
            s = pd.read_csv(path, index_col=0, parse_dates=True).squeeze()
            s.name = "shiller_cape"
            s.index = pd.to_datetime(s.index) + pd.offsets.MonthEnd(0)
            return s
        return self.download_shiller_cape()


if __name__ == "__main__":
    dc = DataCollector()
    dc.run_all()
    master = dc.build_master()
    print(master.tail())
