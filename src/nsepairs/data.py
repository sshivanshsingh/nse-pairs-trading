"""Price data: NSE universe, Yahoo Finance download with retries, local cache, synthetic pairs."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

# Liquid NIFTY 50 stocks grouped by sector. Pairs are only formed inside a sector,
# where a shared economic driver makes a long-run equilibrium plausible.
UNIVERSE: dict[str, list[str]] = {
    "Banks": ["HDFCBANK", "ICICIBANK", "KOTAKBANK", "AXISBANK", "SBIN", "INDUSINDBK"],
    "IT": ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM"],
    "FMCG": ["HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "DABUR"],
    "Auto": ["MARUTI", "M&M", "BAJAJ-AUTO", "HEROMOTOCO", "EICHERMOT"],
    "Pharma": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB"],
    "Metals": ["TATASTEEL", "JSWSTEEL", "HINDALCO"],
}
BENCHMARK = "^NSEI"  # NIFTY 50 index


def all_tickers() -> list[str]:
    return [t for names in UNIVERSE.values() for t in names]


def sector_of(ticker: str) -> str:
    for sector, names in UNIVERSE.items():
        if ticker in names:
            return sector
    raise KeyError(ticker)


def download_prices(start: str, end: str | None = None, retries: int = 3) -> pd.DataFrame:
    """Daily split- and dividend-adjusted closes from Yahoo Finance (NSE tickers end in .NS)."""
    import yfinance as yf

    symbols = {f"{t}.NS": t for t in all_tickers()}
    symbols[BENCHMARK] = "NIFTY50"
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            raw = yf.download(list(symbols), start=start, end=end, auto_adjust=True,
                              progress=False, threads=True)
            close = raw["Close"].rename(columns=symbols)
            if close.dropna(how="all").empty:
                raise RuntimeError("Yahoo Finance returned no data")
            close.index = pd.to_datetime(close.index).tz_localize(None)
            return close.sort_index()
        except Exception as exc:  # network hiccups on CI runners are common
            last_error = exc
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Download failed after {retries} attempts: {last_error}")


def load_or_download(path: Path, start: str, end: str | None = None, refresh: bool = False) -> pd.DataFrame:
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    prices = download_prices(start, end)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path)
    return prices


def clean(prices: pd.DataFrame, min_coverage: float = 0.95) -> pd.DataFrame:
    """Keep columns with enough history, forward-fill short gaps (max 5 days), drop leading NaNs."""
    prices = prices.loc[:, prices.notna().mean() >= min_coverage]
    return prices.ffill(limit=5).dropna(how="any")


def synthetic_prices(n_days: int = 2500, seed: int = 0) -> pd.DataFrame:
    """Fake universe for tests and offline runs: some cointegrated pairs, some independent walks."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    cols: dict[str, np.ndarray] = {}
    for sector, names in UNIVERSE.items():
        common = np.cumsum(rng.normal(0.0003, 0.012, n_days))
        for i, name in enumerate(names):
            if i < 2:  # first two names in each sector share a stochastic trend
                beta = 0.8 + 0.2 * i
                noise = np.zeros(n_days)
                for t in range(1, n_days):  # stationary AR(1) deviation, half-life ~14 days
                    noise[t] = 0.95 * noise[t - 1] + rng.normal(0, 0.01)
                cols[name] = 4.5 + beta * common + noise
            else:
                cols[name] = 4.5 + np.cumsum(rng.normal(0.0003, 0.015, n_days))
    cols["NIFTY50"] = 9 + np.cumsum(rng.normal(0.0004, 0.01, n_days))
    return np.exp(pd.DataFrame(cols, index=idx))
