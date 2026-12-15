"""Cointegration tests and pair selection."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

from .data import UNIVERSE


def ols_hedge(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """OLS of y on x with intercept; returns (alpha, beta)."""
    fit = sm.OLS(y.values, sm.add_constant(x.values)).fit()
    return float(fit.params[0]), float(fit.params[1])


def half_life(spread: pd.Series) -> float:
    """Mean-reversion half-life in days from an AR(1) fit: d(s_t) = k * s_{t-1} + e."""
    lag = spread.shift(1).dropna()
    delta = spread.diff().dropna().loc[lag.index]
    k = sm.OLS(delta.values, sm.add_constant(lag.values)).fit().params[1]
    return float(-np.log(2) / k) if k < 0 else float("inf")


def engle_granger(y: pd.Series, x: pd.Series) -> dict:
    """Engle-Granger test on log prices, run in both directions; keeps the stronger one."""
    best = None
    for dep, ind in ((y, x), (x, y)):
        _, pval, _ = coint(dep, ind)
        if best is None or pval < best["pvalue"]:
            alpha, beta = ols_hedge(dep, ind)
            spread = dep - beta * ind - alpha
            best = {"y": dep.name, "x": ind.name, "pvalue": float(pval), "alpha": alpha,
                    "beta": beta, "half_life": half_life(spread),
                    "resid_var": float(spread.var())}
    return best


def select_pairs(log_prices: pd.DataFrame, pvalue: float = 0.05, min_hl: float = 2,
                 max_hl: float = 60, max_pairs: int = 5) -> list[dict]:
    """Test every same-sector pair; keep cointegrated ones with a tradable half-life."""
    found = []
    for sector, names in UNIVERSE.items():
        names = [n for n in names if n in log_prices.columns]
        for a, b in combinations(names, 2):
            res = engle_granger(log_prices[a], log_prices[b])
            res["sector"] = sector
            if res["pvalue"] < pvalue and min_hl <= res["half_life"] <= max_hl and res["beta"] > 0:
                found.append(res)
    found.sort(key=lambda r: r["pvalue"])
    return found[:max_pairs]
