"""Hedge-ratio estimators: a Kalman filter and a rolling-OLS baseline.

Kalman model (log prices):
    state        theta_t = [beta_t, alpha_t],  theta_t = theta_{t-1} + w_t,   w_t ~ N(0, Vw)
    observation  y_t = beta_t * x_t + alpha_t + v_t,                          v_t ~ N(0, ve)

ve is the variance of the cointegrating residual measured in the formation period, and
Vw = ve * diag(q, q/100): q sets how fast the hedge ratio may drift relative to the
spread noise (small q = slow, stable hedge). The hedge used on day t is the filter's
estimate from day t-1, so nothing uses information from the future.

Both estimators return the same columns, and both z-score the spread over the same
trailing window, so a comparison between them isolates the hedge-ratio method.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _zscore(spread: pd.Series, window: int) -> pd.Series:
    mu = spread.rolling(window).mean().shift(1)
    sd = spread.rolling(window).std().shift(1)
    return (spread - mu) / sd


def kalman_hedge(y: pd.Series, x: pd.Series, ve: float = 1e-3, q: float = 1e-6,
                 window: int = 60) -> pd.DataFrame:
    n = len(y)
    yv, xv = y.to_numpy(float), x.to_numpy(float)
    vw = ve * np.diag([q, q / 100])
    theta = np.zeros(2)
    P = np.eye(2)                      # diffuse start: learn the hedge quickly
    beta = np.empty(n)
    alpha = np.empty(n)
    for t in range(n):
        beta[t], alpha[t] = theta      # yesterday's estimate, used for today's spread
        F = np.array([xv[t], 1.0])
        R = P + vw
        Q = F @ R @ F + ve
        e = yv[t] - F @ theta
        K = R @ F / Q
        theta = theta + K * e
        P = R - np.outer(K, F) @ R
    beta_s = pd.Series(beta, index=y.index)
    alpha_s = pd.Series(alpha, index=y.index)
    spread = y - beta_s * x - alpha_s
    return pd.DataFrame({"beta": beta_s, "alpha": alpha_s, "spread": spread, "z": _zscore(spread, window)})


def rolling_ols_hedge(y: pd.Series, x: pd.Series, window: int = 60, **_unused) -> pd.DataFrame:
    """Baseline: hedge ratio from a trailing OLS window (estimated on data up to yesterday)."""
    b = y.rolling(window).cov(x) / x.rolling(window).var()
    a = y.rolling(window).mean() - b * x.rolling(window).mean()
    beta, alpha = b.shift(1), a.shift(1)
    spread = y - beta * x - alpha
    return pd.DataFrame({"beta": beta, "alpha": alpha, "spread": spread, "z": _zscore(spread, window)})
