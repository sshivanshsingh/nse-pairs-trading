"""Performance statistics and a stationary-bootstrap confidence interval for the Sharpe ratio."""
from __future__ import annotations

import numpy as np
import pandas as pd

DAYS = 252


def sharpe(r: pd.Series) -> float:
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(DAYS)) if sd > 0 else float("nan")


def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def summary(r: pd.Series) -> dict:
    r = r.dropna()
    downside = r[r < 0].std() * np.sqrt(DAYS)
    years = len(r) / DAYS
    total = float((1 + r).prod())
    return {
        "ann_return": float(total ** (1 / years) - 1) if years > 0 else float("nan"),
        "ann_vol": float(r.std() * np.sqrt(DAYS)),
        "sharpe": sharpe(r),
        "sortino": float(r.mean() * DAYS / downside) if downside > 0 else float("nan"),
        "max_drawdown": max_drawdown(r),
        "hit_rate": float((r[r != 0] > 0).mean()) if (r != 0).any() else float("nan"),
        "days": int(len(r)),
    }


def bootstrap_sharpe_ci(r: pd.Series, n_boot: int = 2000, block: int = 20, level: float = 0.95,
                        seed: int = 0) -> tuple[float, float]:
    """Politis-Romano stationary bootstrap: resamples blocks of random length (mean `block`)
    so autocorrelation in daily returns is preserved."""
    x = r.dropna().to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    p = 1.0 / block
    # Build all resampled index paths at once: a new random start with prob. p, else step forward.
    jumps = rng.random((n_boot, n)) < p
    jumps[:, 0] = True
    starts = rng.integers(n, size=(n_boot, n))
    block_id = np.cumsum(jumps, axis=1)
    first_pos = np.where(jumps, np.arange(n), 0)
    first_pos = np.maximum.accumulate(first_pos, axis=1)     # position where current block began
    start_val = np.take_along_axis(np.where(jumps, starts, 0), first_pos, axis=1)
    idx = (start_val + (np.arange(n) - first_pos)) % n
    s = x[idx]
    sd = s.std(axis=1)
    stats = np.where(sd > 0, s.mean(axis=1) / np.where(sd > 0, sd, 1) * np.sqrt(DAYS), 0.0)
    lo, hi = np.quantile(stats, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
