"""Signals and a dollar-neutral pairs backtest with costs and next-day execution."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Rules:
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0      # give up if the spread keeps diverging
    cost_bps: float = 10.0   # brokerage, STT, exchange fees and slippage per side, in bps


def band_positions(z: pd.Series, rules: Rules) -> pd.Series:
    """+1 = long the spread (long y, short x), -1 = short the spread, 0 = flat. Stateful bands."""
    pos = np.zeros(len(z))
    cur = 0
    for i, v in enumerate(z.to_numpy()):
        if np.isnan(v):
            cur = 0
        elif cur == 0:
            if v > rules.entry_z and v < rules.stop_z:
                cur = -1
            elif v < -rules.entry_z and v > -rules.stop_z:
                cur = 1
        elif abs(v) < rules.exit_z or abs(v) > rules.stop_z:
            cur = 0
        pos[i] = cur
    return pd.Series(pos, index=z.index)


def pair_returns(px_y: pd.Series, px_x: pd.Series, hedge: pd.DataFrame, rules: Rules) -> pd.DataFrame:
    """Daily returns per unit of gross capital.

    Signal at today's close, trade at tomorrow's close (shift by one day), so the strategy
    never uses a price it could not have traded at. Weights: long 1, short beta, scaled so
    gross exposure is 1. Costs are charged on every change in weights.
    """
    pos = band_positions(hedge["z"], rules)
    beta = hedge["beta"].clip(lower=0)
    gross = 1 + beta
    w_y = (pos / gross).shift(1).fillna(0)
    w_x = (-pos * beta / gross).shift(1).fillna(0)
    r_y, r_x = px_y.pct_change().fillna(0), px_x.pct_change().fillna(0)
    turnover = w_y.diff().abs().fillna(w_y.abs()) + w_x.diff().abs().fillna(w_x.abs())
    gross_ret = w_y * r_y + w_x * r_x
    net = gross_ret - turnover * rules.cost_bps / 1e4
    return pd.DataFrame({"position": pos.shift(1).fillna(0), "gross": gross_ret, "net": net,
                         "turnover": turnover})


def count_trades(position: pd.Series) -> int:
    opened = (position != 0) & (position.shift(1).fillna(0) == 0)
    return int(opened.sum())
