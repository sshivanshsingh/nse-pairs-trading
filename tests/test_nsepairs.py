"""Each method must recover structure planted in simulated data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from nsepairs.backtest import Rules, band_positions, pair_returns  # noqa: E402
from nsepairs.coint import engle_granger, half_life, select_pairs  # noqa: E402
from nsepairs.data import synthetic_prices  # noqa: E402
from nsepairs.kalman import kalman_hedge  # noqa: E402
from nsepairs.metrics import bootstrap_sharpe_ci, max_drawdown, sharpe  # noqa: E402

RNG = np.random.default_rng(42)


def make_pair(n=1500, beta=1.3, phi=0.9):
    x = pd.Series(5 + np.cumsum(RNG.normal(0, 0.01, n)))
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + RNG.normal(0, 0.005)
    y = pd.Series(0.2 + beta * x.values + s)
    return y.rename("Y"), x.rename("X"), s


def test_engle_granger_finds_planted_pair_and_rejects_random_walks():
    y, x, _ = make_pair()
    assert engle_granger(y, x)["pvalue"] < 0.01
    a = pd.Series(np.cumsum(RNG.normal(0, 0.01, 1500)), name="A")
    b = pd.Series(np.cumsum(RNG.normal(0, 0.01, 1500)), name="B")
    assert engle_granger(a, b)["pvalue"] > 0.05


def test_half_life_matches_ar1_coefficient():
    _, _, s = make_pair(n=5000, phi=0.9)
    expected = -np.log(2) / np.log(0.9)  # about 6.6 days
    assert abs(half_life(pd.Series(s)) - expected) < 1.5


def test_kalman_recovers_hedge_ratio():
    y, x, _ = make_pair(beta=1.3)
    k = kalman_hedge(y, x, ve=0.005 ** 2 / (1 - 0.81))
    assert abs(k["beta"].iloc[500:].mean() - 1.3) < 0.05


def test_kalman_uses_no_future_information():
    y, x, _ = make_pair()
    full = kalman_hedge(y, x)
    cut = kalman_hedge(y.iloc[:800], x.iloc[:800])
    pd.testing.assert_series_equal(full["beta"].iloc[:800], cut["beta"])


def test_band_positions_enter_and_exit():
    z = pd.Series([0, 2.5, 1.0, 0.3, -2.5, -0.2, 5.0])
    pos = band_positions(z, Rules(entry_z=2, exit_z=0.5, stop_z=4)).tolist()
    assert pos == [0, -1, -1, 0, 1, 0, 0]


def test_trades_execute_next_day():
    idx = pd.RangeIndex(5)
    py, px = pd.Series([100, 110, 121, 121, 121.0], idx), pd.Series([100.0] * 5, idx)
    hedge = pd.DataFrame({"beta": 1.0, "z": [-3, 0.0, 0, 0, 0]}, index=idx)
    r = pair_returns(py, px, hedge, Rules(entry_z=2, exit_z=0.5, cost_bps=0))
    # signal on day 0 -> position from day 1 -> earns day-1 return 10% * 0.5 weight, then exits
    assert r["gross"].iloc[0] == 0
    assert abs(r["gross"].iloc[1] - 0.05) < 1e-12


def test_select_pairs_finds_planted_sector_pairs():
    logp = np.log(synthetic_prices(n_days=800))
    chosen = {frozenset((p["y"], p["x"])) for p in select_pairs(logp, max_pairs=10)}
    assert frozenset(("HDFCBANK", "ICICIBANK")) in chosen
    assert frozenset(("TCS", "INFY")) in chosen


def test_metrics():
    r = pd.Series([0.01, -0.02, 0.03])
    assert abs(max_drawdown(r) - (-0.02)) < 1e-12
    noise = pd.Series(RNG.normal(0.001, 0.01, 2000))
    lo, hi = bootstrap_sharpe_ci(noise, n_boot=300)
    assert lo < sharpe(noise) < hi
