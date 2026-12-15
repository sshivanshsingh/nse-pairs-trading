# Pairs Trading on NSE Equities with a Kalman-Filter Hedge Ratio

A walk-forward statistical-arbitrage study on liquid NIFTY 50 stocks. Every January the
strategy picks cointegrated pairs inside each sector using only the previous three years,
then trades them for the next twelve months. Two hedge-ratio estimators are compared on
the same pairs: a **Kalman filter** and a **60-day rolling OLS** baseline.

All numbers in [`results/`](results) are produced by `run.py`. None are typed by hand.
A GitHub Actions workflow downloads the data, runs the tests and the study, and commits
the results.

![Equity curve](results/equity.png)

## Results

See [`results/summary.md`](results/summary.md) for the full tables:

- annual return, volatility, Sharpe and Sortino ratios, and maximum drawdown, net of costs
- a 95% confidence interval for the Sharpe ratio (stationary bootstrap)
- Sharpe ratio by year, and correlation with the NIFTY 50
- Sharpe ratio at 0, 5, 10, 20 and 30 bps cost per side
- every pair selected each year, with its cointegration p-value, half-life, trades and return

## Method

1. **Universe.** 28 NIFTY 50 stocks in six sectors: banks, IT, FMCG, auto, pharma and
   metals. Daily adjusted closes from Yahoo Finance, from 2015.
2. **Pair selection.** Every same-sector pair is tested with the Engle-Granger
   cointegration test on log prices, in both directions. A pair is kept if p < 0.05 and the
   spread's mean-reversion half-life (from an AR(1) fit) is between 2 and 60 days. The five
   strongest pairs are traded.
3. **Hedge ratio.**
   - *Kalman filter.* The hedge ratio and intercept follow random walks. The observation
     noise is the spread variance measured in the formation period, so the filter is
     calibrated per pair without peeking at the trading year.
   - *Rolling OLS.* Regression on the last 60 days.
   Both use only data up to the previous day.
4. **Signals.** The spread is z-scored over a 60-day window. Enter when |z| > 2, exit when
   |z| < 0.5, and stop out when |z| > 4.
5. **Execution and costs.** Dollar-neutral long/short positions sized by the hedge ratio,
   gross exposure 1. Signals are traded at the next day's close. A cost of 10 bps per side,
   covering brokerage, STT, exchange fees and slippage, is charged on every change in
   position. Capital is split equally across the pairs traded that year.
6. **Validation.** Out-of-sample walk-forward only, a bootstrap confidence interval for the
   Sharpe ratio, results by year, and a cost-sensitivity table.

## Run it

```bash
pip install -r requirements.txt
pytest -q tests            # checks each method on simulated data with known answers
python run.py              # real NSE data (cached in data/prices.csv after the first run)
python run.py --refresh    # download the latest prices
python run.py --synthetic  # offline demo on simulated prices
```

## Code

| File | What it does |
|---|---|
| `src/nsepairs/data.py` | NSE universe by sector, Yahoo Finance download with retries, cleaning, simulated prices |
| `src/nsepairs/coint.py` | OLS hedge, Engle-Granger test, AR(1) half-life, pair selection |
| `src/nsepairs/kalman.py` | Kalman-filter and rolling-OLS hedge ratios, spread z-score |
| `src/nsepairs/backtest.py` | Band signals, dollar-neutral backtest with next-day fills and costs |
| `src/nsepairs/metrics.py` | Sharpe, Sortino, drawdown, stationary-bootstrap Sharpe CI |
| `run.py` | Walk-forward study; writes `results/` |
| `tests/test_nsepairs.py` | Unit tests on planted cointegrated pairs, look-ahead and timing checks |

## Limitations

- Short selling Indian cash equities overnight isn't allowed, so in practice the short leg
  would use single-stock futures. Futures basis and margin aren't modelled.
- Daily closes only. There's no intraday execution or market-impact model.
- The universe is today's NIFTY 50 names, which adds some survivorship bias.

## How AI was used

This project was written with the help of an AI coding assistant. The tests check each
method against simulated data with known answers, and every reported number is generated
by `run.py`.

## References

- Engle, R. & Granger, C. (1987). Co-integration and Error Correction. *Econometrica*, 55(2).
- Gatev, E., Goetzmann, W. & Rouwenhorst, K. G. (2006). Pairs Trading. *Review of Financial Studies*, 19(3).
- Chan, E. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley. (Kalman-filter hedge ratios)
- Politis, D. & Romano, J. (1994). The Stationary Bootstrap. *JASA*, 89(428).
