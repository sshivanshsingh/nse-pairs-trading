"""Walk-forward pairs-trading study on NSE equities.

Every year: pick cointegrated same-sector pairs on the previous 3 years only, then trade
them for the next 12 months. Two hedge-ratio methods are compared on the same pairs:
a Kalman filter and a 60-day rolling OLS. All numbers in results/ come from this script.

    python run.py              # real NSE data (downloads once, then uses data/prices.csv)
    python run.py --refresh    # re-download the latest prices
    python run.py --synthetic  # offline demo on simulated prices
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from nsepairs.backtest import Rules, count_trades, pair_returns  # noqa: E402
from nsepairs.coint import select_pairs  # noqa: E402
from nsepairs.data import clean, load_or_download, synthetic_prices  # noqa: E402
from nsepairs.kalman import kalman_hedge, rolling_ols_hedge  # noqa: E402
from nsepairs.metrics import bootstrap_sharpe_ci, summary  # noqa: E402

FORMATION_YEARS = 3
METHODS = {"Kalman filter": kalman_hedge, "Rolling OLS (60d)": rolling_ols_hedge}
Q_DRIFT = 1e-6  # Kalman: how fast the hedge ratio may drift, relative to spread noise


def select_by_year(prices: pd.DataFrame) -> dict[int, list[dict]]:
    """Pairs chosen each January using only the previous FORMATION_YEARS of data."""
    logp = np.log(prices.drop(columns=["NIFTY50"], errors="ignore"))
    chosen = {}
    for year in range(logp.index[0].year + FORMATION_YEARS, logp.index[-1].year + 1):
        form = logp[(logp.index.year >= year - FORMATION_YEARS) & (logp.index.year < year)]
        if (logp.index.year == year).sum() >= 20 and len(form) >= 500:
            chosen[year] = select_pairs(form)
    return chosen


def walk_forward(prices: pd.DataFrame, rules: Rules, chosen: dict[int, list[dict]]) -> tuple[dict, list[dict]]:
    logp = np.log(prices.drop(columns=["NIFTY50"], errors="ignore"))
    daily = {m: [] for m in METHODS}
    pair_log: list[dict] = []
    for year, pairs in chosen.items():
        trade_mask = logp.index.year == year
        window = logp[(logp.index.year >= year - FORMATION_YEARS) & (logp.index.year <= year)]
        for m, fn in METHODS.items():
            rets = []
            for p in pairs:
                hedge = fn(window[p["y"]], window[p["x"]], ve=p["resid_var"], q=Q_DRIFT)
                r = pair_returns(prices.loc[window.index, p["y"]], prices.loc[window.index, p["x"]],
                                 hedge, rules)
                r = r[r.index.year == year]
                rets.append(r)
                if m == "Kalman filter":
                    pair_log.append({"year": year, "pair": f"{p['y']}/{p['x']}", "sector": p["sector"],
                                     "eg_pvalue": round(p["pvalue"], 4), "half_life_days": round(p["half_life"], 1),
                                     "trades": count_trades(r["position"]),
                                     "net_return": round(float((1 + r["net"]).prod() - 1), 4)})
            idx = logp.index[trade_mask]
            if rets:  # equal capital per selected pair
                port = pd.concat([r[["gross", "net", "turnover"]] for r in rets], axis=1, keys=range(len(rets)))
                df = pd.DataFrame({k: port.xs(k, axis=1, level=1).mean(axis=1) for k in ["gross", "net", "turnover"]})
                df["n_pairs"] = len(rets)
            else:  # no pair passed the tests: stay in cash
                df = pd.DataFrame({"gross": 0.0, "net": 0.0, "turnover": 0.0, "n_pairs": 0}, index=idx)
            daily[m].append(df)
    return {m: pd.concat(v) for m, v in daily.items()}, pair_log


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--cost-bps", type=float, default=10.0)
    args = ap.parse_args()

    if args.synthetic:
        prices, source, out = synthetic_prices(), "simulated prices (offline demo)", ROOT / "results" / "synthetic"
    else:
        prices = load_or_download(ROOT / "data" / "prices.csv", args.start, refresh=args.refresh)
        source, out = "Yahoo Finance daily adjusted closes, NSE", ROOT / "results"
    prices = clean(prices)
    out.mkdir(parents=True, exist_ok=True)
    rules = Rules(cost_bps=args.cost_bps)

    chosen = select_by_year(prices)
    daily, pair_log = walk_forward(prices, rules, chosen)
    res: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "data": source,
                 "data_from": str(prices.index[0].date()), "data_to": str(prices.index[-1].date()),
                 "cost_bps_per_side": rules.cost_bps, "entry_z": rules.entry_z, "exit_z": rules.exit_z,
                 "stop_z": rules.stop_z, "methods": {}}
    nifty = prices["NIFTY50"].pct_change() if "NIFTY50" in prices else None
    for m, df in daily.items():
        s = summary(df["net"])
        s["gross_sharpe"] = summary(df["gross"])["sharpe"]
        s["sharpe_ci95"] = bootstrap_sharpe_ci(df["net"])
        s["avg_daily_turnover"] = float(df["turnover"].mean())
        if nifty is not None:
            s["corr_with_nifty"] = float(df["net"].corr(nifty.reindex(df.index)))
        s["sharpe_by_year"] = {int(y): round(summary(g["net"])["sharpe"], 2) for y, g in df.groupby(df.index.year)}
        res["methods"][m] = s
    # Cost sensitivity on the Kalman strategy
    res["cost_sensitivity_kalman"] = {}
    for c in (0, 5, 10, 20, 30):
        d, _ = walk_forward(prices, Rules(cost_bps=c), chosen)
        res["cost_sensitivity_kalman"][c] = round(summary(d["Kalman filter"]["net"])["sharpe"], 3)
    if nifty is not None:
        bench = nifty.reindex(daily["Kalman filter"].index).fillna(0)
        res["nifty_same_period"] = summary(bench)
    res["pairs_traded"] = len(pair_log)
    res["total_trades"] = int(sum(p["trades"] for p in pair_log))

    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(pair_log).to_csv(out / "pairs_by_year.csv", index=False)
    pd.DataFrame({m: d["net"] for m, d in daily.items()}).to_csv(out / "daily_returns.csv")
    write_markdown(res, pair_log, out / "summary.md")
    plot(daily, nifty, out / "equity.png")
    print((out / "summary.md").read_text())


def write_markdown(res: dict, pair_log: list[dict], path: Path) -> None:
    L = [f"# Results (generated by run.py on {res['generated_utc']} UTC)", "",
         f"Data: {res['data']}, {res['data_from']} to {res['data_to']}. Walk-forward: pairs re-selected "
         f"every January on the previous {FORMATION_YEARS} years, traded for the next 12 months. "
         f"Entry |z| > {res['entry_z']}, exit |z| < {res['exit_z']}, stop |z| > {res['stop_z']}, "
         f"{res['cost_bps_per_side']:.0f} bps cost per side, next-day execution.", "",
         "## Performance (net of costs)", "",
         "| Method | Ann. return | Ann. vol | Sharpe | Sharpe 95% CI | Gross Sharpe | Sortino | Max drawdown | Corr. with NIFTY |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m, s in res["methods"].items():
        lo, hi = s["sharpe_ci95"]
        L.append(f"| {m} | {fmt_pct(s['ann_return'])} | {fmt_pct(s['ann_vol'])} | {s['sharpe']:.2f} | "
                 f"[{lo:.2f}, {hi:.2f}] | {s['gross_sharpe']:.2f} | {s['sortino']:.2f} | "
                 f"{fmt_pct(s['max_drawdown'])} | {s.get('corr_with_nifty', float('nan')):.2f} |")
    if "nifty_same_period" in res:
        b = res["nifty_same_period"]
        L.append(f"| NIFTY 50 buy and hold | {fmt_pct(b['ann_return'])} | {fmt_pct(b['ann_vol'])} | "
                 f"{b['sharpe']:.2f} | | | {b['sortino']:.2f} | {fmt_pct(b['max_drawdown'])} | 1.00 |")
    years = sorted({y for s in res["methods"].values() for y in s["sharpe_by_year"]})
    L += ["", "## Sharpe ratio by year", "", "| Method | " + " | ".join(map(str, years)) + " |",
          "|---|" + "---|" * len(years)]
    for m, s in res["methods"].items():
        L.append(f"| {m} | " + " | ".join(f"{s['sharpe_by_year'].get(y, float('nan')):.2f}" for y in years) + " |")
    L += ["", "## Cost sensitivity (Kalman filter)", "", "| Cost per side (bps) | " +
          " | ".join(str(c) for c in res["cost_sensitivity_kalman"]) + " |",
          "|---|" + "---|" * len(res["cost_sensitivity_kalman"]),
          "| Sharpe | " + " | ".join(f"{v:.2f}" for v in res["cost_sensitivity_kalman"].values()) + " |",
          "", f"## Pairs selected ({res['pairs_traded']} pair-years, {res['total_trades']} trades)", "",
          "| Year | Pair | Sector | EG p-value | Half-life (days) | Trades | Net return |",
          "|---|---|---|---|---|---|---|"]
    for p in pair_log:
        L.append(f"| {p['year']} | {p['pair']} | {p['sector']} | {p['eg_pvalue']:.3f} | "
                 f"{p['half_life_days']} | {p['trades']} | {fmt_pct(p['net_return'])} |")
    path.write_text("\n".join(L) + "\n")


def plot(daily: dict, nifty: pd.Series | None, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for m, df in daily.items():
        ax.plot((1 + df["net"]).cumprod(), label=m, lw=1.4)
    if nifty is not None:
        idx = daily["Kalman filter"].index
        ax.plot((1 + nifty.reindex(idx).fillna(0)).cumprod(), label="NIFTY 50", lw=1, color="grey", alpha=0.7)
    ax.axhline(1, color="black", lw=0.5)
    ax.set_title("Growth of 1 (net of costs), walk-forward out of sample")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
