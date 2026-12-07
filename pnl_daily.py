"""Daily P&L of the 3-week skew books, marked to market every day.

Same picks, sizing and costs as variants.py (3-week hold): 18 long slots (G1+G3), each
1/18 of capital, bought at the close after the signal and held 15 trading days. Within a
basket positions are buy-and-hold (weights drift); costs are charged at entry and exit;
posted capital in hedged books and empty slots earns the T-bill rate daily. The basket that
is still open is marked to the last close.

Books: A = longs + short own sector ETF, B = longs + short SPY 0.75x, C = longs unhedged, SPY.
Writes output/pnl_daily.csv, output/pnl_monthly.csv and output/pnl.json.
"""
import json
import os

import numpy as np
import pandas as pd

import backtest as bt
import variants as v

STOCK_COST, ETF_COST = v.STOCK_COST, v.ETF_COST
CAPITAL = 100_000


def main():
    px, skew = bt.load()                                  # trimmed to the last skew date
    full = pd.read_csv(os.path.join(bt.DATA, "prices.csv"), index_col=0, parse_dates=True).sort_index()
    full = full[full.notna().mean(axis=1) > 0.5].ffill()
    px = full.loc[:skew.index.max()]
    f = bt.features(px, skew.reindex(px.index).ffill(limit=3))
    rf = pd.read_csv(os.path.join(bt.DATA, "tbill.csv"), index_col=0, parse_dates=True)["IRX"] / 100
    rf = rf.reindex(px.index).ffill().bfill()
    daily_cash = (1 + rf) ** (1 / 252) - 1
    dates = px.index[px.index >= bt.START]
    n = len(bt.SECTORS)

    books = {"A": [], "B": [], "C": []}
    for i in range(0, len(dates) - 1, bt.REBAL):
        d, e = dates[i], dates[i + 1]
        x_i = min(i + 1 + bt.REBAL, len(dates) - 1)
        x = dates[x_i]
        path = px.loc[e:x]
        picks = bt.pick(f, d)
        longs = [(gp[g][0], sec) for sec, gp in picks.items() for g in ("G1", "G3") if g in gp]
        k = len(longs)
        slot = 1 / (2 * n)
        rel = path / path.iloc[0]                         # price relative to entry close
        cash_idx = (1 + daily_cash.loc[e:x]).cumprod() / (1 + daily_cash.loc[e])
        stock_val = sum(rel[t] for t, _ in longs) * slot if k else 0 * cash_idx
        sec_val = sum(rel[s].fillna(rel["SPY"]) for _, s in longs) * slot if k else 0 * cash_idx
        empty_cash = (2 * n - k) * slot * cash_idx
        filled_cash = k * slot * cash_idx
        spy_rel = rel["SPY"]
        # NAV paths starting at 1 at the entry close (before costs)
        navs = {
            "A": stock_val - sec_val + k * slot + (filled_cash - k * slot) + empty_cash,
            "B": stock_val - 0.75 * k * slot * (spy_rel - 1) + (filled_cash - k * slot) + empty_cash,
            "C": stock_val + empty_cash,
        }
        cost = {"A": k * slot * 2 * (STOCK_COST + ETF_COST), "B": k * slot * 2 * (STOCK_COST + 0.75 * ETF_COST),
                "C": k * slot * 2 * STOCK_COST}
        for b, nav in navs.items():
            nav = nav.copy()
            nav.iloc[1:] -= cost[b] / 2                    # entry cost from day 1
            if x_i < len(dates) - 1 or len(path) == bt.REBAL + 1:
                nav.iloc[-1] -= cost[b] / 2                # exit cost on a completed basket
            r = nav.pct_change().iloc[1:]
            books[b].append(r)
    daily = pd.DataFrame({b: pd.concat(s) for b, s in books.items()})
    daily = daily[~daily.index.duplicated(keep="first")]
    daily["SPY"] = px["SPY"].pct_change().reindex(daily.index)
    daily.to_csv(os.path.join(bt.OUT, "pnl_daily.csv"))

    names = {"A": "18 longs + short sector ETFs", "B": "18 longs + short SPY 0.75×", "C": "18 longs, unhedged", "SPY": "SPY buy & hold"}
    nav = (1 + daily).cumprod()
    monthly = (1 + daily).groupby([daily.index.year, daily.index.month]).prod() - 1
    monthly.index.names = ["year", "month"]
    monthly.to_csv(os.path.join(bt.OUT, "pnl_monthly.csv"))
    yearly = (1 + daily).groupby(daily.index.year).prod() - 1
    stats = {}
    for c in daily:
        r = daily[c]
        eq = nav[c]
        dd = eq / eq.cummax() - 1
        yrs = len(r) / 252
        mo = monthly[c]
        stats[c] = {"total": eq.iloc[-1] - 1, "cagr": eq.iloc[-1] ** (1 / yrs) - 1, "vol": r.std() * np.sqrt(252),
                    "sharpe": (r - daily_cash.reindex(r.index)).mean() / r.std() * np.sqrt(252), "maxdd": dd.min(),
                    "maxdd_date": str(dd.idxmin().date()), "pos_months": float((mo > 0).mean()),
                    "best_month": mo.max(), "worst_month": mo.min()}
    out = {"names": names, "asof": str(daily.index[-1].date()), "start": str(daily.index[0].date()),
           "capital": CAPITAL, "stats": stats,
           "dates": [str(x.date()) for x in nav.index],
           "nav": {c: list(np.round(nav[c].values, 5)) for c in nav},
           "dd": {c: list(np.round((nav[c] / nav[c].cummax() - 1).values, 5)) for c in nav},
           "monthly": {c: {f"{y}-{m:02d}": round(float(val), 5) for (y, m), val in monthly[c].items()} for c in monthly},
           "yearly": {c: {str(y): round(float(val), 5) for y, val in yearly[c].items()} for c in yearly}}
    json.dump(out, open(os.path.join(bt.OUT, "pnl.json"), "w"), default=float)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(stats).T.round(3))
    print((yearly * 100).round(1))


if __name__ == "__main__":
    main()
