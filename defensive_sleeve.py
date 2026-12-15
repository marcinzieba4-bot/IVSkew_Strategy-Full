"""Daily equity of the DispersionForRetail "no-sector" DefensiveBook (github.com/marcinzieba4-bot/DispersionForRetail,
scripts/run_profile_nosector.py): the correlation-gated SPY option book at 3.75x, TLT 200-day trend at 38% and a weekly
delta-hedged TLT short straddle at 75% of equity, scaled by k, cash (fed funds) on all equity, rebalanced at each
monthly cycle. Rebuilt from that repo's committed daily leg P&L (results/*_legs_VOLVUE.csv), so it needs a clone:

  python defensive_sleeve.py [path to the DispersionForRetail clone]

Writes output/defensive_nosector_daily.csv: equity at k=1, the fed funds rate used, and the daily return in excess
of cash (what the sleeve adds on top of cash, for stacking it on another book).
"""
import io
import os
import sys

import numpy as np
import pandas as pd
import requests

import backtest as bt

DEFAULT = os.path.join(os.path.dirname(bt.HERE), "marcinzieba4-bot", "dispersionforretail")
WEIGHTS = {"book": 3.75, "tlt": 0.375, "straddle": 0.75}


def fedfunds(index):
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS", timeout=60)
    r.raise_for_status()
    ff = pd.read_csv(io.StringIO(r.text), na_values=".", index_col=0, parse_dates=True).iloc[:, 0] / 100
    return ff.reindex(ff.index.union(index)).ffill().reindex(index).fillna(0.0)


def legs(root):
    res = os.path.join(root, "results")
    book = pd.read_csv(os.path.join(res, "volpath_legs_VOLVUE.csv"), index_col=0, parse_dates=True)["book_volpath"]
    days = book.index
    tlt = pd.read_csv(os.path.join(res, "hedge_etf_legs_VOLVUE.csv"), index_col=0, parse_dates=True)["TLT trend 200d"]
    strad = pd.read_csv(os.path.join(res, "tlt_straddle_legs_VOLVUE.csv"), index_col=0, parse_dates=True)[
        "short straddle W, only IV pct > 50%"]
    ent = list(pd.read_csv(os.path.join(res, "regime_sleeves_VOLVUE.csv"), index_col=0, parse_dates=True).index)
    pnl = pd.DataFrame({"book": book, "tlt": tlt.reindex(days).ffill().fillna(0.0),
                        "straddle": strad.reindex(days).ffill().fillna(0.0)})
    return pnl, ent + [days[-1]]


def equity(pnl, ent, rf, k=1.0):
    """Same accounting as run_profile_nosector.equity: leg P&L is per $1M at 1x, sized off equity at cycle start."""
    days = pnl.index
    cash = (1 + rf / 252.0).cumprod()
    out, E = pd.Series(np.nan, index=days), 1.0
    out.iloc[0] = E
    for a, b in zip(ent[:-1], ent[1:]):
        c = cash.loc[a:b]
        seg = E * c / c.iloc[0]
        for name, w in WEIGHTS.items():
            q = pnl[name].loc[a:b]
            seg = seg + k * w * E / 1e6 * (q - q.iloc[0])
        out.loc[a:b] = seg.values
        E = float(seg.iloc[-1])
    return out.ffill()


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    pnl, ent = legs(root)
    rf = fedfunds(pnl.index)
    eq = equity(pnl, ent, rf)
    r = eq.pct_change()
    out = pd.DataFrame({"equity_k1": eq, "fedfunds": rf, "excess": (r - rf / 252).fillna(0.0)})
    out.to_csv(os.path.join(bt.OUT, "defensive_nosector_daily.csv"), float_format="%.8g")
    m = eq.resample("ME").last().pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    print(f"{eq.index[0].date()}..{eq.index[-1].date()}  CAGR {(eq.iloc[-1]) ** (1 / yrs) - 1:+.1%}  vol (monthly) "
          f"{m.std() * np.sqrt(12):.1%}  Sharpe as published (monthly, no rf) {m.mean() / m.std() * np.sqrt(12):.2f}  "
          f"MaxDD {(eq / eq.cummax() - 1).min():.1%}   (published: +9.8%, 10.6%, 0.93, -19.2%)")


if __name__ == "__main__":
    main()
