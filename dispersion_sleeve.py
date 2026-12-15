"""Daily equity of the dispersion sleeve of DefensiveBook (github.com/marcinzieba4-bot/DispersionForRetail,
scripts/defensivebook_data.py, page /Strategies/DefensiveBook/dispersion/): the correlation-gated option book alone
(put-wing dispersion when implied correlation is high, call dispersion when it is low, event straddles always) at its
in-book sizing of 3.75x equity notional, fed funds on the equity, resized at each monthly cycle (third Friday). No TLT,
no straddle, no sector ETFs. Rebuilt from that repo's daily leg P&L (site/data/live_legs.csv, the file its page uses;
results/volpath_legs_VOLVUE.csv if missing), so it needs a clone:

  python dispersion_sleeve.py [path to the DispersionForRetail clone]

Writes output/dispersion_sleeve_daily.csv: equity, the fed funds rate used, and the daily return in excess of cash
(what the sleeve adds on top of cash, for stacking it on another book).
"""
import io
import os
import sys

import numpy as np
import pandas as pd
import requests

import backtest as bt

DEFAULT = os.path.join(os.path.dirname(bt.HERE), "marcinzieba4-bot", "dispersionforretail")
SIZE = 3.75


def fedfunds(index):
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS", timeout=60)
    r.raise_for_status()
    ff = pd.read_csv(io.StringIO(r.text), na_values=".", index_col=0, parse_dates=True).iloc[:, 0] / 100
    return ff.reindex(ff.index.union(index)).ffill().reindex(index).fillna(0.0)


def third_fridays(index):
    """As dispersion/backtest/engine.third_fridays: the third Friday of each month, or the trading day before it."""
    out = []
    for (y, m), _ in pd.Series(index, index=index).groupby([index.year, index.month]):
        d = pd.Timestamp(y, m, 15)
        tf = d + pd.Timedelta(days=(4 - d.weekday()) % 7)
        i = index.searchsorted(tf, side="right") - 1
        if i >= 0 and index[i].month == m and (tf - index[i]).days <= 3:
            out.append(index[i])
    return pd.DatetimeIndex(sorted(set(out)))


def legs(root):
    live = os.path.join(root, "site", "data", "live_legs.csv")
    f = live if os.path.exists(live) else os.path.join(root, "results", "volpath_legs_VOLVUE.csv")
    return pd.read_csv(f, index_col=0, parse_dates=True)["book_volpath"], f


def equity(book, rf, k=1.0):
    """As defensivebook_data.equity: leg P&L is per $1M at 1x, sized off equity at each cycle start."""
    days = book.index
    tf = third_fridays(days)
    ent = [d for d in tf if d >= days[0]] + ([days[-1]] if days[-1] > tf[-1] else [])
    cash = (1 + rf / 252.0).cumprod()
    out, E = pd.Series(np.nan, index=days), 1.0
    out.iloc[0] = E
    for a, b in zip(ent[:-1], ent[1:]):
        c, q = cash.loc[a:b], book.loc[a:b]
        seg = E * c / c.iloc[0] + k * SIZE * E / 1e6 * (q - q.iloc[0])
        out.loc[a:b] = seg.values
        E = float(seg.iloc[-1])
    return out.ffill()


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    book, src = legs(root)
    rf = fedfunds(book.index)
    eq = equity(book, rf)
    out = pd.DataFrame({"equity": eq, "fedfunds": rf, "excess": (eq.pct_change() - rf / 252).fillna(0.0)})
    out.to_csv(os.path.join(bt.OUT, "dispersion_sleeve_daily.csv"), float_format="%.8g")
    e = eq.dropna()
    m = e.resample("ME").last().pct_change().dropna()
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    print(f"{os.path.relpath(src, root)}  {e.index[0].date()}..{e.index[-1].date()}  CAGR {e.iloc[-1] ** (1 / yrs) - 1:+.2%}  "
          f"vol (monthly) {m.std() * np.sqrt(12):.2%}  Sharpe as published (monthly, no rf) {m.mean() / m.std() * np.sqrt(12):.3f}  "
          f"MaxDD {(e / e.cummax() - 1).min():.2%}   (published: +6.72%, 9.63%, 0.722, -22.56%)")


if __name__ == "__main__":
    main()
