"""Entry-timing and rebalance-calendar test.

Part 1 - timing. The backtest reads skew and prices at the close of day d and buys at the close
of d+1 (what a trader does with AlphaQuery: yesterday's skew is on the page in the morning, the
basket is bought at today's close). Variants:
  same-day (look-ahead)  : skew + prices of d, bought at the close of d. Not tradable: VolVue /
                           AlphaQuery publish d's skew after the close. Shows how much a same-day
                           entry would flatter the result.
  base                   : skew + prices of d, bought at the close of d+1 (the backtest).
  stale skew             : skew of d-1, prices of d, bought at d+1 (AlphaQuery one day late).
  signal 1 day older     : skew + prices of d-1, bought at d+1.
  signal 2 days older    : skew + prices of d-2, bought at d+1.
Part 2 - calendar. The 15-day rebalance grid starts on 2018-06-01. Each of the 15 possible start
offsets gives a different set of entry dates; the spread across them shows how much of the
result is the luck of the calendar.

Books (same slot maths and costs as variants.py, 3-week hold, 18 long slots of 1/18, empty slots
in T-bills): A = longs + short own sector ETF; B = longs + short SPY 0.75x.
Writes output/timing_test.csv and output/timing_calendar.csv.
"""
import os

import numpy as np
import pandas as pd

import backtest as bt
import variants as v

PPY = 252 / bt.REBAL


def baskets(px, fsig, rfx, sig_pos, lag_entry):
    """Per-basket returns. sig_pos: positions of signal days in px.index; entry = signal + lag_entry."""
    n = len(bt.SECTORS)
    rows = []
    for i in sig_pos:
        e_i = i + lag_entry
        x_i = e_i + bt.REBAL
        if x_i >= len(px.index):
            break
        d, e, x = px.index[i], px.index[e_i], px.index[x_i]
        r_f = float(rfx.loc[e])
        cash = (1 + r_f) ** ((x - e).days / 365) - 1
        spy = px.at[x, "SPY"] / px.at[e, "SPY"] - 1
        a, b, k = [], [], 0
        for sec, gp in bt.pick(fsig, d).items():
            for g in ("G1", "G3"):
                if g not in gp:
                    continue
                t = gp[g][0]
                rs = px.at[x, t] / px.at[e, t] - 1
                rsec = px.at[x, sec] / px.at[e, sec] - 1
                rsec = spy if not np.isfinite(rsec) else rsec
                a.append(rs - rsec - 2 * v.STOCK_COST - 2 * v.ETF_COST + cash)
                b.append(rs - 0.75 * spy - 2 * v.STOCK_COST - 0.75 * 2 * v.ETF_COST + 0.75 * cash)
                k += 1
        rows.append({"signal": d, "entry": e, "exit": x, "cash": cash, "SPY": spy, "n": k,
                     "A": (sum(a) + (2 * n - k) * cash) / (2 * n), "B": (sum(b) + (2 * n - k) * cash) / (2 * n)})
    return pd.DataFrame(rows).set_index("exit")


def stats(r, cash):
    eq = (1 + r).cumprod()
    ex = r - cash
    return {"CAGR": eq.iloc[-1] ** (PPY / len(r)) - 1, "Sharpe": ex.mean() / ex.std() * np.sqrt(PPY),
            "Max DD": (eq / eq.cummax() - 1).min(), "Hit rate": (r > 0).mean(), "Avg / basket": r.mean(),
            "Baskets": len(r)}


def main():
    px, skew = bt.load()
    f = bt.features(px, skew)
    f_stale = dict(f, skew=f["skew"].shift(1))
    _, rf = v.load_iv()
    rfx = rf.reindex(px.index).ffill().bfill()
    start = int(np.searchsorted(px.index, pd.Timestamp(bt.START)))
    grid = list(range(start, len(px.index), bt.REBAL))

    # Part 1: same entry calendar (entry = grid day + 1) for every tradable variant;
    # the same-day variant buys on the grid day itself.
    variants = {
        "same-day entry (look-ahead, not tradable)": (f, [i + 1 for i in grid], 0),
        "base: skew d, buy close d+1 (backtest, your trade)": (f, grid, 1),
        "stale skew: skew d-1, prices d, buy d+1": (f_stale, grid, 1),
        "signal 1 day older: d-1, buy d+1": (f, [i - 1 for i in grid], 2),
        "signal 2 days older: d-2, buy d+1": (f, [i - 2 for i in grid], 3),
    }
    out, per = {}, {}
    for name, (fs, pos, lag) in variants.items():
        p = baskets(px, fs, rfx, pos, lag)
        per[name] = p
        for book in ("A", "B"):
            out[(name, book)] = stats(p[book], p["cash"])
    res = pd.DataFrame(out).T
    res.index.names = ["timing", "book"]
    res.to_csv(os.path.join(bt.OUT, "timing_test.csv"))

    # Part 2: 15 calendar offsets, base timing
    cal = {}
    for k in range(bt.REBAL):
        p = baskets(px, f, rfx, [i + k for i in grid], 1)
        for book in ("A", "B"):
            cal[(k, book)] = stats(p[book], p["cash"])
    cal = pd.DataFrame(cal).T
    cal.index.names = ["offset", "book"]
    cal.to_csv(os.path.join(bt.OUT, "timing_calendar.csv"))

    pd.set_option("display.width", 220)
    fmt = {"CAGR": "{:+.1%}", "Sharpe": "{:.2f}", "Max DD": "{:.1%}", "Hit rate": "{:.0%}",
           "Avg / basket": "{:+.2%}", "Baskets": "{:.0f}"}
    show = lambda df: df.apply(lambda c: c.map(lambda x, f_=fmt[c.name]: f_.format(x)))  # noqa: E731
    print("PART 1 - timing (A = short sector ETFs, B = short SPY 0.75x)")
    print(show(res).to_string())
    print("\nPART 2 - 15 rebalance calendars (offset 0 = the backtest's; offset 14 = every entry one day earlier)")
    for book in ("A", "B"):
        c = cal.xs(book, level="book")
        print(f"book {book}: Sharpe min {c.Sharpe.min():.2f} | median {c.Sharpe.median():.2f} | max {c.Sharpe.max():.2f} "
              f"| backtest's calendar {c.Sharpe.loc[0]:.2f} (rank {int((c.Sharpe > c.Sharpe.loc[0]).sum()) + 1} of 15) "
              f"| one day earlier {c.Sharpe.loc[14]:.2f}")
        print(f"        CAGR   min {c.CAGR.min():+.1%} | median {c.CAGR.median():+.1%} | max {c.CAGR.max():+.1%} "
              f"| backtest's {c.CAGR.loc[0]:+.1%} | one day earlier {c.CAGR.loc[14]:+.1%}")
        print(f"        MaxDD  worst {c['Max DD'].min():.1%} | median {c['Max DD'].median():.1%} | backtest's {c['Max DD'].loc[0]:.1%}")
    print(show(cal.xs("A", level="book")).to_string())


if __name__ == "__main__":
    main()
