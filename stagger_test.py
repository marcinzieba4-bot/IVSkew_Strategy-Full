"""Holding period x tranche schedule, marked daily, with CFD-style financing.

A tranche is one basket of the backtest's picks (G1 + G3, 18 slots of 1/18): signal at the close
of d, bought at the close of d+1, held H trading days. A new tranche starts every S trading days,
so M = H / S tranches are open at once and each gets 1/M of the book:
  single calendar   S = H   (the backtest; every start offset 0..H-1 is run)
  weekly tranches   S = 5   (e.g. H = 15: a third of the size goes in each week, held 3 weeks)
  daily tranches    S = 1   (1/H per day; fully calendar-neutral reference)
Positions are held as share quantities (weights drift inside a tranche). Same-ticker trades of
tranches that exit and enter on the same close are netted before costs.

Account model (a CFD account at 1x = long notional equal to equity; returns scale with leverage):
  costs      10 bp per side on stocks, 2 bp per side on ETFs
  financing  longs pay LONG_FIN per year, shorts receive SHORT_CREDIT per year (calendar days);
             idle equity earns nothing
Hedges: A = equal $ short of each long's own sector ETF; B = short SPY at 0.75x the long $.
Leverage: simulate_levered sizes each tranche at entry to L x equity / M and holds it unchanged
(no daily re-levering), with ruin at zero equity.
Writes output/stagger_test.csv (one row per configuration and offset) and output/stagger_leverage.csv.
"""
import os

import numpy as np
import pandas as pd

import backtest as bt

LONG_FIN, SHORT_CREDIT = 0.05, 0.035
STOCK_COST, ETF_COST = 0.0010, 0.0002
HOLDS = (5, 10, 15, 20, 30, 40, 60)
LEVS = (1, 2, 3, 4, 5, 6, 8, 10, 15)
ETFS = set(bt.SECTORS) | {"SPY"}


def picks_cache(px, f):
    start = int(np.searchsorted(px.index, pd.Timestamp(bt.START)))
    out = {}
    for i in range(start - 1, len(px.index)):
        out[i] = [(gp[g][0], sec) for sec, gp in bt.pick(f, px.index[i]).items() for g in ("G1", "G3") if g in gp]
    return start, out


def simulate(px, P, cols, picks, start, hold, step, offset, hedge):
    """Daily returns at 1x for one schedule. P: price array (T x N), cols: ticker -> column."""
    T = len(px.index)
    m = hold // step
    H = np.zeros((T, len(cols)))
    for i in range(start + offset, T - 1, step):
        e, x = i + 1, min(i + 1 + hold, T)    # held at the closes e .. x-1, sold at the close of x
        longs = picks[i]
        w = 1 / (18 * m)
        for t, sec in longs:
            H[e:x, cols[t]] += w / P[e, cols[t]]
            if hedge == "A":
                h = sec if np.isfinite(P[e, cols[sec]]) else "SPY"
                H[e:x, cols[h]] -= w / P[e, cols[h]]
        if hedge == "B" and longs:
            H[e:x, cols["SPY"]] -= 0.75 * w * len(longs) / P[e, cols["SPY"]]
    Pz = np.nan_to_num(P)
    pnl = np.zeros(T)
    pnl[1:] = (H[:-1] * np.diff(Pz, axis=0)).sum(axis=1)
    rate = np.array([ETF_COST if c in ETFS else STOCK_COST for c in cols])
    trades = np.abs(np.diff(np.vstack([np.zeros(len(cols)), H]), axis=0)) * Pz
    tc = (trades * rate).sum(axis=1)
    val = H * Pz
    days = np.r_[np.diff(px.index.values).astype("timedelta64[D]").astype(float), 1.0]
    fin = ((np.clip(val, 0, None).sum(axis=1) * LONG_FIN + np.clip(val, None, 0).sum(axis=1) * SHORT_CREDIT)
           * days / 365)
    r = pnl - tc
    r[1:] -= fin[:-1]
    s = slice(start + offset + 1, T)
    return pd.Series(r[s], index=px.index[s]), tc[s].sum(), fin[s].sum(), trades[s].sum(), \
        float(np.mean((np.abs(H[s]) > 0).sum(axis=1)))


def metrics(r, tc, fin, traded):
    yrs = len(r) / 252
    eq = (1 + r).cumprod()
    return {"CAGR": eq.iloc[-1] ** (1 / yrs) - 1, "Vol": r.std() * np.sqrt(252),
            "Sharpe": r.mean() / r.std() * np.sqrt(252), "Max DD": (eq / eq.cummax() - 1).min(),
            "Trading cost/yr": tc / yrs, "Net financing/yr": fin / yrs, "Turnover/yr": traded / yrs}


def main():
    px, skew = bt.load()
    f = bt.features(px, skew)
    start, picks = picks_cache(px, f)
    cols_l = list(px.columns)
    cols = {c: k for k, c in enumerate(cols_l)}
    P = px.values.astype(float)
    rows = []
    for hedge in ("A", "B"):
        for hold in HOLDS:
            schemes = [("single calendar", hold, range(hold))]
            if hold > 5:
                schemes.append(("weekly tranches", 5, range(5)))
            schemes.append(("daily tranches", 1, [0]))
            for name, step, offsets in schemes:
                for off in offsets:
                    r, tc, fin, traded, npos = simulate(px, P, cols, picks, start, hold, step, off, hedge)
                    rows.append({"hedge": hedge, "hold": hold, "scheme": name, "offset": off, "positions": npos,
                                 **metrics(r, tc, fin, traded)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(bt.OUT, "stagger_test.csv"), index=False)
    g = res.groupby(["hedge", "hold", "scheme"], sort=False)
    summ = g.agg(Sharpe_med=("Sharpe", "median"), Sharpe_min=("Sharpe", "min"), Sharpe_max=("Sharpe", "max"),
                 CAGR_med=("CAGR", "median"), CAGR_min=("CAGR", "min"), MaxDD_med=("Max DD", "median"),
                 MaxDD_worst=("Max DD", "min"), tc=("Trading cost/yr", "median"), fin=("Net financing/yr", "median"),
                 turnover=("Turnover/yr", "median"), positions=("positions", "median"), runs=("Sharpe", "size"))
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string())
    lev_rows = []
    for hedge, hold in (("A", 15), ("A", 20), ("A", 30), ("A", 40), ("B", 15), ("B", 30)):
        for L in LEVS:
            for off in range(5):
                eq = simulate_levered(px, P, cols, picks, start, hold, 5, off, hedge, L)
                ruin = bool(eq.iloc[-1] <= 0)
                lev_rows.append({"hedge": hedge, "hold": hold, "L": L, "offset": off, "ruin": ruin,
                                 "CAGR": -1.0 if ruin else eq.iloc[-1] ** (252 / len(eq)) - 1,
                                 "Max DD": (eq.clip(lower=0) / eq.cummax() - 1).min(),
                                 "Worst 3wk": (eq.shift(-15) / eq - 1).min()})
    lev = pd.DataFrame(lev_rows)
    lev.to_csv(os.path.join(bt.OUT, "stagger_leverage.csv"), index=False)
    print(lev.groupby(["hedge", "hold", "L"]).agg(CAGR_med=("CAGR", "median"), CAGR_worst=("CAGR", "min"),
          DD_med=("Max DD", "median"), DD_worst=("Max DD", "min"), ruined=("ruin", "sum")).round(3).to_string())



def simulate_levered(px, P, cols, picks, start, hold, step, offset, hedge, lev):
    """Equity path when each tranche is sized at entry to lev x equity / M and then held unchanged
    (no daily re-levering). Returns the equity series (starts at 1); stops at ruin (equity <= 0)."""
    T, N = len(px.index), len(cols)
    m = hold // step
    rate = np.array([ETF_COST if c in ETFS else STOCK_COST for c in cols])
    Pz = np.nan_to_num(P)
    days = np.r_[np.diff(px.index.values).astype("timedelta64[D]").astype(float), 1.0]
    enter, leave = {}, {}
    for i in range(start + offset, T - 1, step):
        e, x = i + 1, i + 1 + hold
        u = np.zeros(N)
        w = 1 / (18 * m)
        for t, sec in picks[i]:
            u[cols[t]] += w / P[e, cols[t]]
            if hedge == "A":
                h = sec if np.isfinite(P[e, cols[sec]]) else "SPY"
                u[cols[h]] -= w / P[e, cols[h]]
        if hedge == "B" and picks[i]:
            u[cols["SPY"]] -= 0.75 * w * len(picks[i]) / P[e, cols["SPY"]]
        enter.setdefault(e, []).append((i, u))
        if x < T:
            leave.setdefault(x, []).append(i)
    H, E, scale, eq = np.zeros(N), 1.0, {}, []
    t0 = start + offset + 1
    for t in range(t0, T):
        if t > t0:
            E += H @ (Pz[t] - Pz[t - 1])
        old = H.copy()
        for i in leave.get(t, []):
            H -= scale.pop(i)
        for i, u in enter.get(t, []):
            scale[i] = lev * max(E, 0.0) * u
            H += scale[i]
        E -= (np.abs(H - old) * Pz[t] * rate).sum()
        val = H * Pz[t]
        E -= (np.clip(val, 0, None).sum() * LONG_FIN + np.clip(val, None, 0).sum() * SHORT_CREDIT) * days[t] / 365
        eq.append(E)
        if E <= 0:
            break
    return pd.Series(eq, index=px.index[t0:t0 + len(eq)])


if __name__ == "__main__":
    main()
