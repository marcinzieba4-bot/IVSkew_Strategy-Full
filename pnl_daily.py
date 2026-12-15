"""Daily P&L of the weekly-tranche skew book, marked to market every day.

Schedule (backtest.HOLD, backtest.STEP): every STEP trading days a new basket (tranche) of the
G1+G3 picks is formed at the close of the signal day d and bought at the close of d+1, then held
HOLD trading days. HOLD // STEP tranches overlap; each gets 1/M of the book's NAV at its entry,
split into 18 slots of 1/18 (an empty slot stays in cash). Positions are held as share quantities
(weights drift inside a tranche). Same-ticker trades of tranches that exit and enter on the same
close are netted before costs. Idle cash (NAV minus the net market value of positions, so short
proceeds included) earns the T-bill rate daily.

Books: A = longs + equal-$ short of each long's sector ETF, B = longs + short SPY at 0.75x the long $,
C = longs unhedged, SPY = buy & hold. Costs: 10 bp per side on stocks, 2 bp on ETFs (variants.py).
Writes output/pnl_daily.csv, output/pnl_monthly.csv, output/pnl.json and output/tranches.csv
(one row per position of every tranche, book A, with its planned exit date and tranche return).
"""
import json
import os

import numpy as np
import pandas as pd

import backtest as bt
import variants as v

STOCK_COST, ETF_COST = v.STOCK_COST, v.ETF_COST
CAPITAL = 100_000
ETFS = set(bt.SECTORS) | {"SPY"}
# NYSE full-day closures, used to project planned exit dates past the last close
HOLIDAYS = ["2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
            "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24"]


def tranche_starts(index):
    """Positions (in index) of the signal days on the weekly grid."""
    start = int(np.searchsorted(index, pd.Timestamp(bt.START)))
    return list(range(start, len(index) - 1, bt.STEP))


def run_book(px, P, cols, picks, hedge, daily_cash):
    T, N = len(px.index), len(cols)
    m = bt.HOLD // bt.STEP
    rate = np.array([ETF_COST if c in ETFS else STOCK_COST for c in cols])
    Pz = np.nan_to_num(P)
    enter, leave = {}, {}
    for i in tranche_starts(px.index):
        e, x = i + 1, i + 1 + bt.HOLD
        u = np.zeros(N)
        w = 1 / (18 * m)
        for t, sec, _ in picks[i]:
            u[cols[t]] += w / P[e, cols[t]]
            if hedge == "A":
                h = sec if np.isfinite(P[e, cols[sec]]) else "SPY"
                u[cols[h]] -= w / P[e, cols[h]]
        if hedge == "B" and picks[i]:
            u[cols["SPY"]] -= 0.75 * w * len(picks[i]) / P[e, cols["SPY"]]
        enter.setdefault(e, []).append((i, u))
        if x < T:
            leave.setdefault(x, []).append(i)
    t0 = tranche_starts(px.index)[0] + 1
    H, nav, held, out = np.zeros(N), 1.0, {}, []
    for t in range(t0, T):
        if t > t0:
            cash = nav - H @ Pz[t - 1]
            nav += H @ (Pz[t] - Pz[t - 1]) + cash * daily_cash[t]
        old = H.copy()
        for i in leave.get(t, []):
            H -= held.pop(i)
        for i, u in enter.get(t, []):
            held[i] = nav * u
            H += held[i]
        nav -= (np.abs(H - old) * Pz[t] * rate).sum()
        out.append(nav)
    return pd.Series(out, index=px.index[t0:]).pct_change().fillna(0.0)


def tranche_ledger(px, picks, rf):
    """One row per position of every tranche (book A), with the tranche's own return over its hold
    (completed tranches), as variants.py computes a basket: costs per side, empty slots in cash."""
    cbd = pd.offsets.CustomBusinessDay(holidays=HOLIDAYS)
    T, rows = len(px.index), []
    for i in tranche_starts(px.index):
        d, e = px.index[i], px.index[i + 1]
        x_i = i + 1 + bt.HOLD
        x = px.index[x_i] if x_i < T else (px.index[-1] + (x_i - (T - 1)) * cbd)
        done = x_i < T
        r_f = float(rf.loc[e])
        cash = (1 + r_f) ** ((x - e).days / 365) - 1
        slots = []
        for t, sec, g in picks[i]:
            h = sec if np.isfinite(px.at[e, sec]) else "SPY"
            rs = px.at[x, t] / px.at[e, t] - 1 if done else np.nan
            rh = px.at[x, h] / px.at[e, h] - 1 if done else np.nan
            slots.append(rs - rh - 2 * STOCK_COST - 2 * ETF_COST + cash)
            rows.append({"signal": d.date(), "entry": e.date(), "exit": x.date(), "closed": done, "group": g,
                         "sector": sec, "hedge": h, "ticker": t, "entry_px": round(float(px.at[e, t]), 4),
                         "hedge_entry_px": round(float(px.at[e, h]), 4)})
        ret = (np.sum(slots) + (18 - len(slots)) * cash) / 18 if done else np.nan
        for r in rows[len(rows) - len(slots):]:
            r["tranche_ret"] = ret
        if not slots:
            rows.append({"signal": d.date(), "entry": e.date(), "exit": x.date(), "closed": done, "group": "",
                         "sector": "", "hedge": "", "ticker": "", "entry_px": np.nan, "hedge_entry_px": np.nan,
                         "tranche_ret": cash if done else np.nan})
    return pd.DataFrame(rows)


def main():
    px, skew = bt.load()                                  # trimmed to the last skew date
    f = bt.features(px, skew)
    rf = pd.read_csv(os.path.join(bt.DATA, "tbill.csv"), index_col=0, parse_dates=True)["IRX"] / 100
    rf = rf.reindex(px.index).ffill().bfill()
    daily_cash = ((1 + rf) ** (1 / 252) - 1).values
    picks = {i: [(gp[g][0], sec, g) for sec, gp in bt.pick(f, px.index[i]).items() for g in ("G1", "G3") if g in gp]
             for i in tranche_starts(px.index)}
    cols = {c: k for k, c in enumerate(px.columns)}
    P = px.values.astype(float)

    daily = pd.DataFrame({b: run_book(px, P, cols, picks, b, daily_cash) for b in ("A", "B", "C")})
    daily["SPY"] = px["SPY"].pct_change().reindex(daily.index).fillna(0.0)
    daily.to_csv(os.path.join(bt.OUT, "pnl_daily.csv"))
    tranche_ledger(px, picks, rf).to_csv(os.path.join(bt.OUT, "tranches.csv"), index=False)

    m = bt.HOLD // bt.STEP
    names = {"A": f"Longs + short sector ETFs ({m} weekly baskets)", "B": "Longs + short SPY 0.75×",
             "C": "Longs, unhedged", "SPY": "SPY buy & hold"}
    nav = (1 + daily).cumprod()
    monthly = (1 + daily).groupby([daily.index.year, daily.index.month]).prod() - 1
    monthly.index.names = ["year", "month"]
    monthly.to_csv(os.path.join(bt.OUT, "pnl_monthly.csv"))
    yearly = (1 + daily).groupby(daily.index.year).prod() - 1
    dc = pd.Series(daily_cash, index=px.index).reindex(daily.index)
    stats = {}
    for c in daily:
        r = daily[c]
        eq = nav[c]
        dd = eq / eq.cummax() - 1
        yrs = len(r) / 252
        mo = monthly[c]
        stats[c] = {"total": eq.iloc[-1] - 1, "cagr": eq.iloc[-1] ** (1 / yrs) - 1, "vol": r.std() * np.sqrt(252),
                    "sharpe": (r - dc).mean() / r.std() * np.sqrt(252), "maxdd": dd.min(),
                    "maxdd_date": str(dd.idxmin().date()), "pos_months": float((mo > 0).mean()),
                    "best_month": mo.max(), "worst_month": mo.min()}
    out = {"names": names, "asof": str(daily.index[-1].date()), "start": str(daily.index[0].date()),
           "capital": CAPITAL, "hold": bt.HOLD, "step": bt.STEP, "stats": stats,
           "dates": [str(x.date()) for x in nav.index],
           "nav": {c: list(np.round(nav[c].values, 5)) for c in nav},
           "dd": {c: list(np.round((nav[c] / nav[c].cummax() - 1).values, 5)) for c in nav},
           "monthly": {c: {f"{y}-{mo:02d}": round(float(val), 5) for (y, mo), val in monthly[c].items()} for c in monthly},
           "yearly": {c: {str(y): round(float(val), 5) for y, val in yearly[c].items()} for c in yearly}}
    json.dump(out, open(os.path.join(bt.OUT, "pnl.json"), "w"), default=float)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(stats).T.round(3))
    print((yearly * 100).round(1))


if __name__ == "__main__":
    main()
