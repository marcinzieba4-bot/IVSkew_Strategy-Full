"""Bias checks for the traded book (weekly baskets held 6 weeks, longs vs sector ETFs, funded,
same engine and costs as pnl_daily.py).

1. Calendar: the 5 weekly start offsets; fixed entry weekdays (every week on Mon .. Fri);
   the old single 3-week calendar (all 15 offsets) and 3-week weekly tranches, for comparison.
2. Survivorship / free drift: the same schedule and the same number of longs per sector, but the
   stocks drawn at random from the sector's universe (50 draws); and the whole universe equal
   weight vs the sector ETFs. Whatever the random book earns is not skill: it is the drift of
   today's large caps against their ETFs (the universe is today's top-20 holdings).
3. Parameter snooping: LOW_SKEW, HIGH_SKEW and PULLBACK each moved up and down (27 combinations).
4. Period: by year, without 2020, first and second half.
5. Concentration: P&L by ticker and group; the book rerun with the 5 / 10 / 20 biggest contributors
   removed from the universe (the next candidate in the group takes the slot). If the edge were only
   "bought the names that became today's mega caps", it would disappear here.
Writes output/bias_test.json and prints the tables.
"""
import json
import os

import numpy as np
import pandas as pd

import backtest as bt
import pnl_daily as pdl

ETFS = pdl.ETFS


def run(px, P, cols, sig_idx, picks, daily_cash, hold=bt.HOLD, m=bt.HOLD // bt.STEP):
    """Funded long / short-sector-ETF book; picks: {signal index: [(ticker, sector), ...]}."""
    T, N = len(px.index), len(cols)
    rate = np.array([pdl.ETF_COST if c in ETFS else pdl.STOCK_COST for c in cols])
    Pz = np.nan_to_num(P)
    enter, leave = {}, {}
    for i in sig_idx:
        e, x = i + 1, i + 1 + hold
        if e >= T:
            continue
        u = np.zeros(N)
        w = 1 / (18 * m)
        for t, sec in picks[i]:
            u[cols[t]] += w / P[e, cols[t]]
            h = sec if np.isfinite(P[e, cols[sec]]) else "SPY"
            u[cols[h]] -= w / P[e, cols[h]]
        enter.setdefault(e, []).append((i, u))
        if x < T:
            leave.setdefault(x, []).append(i)
    t0 = min(enter)
    H, nav, held, out = np.zeros(N), 1.0, {}, []
    for t in range(t0, T):
        if t > t0:
            nav += H @ (Pz[t] - Pz[t - 1]) + (nav - H @ Pz[t - 1]) * daily_cash[t]
        old = H.copy()
        for i in leave.get(t, []):
            H -= held.pop(i)
        for i, u in enter.get(t, []):
            held[i] = nav * u
            H += held[i]
        nav -= (np.abs(H - old) * Pz[t] * rate).sum()
        out.append(nav)
    return pd.Series(out, index=px.index[t0:]).pct_change().fillna(0.0)


def metrics(r, dc):
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    dd = (eq / eq.cummax() - 1).min()
    return {"CAGR": cagr, "Vol": r.std() * np.sqrt(252), "Sharpe": (r - dc.reindex(r.index)).mean() / r.std() * np.sqrt(252),
            "MaxDD": dd, "Calmar": cagr / -dd}


def random_books(px, f, P, cols, dc, dcv, s0, counts, n, rng, drop=()):
    """n random books: in each basket, as many names per sector as the strategy holds there,
    drawn from the sector's names with valid momentum and skew that day (minus drop)."""
    valid = f["mom"].notna() & f["skew"].notna()
    res = []
    for _ in range(n):
        rp = {}
        for i in s0:
            d, lst = px.index[i], []
            for sec, k in counts[i]:
                pool = [m for m in bt.SECTORS[sec] if m in valid.columns and m not in drop and valid.at[d, m]]
                lst += [(pool[j], sec) for j in rng.choice(len(pool), size=min(k, len(pool)), replace=False)]
            rp[i] = lst
        res.append(metrics(run(px, P, cols, s0, rp, dc), dcv))
    return pd.DataFrame(res)


def concentration(px, f, P, cols, dc, dcv, s0, out, rng):
    T = len(px.index)
    pk = {i: [(gp[g][0], sec, g) for sec, gp in bt.pick(f, px.index[i]).items() for g in ("G1", "G3") if g in gp]
          for i in s0}
    rows = []
    for i in s0:
        e, x = i + 1, i + 1 + bt.HOLD
        if x >= T:
            continue
        for t, sec, g in pk[i]:
            h = sec if np.isfinite(P[e, cols[sec]]) else "SPY"
            rel = P[x, cols[t]] / P[e, cols[t]] - P[x, cols[h]] / P[e, cols[h]]
            rows.append({"ticker": t, "group": g, "sector": sec, "rel": rel / (18 * bt.HOLD // bt.STEP)})
    c = pd.DataFrame(rows)
    by_t = c.groupby("ticker")["rel"].agg(["sum", "count"]).sort_values("sum", ascending=False)
    tot = c["rel"].sum()
    out["contrib_top"] = (by_t.head(15).assign(share=lambda d: d["sum"] / tot))
    out["contrib_group"] = c.groupby("group")["rel"].agg(["sum", "count", "mean"]).assign(share=lambda d: d["sum"] / tot)
    res = {}
    for k in (0, 5, 10, 20):
        drop = list(by_t.index[:k])
        g = {n: v.drop(columns=drop) for n, v in f.items()}
        picks = {i: [(gp[gg][0], sec) for sec, gp in bt.pick(g, px.index[i]).items() for gg in ("G1", "G3") if gg in gp]
                 for i in s0}
        res[f"without top {k}" if k else "all names"] = {**metrics(run(px, P, cols, s0, picks, dc), dcv),
                                                        "dropped": ", ".join(drop)}
    out["concentration"] = pd.DataFrame(res).T

    # the same tests on a universe without hindsight winners, strategy vs random in that universe
    start = px.index[s0[0]]
    winners = []
    for t in f["px"].columns:
        sec = bt.TICKER_SECTOR[t]
        a = px[[t, sec]].loc[start:].dropna()
        if len(a) > 250:
            winners.append((t, (a[t].iloc[-1] / a[t].iloc[0]) / (a[sec].iloc[-1] / a[sec].iloc[0])))
    winners = [t for t, _ in sorted(winners, key=lambda z: -z[1])]
    tests = {"full universe": [], "without 20 biggest 2018-26 winners vs sector": winners[:20],
             "without strategy's top 20 contributors": list(by_t.index[:20])}
    cmp = {}
    for name, drop in tests.items():
        g = {n: v.drop(columns=drop) for n, v in f.items()}
        picks = {i: [(gp[gg][0], sec) for sec, gp in bt.pick(g, px.index[i]).items() for gg in ("G1", "G3") if gg in gp]
                 for i in s0}
        st = metrics(run(px, P, cols, s0, picks, dc), dcv)
        counts = {i: list(pd.Series([sec for _, sec in picks[i]], dtype=object).value_counts().items()) for i in s0}
        rb = random_books(px, f, P, cols, dc, dcv, s0, counts, 20, rng, set(drop))
        cmp[name] = {"strategy CAGR": st["CAGR"], "random CAGR (median of 20)": rb.CAGR.median(),
                     "edge CAGR": st["CAGR"] - rb.CAGR.median(), "strategy Sharpe": st["Sharpe"],
                     "random Sharpe (median)": rb.Sharpe.median(), "random Sharpe (best)": rb.Sharpe.max(),
                     "dropped": ", ".join(drop)}
    out["survivorship_vs_random"] = pd.DataFrame(cmp).T


def main(only=None):
    rng = np.random.default_rng(7)
    px, skew = bt.load()
    f = bt.features(px, skew)
    rf = pd.read_csv(os.path.join(bt.DATA, "tbill.csv"), index_col=0, parse_dates=True)["IRX"] / 100
    rf = rf.reindex(px.index).ffill().bfill()
    dcv = ((1 + rf) ** (1 / 252) - 1)
    dc = dcv.values
    cols = {c: k for k, c in enumerate(px.columns)}
    P = px.values.astype(float)
    T = len(px.index)
    start = int(np.searchsorted(px.index, pd.Timestamp(bt.START)))
    cache = {}

    def picks_at(i):
        if i not in cache:
            cache[i] = [(gp[g][0], sec) for sec, gp in bt.pick(f, px.index[i]).items() for g in ("G1", "G3") if g in gp]
        return cache[i]

    out = {}
    s0 = list(range(start, T - 1, bt.STEP))
    path = os.path.join(bt.OUT, "bias_test.json")
    if only == "concentration":
        concentration(px, f, P, cols, dc, dcv, s0, out, rng)
        show(out)
        old = json.load(open(path))
        old.update(dump(out))
        json.dump(old, open(path, "w"), default=float, indent=1)
        return

    # 1. calendar
    cal = {}
    for k in range(bt.STEP):
        s = list(range(start + k, T - 1, bt.STEP))
        cal[f"6w weekly, offset {k}" + (" (traded)" if k == 0 else "")] = metrics(run(px, P, cols, s, {i: picks_at(i) for i in s}, dc), dcv)
    for wd, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"]):
        s = [i for i in range(start, T - 1) if px.index[i + 1].weekday() == wd]
        cal[f"6w, always enter on {name}"] = metrics(run(px, P, cols, s, {i: picks_at(i) for i in s}, dc), dcv)
    for k in range(bt.STEP):
        s = list(range(start + k, T - 1, bt.STEP))
        cal[f"3w weekly, offset {k}"] = metrics(run(px, P, cols, s, {i: picks_at(i) for i in s}, dc, hold=15, m=3), dcv)
    for k in range(15):
        s = list(range(start + k, T - 1, 15))
        cal[f"3w single, offset {k}" + (" (old site)" if k == 0 else "")] = metrics(
            run(px, P, cols, s, {i: picks_at(i) for i in s}, dc, hold=15, m=1), dcv)
    cal = pd.DataFrame(cal).T
    out["calendar"] = cal

    # 2. survivorship: random stocks, same count per sector, same schedule (offset 0)
    strat = run(px, P, cols, s0, {i: picks_at(i) for i in s0}, dc)
    valid = f["mom"].notna() & f["skew"].notna()
    rand = []
    for draw in range(50):
        rp = {}
        for i in s0:
            d = px.index[i]
            lst = []
            for t, sec in picks_at(i):
                pool = [n for n in bt.SECTORS[sec] if n in px.columns and valid.at[d, n]]
                lst.append((pool[rng.integers(len(pool))], sec))
            rp[i] = lst
        rand.append(metrics(run(px, P, cols, s0, rp, dc), dcv))
    rand = pd.DataFrame(rand)
    rets = px.pct_change()
    ew = pd.concat([rets[[n for n in names if n in px.columns]].mean(axis=1) - rets[sec]
                    for sec, names in bt.SECTORS.items()], axis=1).mean(axis=1).loc[strat.index].fillna(0)
    surv = pd.DataFrame({"strategy (traded)": metrics(strat, dcv),
                         "random picks, median of 50": rand.median(),
                         "random picks, best of 50": rand.max(),
                         "universe EW minus sector ETFs, plus T-bills, no costs": metrics(ew + dcv.reindex(ew.index), dcv)}).T
    surv.loc["strategy percentile vs random (Sharpe)", "Sharpe"] = float((rand.Sharpe < metrics(strat, dcv)["Sharpe"]).mean())
    out["survivorship"] = surv

    # 3. parameter snooping
    base = (bt.LOW_SKEW, bt.HIGH_SKEW, bt.PULLBACK)
    grid = []
    for lo in (3.5, 4.0, 4.5):
        for hi in (4.5, 5.0, 5.5):
            for pb in (-0.06, -0.08, -0.10):
                bt.LOW_SKEW, bt.HIGH_SKEW, bt.PULLBACK = lo, hi, pb
                cache.clear()
                grid.append({"LOW_SKEW": lo, "HIGH_SKEW": hi, "PULLBACK": pb,
                             **metrics(run(px, P, cols, s0, {i: picks_at(i) for i in s0}, dc), dcv)})
    bt.LOW_SKEW, bt.HIGH_SKEW, bt.PULLBACK = base
    out["params"] = pd.DataFrame(grid)

    # 4. period
    yr = (1 + strat).groupby(strat.index.year).prod() - 1
    per = {"all": metrics(strat, dcv), "without 2020": metrics(strat[strat.index.year != 2020], dcv)}
    mid = strat.index[len(strat) // 2]
    per[f"first half (to {mid.date()})"] = metrics(strat[:mid], dcv)
    per["second half"] = metrics(strat[mid:], dcv)
    out["period"] = pd.DataFrame(per).T
    out["years"] = yr

    # 5. concentration
    concentration(px, f, P, cols, dc, dcv, s0, out, rng)
    show(out)
    json.dump(dump(out), open(path, "w"), default=float, indent=1)


def show(out):
    pd.set_option("display.width", 200)
    for k, v in out.items():
        print(f"\n== {k}")
        if isinstance(v, pd.DataFrame):
            v = v.apply(lambda c: c.astype(float).round(3) if c.name != "dropped" else c)
        print(v.round(3).to_string() if not isinstance(v, pd.DataFrame) else v.to_string())


def dump(out):
    return {k: v.reset_index().to_dict("records") if isinstance(v, pd.DataFrame) else v.to_dict() for k, v in out.items()}


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
