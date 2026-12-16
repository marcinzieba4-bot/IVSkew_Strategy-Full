"""The traded book on point-in-time universes (pit_universe.py) instead of today's top-20 lists.

Same rules and engine as the traded book: a basket every 5 trading days held 30 (6 overlapping
baskets), signal at the close of d, entry at the close of d+1, funded (idle cash earns T-bills),
10bp per side on stocks and 2bp on ETFs, exits and entries netted.

  static      today's top-20 holdings of each sector ETF for the whole history (the site's book)
  pit         the 20 largest holdings of each sector ETF at that time, hedged with that ETF
  spx N       the 100 largest SPY holdings at that time; the N lowest-skew momentum names (G1) and the
              N deepest high-skew pullbacks (G3), each long hedged with an equal-dollar short in SPY
  spx static  the same with today's 100 largest SPY holdings for the whole history
Random books (same schedule, same number of names per sector / per basket, same hedge, drawn from the
same universe) show what the universe pays without any signal.

All runs end at the last date of the VolVue archive. Names with no Yahoo prices (19 delisted
companies, listed in the output) cannot be evaluated; their share of the universe is reported.
Writes output/pit_test.json.
"""
import json
import os

import numpy as np
import pandas as pd

import backtest as bt
import pnl_daily as pdl
from universe import SECTORS

HERE = os.path.dirname(os.path.abspath(__file__))
ETFS = pdl.ETFS
M = bt.HOLD // bt.STEP


def load(extend=False):
    """extend=True adds the AlphaQuery skew that pit_refresh.py keeps in output/pit_skew_aq.csv after the
    VolVue archive ends, so the data run to the latest close (the live site); the research scripts use the
    archive alone, so their results do not move."""
    px = pd.read_csv(os.path.join(bt.DATA, "prices.csv"), index_col=0, parse_dates=True).sort_index()
    extra = pd.read_csv(os.path.join(bt.DATA, "pit_prices.csv"), index_col=0, parse_dates=True).sort_index()
    px = px.join(extra[[c for c in extra if c not in px]], how="left")
    px = px[px["SPY"].notna()].ffill()
    sk = pd.read_csv(os.path.join(bt.DATA, "pit_skew.csv"), index_col=0, parse_dates=True)
    v = pd.read_csv(os.path.join(bt.DATA, "volvue_skew90.csv"), parse_dates=["date"])
    stat = v.pivot_table(index="date", columns="ticker", values="iv_skew_90")
    if extend and os.path.exists(os.path.join(bt.OUT, "pit_skew_aq.csv")):
        aq = pd.read_csv(os.path.join(bt.OUT, "pit_skew_aq.csv"), parse_dates=["date"])
        aq = aq[aq.date > sk.index.max()].pivot_table(index="date", columns="ticker", values="iv_skew_90")
        sk = pd.concat([sk, aq.reindex(columns=sk.columns.union(aq.columns))]).sort_index()
    skew = sk.combine_first(stat)
    skew = skew.mask((skew < -10) | (skew > 40))
    px = px.loc[:sk.index.max()]
    skew = skew.reindex(px.index).ffill(limit=3)
    u = pd.read_csv(os.path.join(bt.OUT, "pit_universe.csv"), parse_dates=["date"]).dropna(subset=["ticker"])
    rf = pd.read_csv(os.path.join(bt.DATA, "tbill.csv"), index_col=0, parse_dates=True)["IRX"] / 100
    rf = rf.reindex(px.index).ffill().bfill()
    return px, skew, u, ((1 + rf) ** (1 / 252) - 1)


def features(px, skew):
    tick = [c for c in px if c not in ETFS]
    p = px[tick]
    f = {"skew": skew.reindex(columns=tick), "mom": p / p.shift(bt.MOM_LB) - 1,
         "above_sma": p > p.rolling(bt.SMA_LB).mean(), "dd": p / p.rolling(bt.HIGH_LB).max() - 1}
    f["valid"] = f["skew"].notna() & f["mom"].notna() & p.rolling(bt.HIGH_LB).count().ge(bt.HIGH_LB)
    return f


_SNAPS = {}


def snapshot(u, fund, d):
    """[(rank, ticker)] of a fund's snapshot in force on date d (the first snapshot before it starts);
    d=None gives the last snapshot."""
    if fund not in _SNAPS:
        s = u[u.fund == fund]
        _SNAPS[fund] = [(dt, sorted(zip(g["rank"], g.ticker))) for dt, g in s.groupby("date")]
    snaps = _SNAPS[fund]
    if d is None:
        return snaps[-1][1]
    use = [names for dt, names in snaps if dt <= d]
    return use[-1] if use else snaps[0][1]


def members(u, fund, d, lo=1, hi=20):
    """Tickers ranked lo..hi in the snapshot in force on date d."""
    return [t for r, t in snapshot(u, fund, d) if lo <= r <= hi]


def groups(f, d, names):
    names = [n for n in names if n in f["skew"].columns]
    if not names:
        return [], []
    row = pd.DataFrame({k: f[k].loc[d, names] for k in ("skew", "mom", "above_sma", "dd")})[f["valid"].loc[d, names]]
    low, high = row[row["skew"] <= bt.LOW_SKEW], row[row["skew"] >= bt.HIGH_SKEW]
    g1 = low[(low.mom > 0) & low.above_sma.astype(bool)].sort_values("mom", ascending=False)
    g3 = high[high.dd <= bt.PULLBACK].sort_values("dd")
    return list(g1.index), list(g3.index)


def run(px, P, cols, sig, picks, dc, slots):
    """picks: {signal index: [(ticker, hedge), ...]}; each slot is 1/(slots*M) of NAV."""
    T, N = len(px.index), len(cols)
    rate = np.array([pdl.ETF_COST if c in ETFS else pdl.STOCK_COST for c in cols])
    Pz = np.nan_to_num(P)
    enter, leave = {}, {}
    for i in sig:
        e, x = i + 1, i + 1 + bt.HOLD
        u = np.zeros(N)
        w = 1 / (slots * M)
        for t, h in picks[i]:
            h = h if np.isfinite(P[e, cols[h]]) else "SPY"
            u[cols[t]] += w / P[e, cols[t]]
            u[cols[h]] -= w / P[e, cols[h]]
        enter.setdefault(e, []).append((i, u))
        if x < T:
            leave.setdefault(x, []).append(i)
    t0 = sig[0] + 1
    H, nav, held, out = np.zeros(N), 1.0, {}, []
    for t in range(t0, T):
        if t > t0:
            nav += H @ (Pz[t] - Pz[t - 1]) + (nav - H @ Pz[t - 1]) * dc[t]
        old = H.copy()
        for i in leave.get(t, []):
            H -= held.pop(i)
        for i, u in enter.get(t, []):
            held[i] = nav * u
            H += held[i]
        nav -= (np.abs(H - old) * Pz[t] * rate).sum()
        out.append(nav)
    return pd.Series(out, index=px.index[t0:]).pct_change().fillna(0.0)


def metrics(r, dcs, spy):
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(r)) - 1
    dd = (eq / eq.cummax() - 1).min()
    s = spy.reindex(r.index).fillna(0)
    return {"CAGR": cagr, "Vol": r.std() * np.sqrt(252), "Sharpe": (r - dcs.reindex(r.index)).mean() / r.std() * np.sqrt(252),
            "MaxDD": dd, "Calmar": cagr / -dd, "beta": float(np.cov(r, s)[0, 1] / s.var())}


def main():
    rng = np.random.default_rng(11)
    px, skew, u, dcs = load()
    f = features(px, skew)
    cols = {c: k for k, c in enumerate(px.columns)}
    P, dc = px.values.astype(float), dcs.values
    spy = px["SPY"].pct_change()
    start = int(np.searchsorted(px.index, pd.Timestamp(bt.START)))
    sig = list(range(start, len(px.index) - 1, bt.STEP))
    dates = {i: px.index[i] for i in sig}
    res, yearly, extra = {}, {}, {}

    def record(name, r):
        res[name] = metrics(r, dcs, spy)
        yearly[name] = ((1 + r).groupby(r.index.year).prod() - 1).round(4).to_dict()

    # coverage: share of universe membership-days with no price history (cannot be evaluated)
    cov = {}
    for fund in list(SECTORS) + ["SPY"]:
        tot = miss = 0
        for i in sig:
            names = members(u, fund, dates[i], hi=100 if fund == "SPY" else 20)
            tot += len(names)
            miss += sum(1 for n in names if n not in px.columns or not np.isfinite(P[i, cols[n]]))
        cov[fund] = miss / tot
    extra["unpriced_share"] = cov
    extra["unpriced_names"] = sorted(set(u.ticker) - set(px.columns))

    # sector books: static vs point-in-time
    sector_members = {
        "static": {i: {s: SECTORS[s] for s in SECTORS} for i in sig},
        "pit": {i: {s: members(u, s, dates[i]) for s in SECTORS} for i in sig},
    }
    all_picks = {}
    for name, mem in sector_members.items():
        picks, counts = {}, {}
        for i in sig:
            lst = []
            for s, names in mem[i].items():
                g1, g3 = groups(f, dates[i], names)
                lst += [(g[0], s) for g in (g1, g3) if g]
            picks[i] = lst
            counts[i] = pd.Series([s for _, s in lst], dtype=object).value_counts().to_dict()
        record(f"sector {name}", run(px, P, cols, sig, picks, dc, 18))
        all_picks[name] = picks
        rnd = []
        for _ in range(20):
            rp = {}
            for i in sig:
                lst = []
                for s, k in counts[i].items():
                    pool = [n for n in mem[i][s] if n in f["valid"].columns and f["valid"].at[dates[i], n]]
                    lst += [(pool[j], s) for j in rng.choice(len(pool), size=min(k, len(pool)), replace=False)]
                rp[i] = lst
            rnd.append(metrics(run(px, P, cols, sig, rp, dc, 18), dcs, spy))
        res[f"sector {name} - random (median of 20)"] = pd.DataFrame(rnd).median().to_dict()

    # the point-in-time sector book split by signal group (diagnostic, not a tuned variant)
    G = {i: {s: groups(f, dates[i], members(u, s, dates[i])) for s in SECTORS} for i in sig}
    for lab, k in (("G1 only", 0), ("G3 only", 1)):
        picks = {i: [(G[i][s][k][0], s) for s in SECTORS if G[i][s][k]] for i in sig}
        record(f"sector pit {lab}", run(px, P, cols, sig, picks, dc, 9))

    # where the static (site) book's profit came from: names that were among the sector ETF's 20
    # largest holdings at the time vs names that only got there later
    T = len(px.index)
    rows, keep = [], {}
    for i in sig:
        ranks = {s: {t: r for r, t in snapshot(u, s, dates[i])} for s in SECTORS}
        keep[i] = []
        for t, s in all_picks["static"][i]:
            r = ranks[s].get(t)
            cls = "top 20 at the time" if r and r <= 20 else ("rank 21-40 at the time" if r else "not in the ETF's top 40 at the time")
            if cls == "top 20 at the time":
                keep[i].append((t, s))
            e, x = i + 1, i + 1 + bt.HOLD
            if x < T:
                h = s if np.isfinite(P[e, cols[s]]) else "SPY"
                rows.append((cls, t, P[x, cols[t]] / P[e, cols[t]] - P[x, cols[h]] / P[e, cols[h]]))
    dec = pd.DataFrame(rows, columns=["class", "ticker", "rel"])
    g = dec.groupby("class").rel
    extra["static book by membership at the time"] = pd.DataFrame({
        "share of picks": g.size() / len(dec), "avg 6-week return vs ETF": g.mean(),
        "share of total P&L": g.sum() / dec.rel.sum()}).round(4).to_dict("index")
    extra["static book: biggest contributors that were not top 20 at the time"] = (
        dec[dec["class"] != "top 20 at the time"].groupby("ticker").rel.sum().sort_values().tail(10).round(2)[::-1].to_dict())
    record("sector static, only picks that were top 20 at the time", run(px, P, cols, sig, keep, dc, 18))

    # wider point-in-time universe: the 40 largest holdings of each sector ETF at the time
    last_snap = lambda s, lo, hi: [t for r, t in snapshot(u, s, None) if lo <= r <= hi]

    def wide(g1r, g3r, mem=lambda s, i, lo, hi: members(u, s, dates[i], lo, hi)):
        picks, pools = {}, {}
        for i in sig:
            lst, pl = [], []
            for s in SECTORS:
                for k, r in ((0, g1r), (1, g3r)):
                    if r is None:
                        continue
                    gk = groups(f, dates[i], mem(s, i, *r))[k]
                    if gk:
                        lst.append((gk[0], s))
                        pl.append((s, r))
            picks[i], pools[i] = lst, pl
        return picks, pools

    def random_like(pools, slots, n):
        out = []
        for _ in range(n):
            rp = {}
            for i in sig:
                lst, used = [], set()
                for s, r in pools[i]:
                    pool = [t for t in members(u, s, dates[i], *r)
                            if t in f["valid"].columns and f["valid"].at[dates[i], t] and t not in used]
                    if pool:
                        t = pool[rng.integers(len(pool))]
                        used.add(t)
                        lst.append((t, s))
                rp[i] = lst
            out.append(metrics(run(px, P, cols, sig, rp, dc, slots), dcs, spy))
        return pd.DataFrame(out).median().to_dict()

    WIDE = {"G1 and G3 from top 40": ((1, 40), (1, 40), True),
            "G1 from ranks 21-40, G3 from top 20": ((21, 40), (1, 20), True),
            "G1 from ranks 21-40, G3 from top 40": ((21, 40), (1, 40), True),
            "G1 only, ranks 21-40": ((21, 40), None, True),
            "G1 only, top 40": ((1, 40), None, False)}
    for lab, (g1r, g3r, rnd) in WIDE.items():
        picks, pools = wide(g1r, g3r)
        slots = 18 if g3r else 9
        record(f"sector pit40 {lab}", run(px, P, cols, sig, picks, dc, slots))
        if rnd:
            res[f"sector pit40 {lab} - random (median of 10)"] = random_like(pools, slots, 10)
    picks, _ = wide((21, 40), (1, 20), mem=lambda s, i, lo, hi: last_snap(s, lo, hi))
    record("sector Sep-2026 top 40 for all history: G1 from ranks 21-40, G3 from top 20", run(px, P, cols, sig, picks, dc, 18))

    # SPX top-100 books hedged with SPY
    last = u[u.fund == "SPY"].date.max()
    spx_members = {"pit": {i: members(u, "SPY", dates[i], hi=100) for i in sig},
                   "static": {i: list(u[(u.fund == "SPY") & (u.date == last)].ticker) for i in sig}}
    g_cache = {(k, i): groups(f, dates[i], spx_members[k][i]) for k in spx_members for i in sig}
    for k in ("pit", "static"):
        for n in (2, 3, 5, 9, 15):
            if k == "static" and n not in (5, 9):
                continue
            picks = {i: [(t, "SPY") for t in g_cache[(k, i)][0][:n] + g_cache[(k, i)][1][:n]] for i in sig}
            record(f"spx {k} N={n}", run(px, P, cols, sig, picks, dc, 2 * n))
            extra[f"spx {k} N={n} avg longs per basket"] = float(np.mean([len(v) for v in picks.values()]))
            rnd = []
            for _ in range(10):
                rp = {}
                for i in sig:
                    pool = [t for t in spx_members[k][i] if t in f["valid"].columns and f["valid"].at[dates[i], t]]
                    rp[i] = [(pool[j], "SPY") for j in rng.choice(len(pool), size=min(len(picks[i]), len(pool)), replace=False)]
                rnd.append(metrics(run(px, P, cols, sig, rp, dc, 2 * n), dcs, spy))
            res[f"spx {k} N={n} - random (median of 10)"] = pd.DataFrame(rnd).median().to_dict()

    out = pd.DataFrame(res).T
    pd.set_option("display.width", 200)
    print(out.round(3).to_string())
    print(pd.DataFrame(yearly).round(3).to_string())
    print(json.dumps(extra, indent=1, default=float))
    json.dump({"asof": str(px.index[-1].date()), "results": out.reset_index().to_dict("records"), "yearly": yearly,
               "extra": extra}, open(os.path.join(bt.OUT, "pit_test.json"), "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
