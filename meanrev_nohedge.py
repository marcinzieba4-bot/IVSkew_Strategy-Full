"""The mean-reversion rule (meanrev_test.py, candidate C: the 100 largest SPY holdings at the time,
90-day skew >= 5, at least 12% below the 60-day high, deepest pullbacks first, up to 10 names a
week, held 30 trading days) as unhedged longs, next to the hedged book, SPY and random large caps
bought on the same schedule (which shows how much of a long-only return is just the market).

  fixed: 1/10 of each weekly basket per name, the rest in T-bills (as the hedged book)
  full:  each weekly basket's money split over the names found (cash only when none qualify)
Exit variants: none, stop at -10% / -20% on the stock, exit back near the 60-day high + stop -10%.
Writes output/meanrev_nohedge.json.
"""
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

import backtest as bt
import meanrev_test as mt
import pit_test as pt
import pnl_daily as pdl

UNI, THR, PB, KEY, HOLD = "X10s", 5.0, -0.12, "dd", 30
N_RANDOM, FIN = 30, 0.05


def describe(r, rf, spy):
    eq = (1 + r).cumprod()
    s = spy.reindex(r.index).fillna(0)
    ex, sx = r - rf.reindex(r.index), s - rf.reindex(r.index)
    beta = float(np.cov(ex, sx)[0, 1] / sx.var())
    resid = ex - beta * sx
    out = {"CAGR": eq.iloc[-1] ** (252 / len(r)) - 1, "Vol": r.std() * np.sqrt(252),
           "Sharpe": ex.mean() / r.std() * np.sqrt(252), "MaxDD": (eq / eq.cummax() - 1).min(),
           "beta": beta, "alpha vs SPY (yr)": resid.mean() * 252,
           "alpha t-stat": resid.mean() / resid.std() * np.sqrt(len(r)) if resid.std() > 1e-9 else 0.0,
           "corr SPY": float(np.corrcoef(r, s)[0, 1])}
    for lab, part in (("IS", r[r.index < mt.SPLIT]), ("OOS", r[r.index >= mt.SPLIT])):
        out[f"{lab} Sharpe"] = (part - rf.reindex(part.index)).mean() / part.std() * np.sqrt(252)
        out[f"{lab} CAGR"] = (1 + part).prod() ** (252 / len(part)) - 1
    return out


def main():
    rng = np.random.default_rng(9)
    px, skew, u, dcs = pt.load()
    cols = {c: k for k, c in enumerate(px.columns)}
    P, dc = px.values.astype(float), dcs.values
    rate = np.array([pdl.ETF_COST if c in pdl.ETFS or c in ("XLF", "XLRE") else pdl.STOCK_COST for c in px.columns])
    start = int(np.searchsorted(px.index, pd.Timestamp(bt.START)))
    sig = list(range(start, len(px.index) - 1, bt.STEP))
    t0 = sig[0] + 1
    idx = px.index[t0:]
    spy = px["SPY"].pct_change()
    f = mt.features(px, skew, bt.HIGH_LB)
    fc = {c: k for k, c in enumerate(f["skew"].columns)}
    DD = f["dd"].values
    L = mt.candidates(px, f, u, sig)
    hedged = mt.picks(L, UNI, THR, PB, KEY)
    longs = {i: [(t, None) for t, _ in v] for i, v in hedged.items()}

    def series(pk, rule="none", full=False):
        nav = mt.run(P, mt.items(pk, sig, HOLD, rule, P, cols, DD, fc, 10, full=full), dc, t0, rate)
        return pd.Series(nav, index=idx).pct_change().fillna(0.0)

    res, yearly, rets = {}, {}, {}
    books = {"hedged (own sector ETF), fixed 1/10": (hedged, "none", False),
             "unhedged, fixed 1/10": (longs, "none", False),
             "unhedged, full basket": (longs, "none", True),
             "unhedged, full basket, stop -10%": (longs, "stop10", True),
             "unhedged, full basket, stop -20%": (longs, "stop20", True),
             "unhedged, full basket, back at high or stop -10%": (longs, "recover+stop10", True)}
    for name, (pk, rule, full) in books.items():
        r = series(pk, rule, full)
        rets[name] = r
        res[name] = describe(r, dcs, spy)
    spy_r = spy.reindex(idx).fillna(0.0)
    res["SPY buy & hold"] = describe(spy_r, dcs, spy)
    rets["SPY buy & hold"] = spy_r

    # random large caps: same week, same number of names, same sizing (full basket), unhedged
    pool = mt.pool(L, UNI)
    by_i = {i: g.ticker.values for i, g in pool.groupby("i")}
    rnd = {False: [], True: []}
    for _ in range(N_RANDOM):
        rp = defaultdict(list)
        for i, v in longs.items():
            c = by_i.get(i, np.array([]))
            if len(v) and len(c):
                rp[i] = [(t, None) for t in rng.choice(c, size=min(len(v), len(c)), replace=False)]
        for full in (False, True):
            rnd[full].append(describe(series(rp, "none", full), dcs, spy))
    beat = {}
    for full, lab in ((False, "fixed 1/10"), (True, "full basket")):
        d = pd.DataFrame(rnd[full])
        res[f"random top-100 names, same weeks and counts, {lab} (median of {N_RANDOM})"] = d.median().to_dict()
        mine = res[f"unhedged, {lab}"]
        beat[lab] = {k: float((d[k] < mine[k]).mean()) for k in ("CAGR", "Sharpe", "alpha vs SPY (yr)")}

    # rough CFD cost: no interest on the account cash, FIN a year on the long notional (no short to earn a credit)
    cfd = {}
    for lab, full in (("fixed 1/10", False), ("full basket", True)):
        expo = np.zeros(len(px.index))
        for e, x, sc, hc, w in mt.items(longs, sig, HOLD, "none", P, cols, DD, fc, 10, full=full):
            expo[e:min(x, len(expo))] += w
        ex_t = pd.Series(expo, index=px.index).reindex(idx)
        r = rets[f"unhedged, {lab}"]
        for lev in (1, 2, 3):
            rl = lev * (r - (1 - ex_t) * dcs.reindex(idx)) - lev * ex_t * FIN / 252
            eq = (1 + rl).cumprod()
            cfd[f"{lab}, CFD {lev}x"] = {"CAGR": eq.iloc[-1] ** (252 / len(rl)) - 1, "MaxDD": (eq / eq.cummax() - 1).min(),
                                         "avg long exposure x NAV": float(lev * ex_t.mean())}

    for name, r in rets.items():
        yearly[name] = ((1 + r).groupby(r.index.year).prod() - 1).round(4).to_dict()
    expo = np.zeros(len(px.index))
    for e, x, *_ in mt.items(longs, sig, HOLD, "none", P, cols, DD, fc, 10, full=True):
        expo[e:min(x, len(expo))] += 1
    out = pd.DataFrame(res).T
    pd.set_option("display.width", 250)
    print(out.round(3).to_string())
    print(pd.DataFrame(yearly).round(3).to_string())
    print("share of random draws the rule beats:", beat)
    print(pd.DataFrame(cfd).T.round(3).to_string())
    print("weeks with no qualifying name:", round(float(np.mean([len(longs.get(i, ())) == 0 for i in sig])), 3),
          "| avg open positions:", round(float(expo[t0:].mean()), 1))
    json.dump({"asof": str(px.index[-1].date()), "rule": dict(universe=UNI, skew_min=THR, pullback=PB, rank_by=KEY, hold=HOLD),
               "results": out.reset_index().to_dict("records"), "yearly": yearly,
               "share_of_random_beaten": beat, "cfd_rough": cfd, "cfd_financing": FIN,
               "weeks_without_names": float(np.mean([len(longs.get(i, ())) == 0 for i in sig])),
               "avg_open_positions": float(expo[t0:].mean())},
              open(os.path.join(bt.OUT, "meanrev_nohedge.json"), "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
