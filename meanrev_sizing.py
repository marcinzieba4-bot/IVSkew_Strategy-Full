"""Sizing variants for rule C (unhedged longs; meanrev_nohedge.py), on the point-in-time SPY top 100 through
the latest close (pit_test.load(extend=True), as on the site).

Each weekly basket gets 1/6 of capital. With n names found and a cap k, each name gets 1/(6 * max(n, k)):
k=1 is full-basket sizing (the current rule: one name alone takes the whole sixth), k=10 is the fixed 1/10.
"no repeat" skips names already held by an open basket and takes the next qualifying names instead, so a
stock cannot pile up across baskets. Idle cash earns T-bills, or nothing (a broker account that pays no
interest on cash). Writes output/meanrev_sizing.json.
"""
import json
import os

import numpy as np
import pandas as pd

import backtest as bt
import meanrev_nohedge as mn
import meanrev_test as mt
import pit_test as pt
import pnl_daily as pdl

CAPS = (1, 2, 3, 5, 10)


def main():
    px, skew, u, dcs = pt.load(extend=True)
    cols = {c: k for k, c in enumerate(px.columns)}
    P, T = px.values.astype(float), len(px.index)
    rate = np.array([pdl.ETF_COST if c in pdl.ETFS or c in ("XLF", "XLRE") else pdl.STOCK_COST for c in px.columns])
    start = int(np.searchsorted(px.index, pd.Timestamp(bt.START)))
    sig = list(range(start, T - 1, bt.STEP))
    t0 = sig[0] + 1
    idx = px.index[t0:]
    spy = px["SPY"].pct_change()
    f = mt.features(px, skew, bt.HIGH_LB)
    L = mt.candidates(px, f, u, sig)
    c = mt.pool(L, mn.UNI)
    c = c[(c["skew"] >= mn.THR) & (c["dd"] <= mn.PB)].sort_values(["i", "dd"])
    ranked = {i: list(g.ticker) for i, g in c.groupby("i")}
    m = mn.HOLD // bt.STEP

    def baskets(no_repeat):
        out, held = {}, []
        for i in sig:
            held = [(e, ts) for e, ts in held if e + mn.HOLD > i + 1]
            busy = {t for _, ts in held for t in ts} if no_repeat else set()
            pick = [t for t in ranked.get(i, []) if t not in busy][:10]
            out[i] = pick
            held.append((i + 1, pick))
        return out

    def items(bk, k):
        return [(i + 1, i + 1 + mn.HOLD, cols[t], -1, 1 / (m * max(len(v), k))) for i in sig for v in [bk[i]] for t in v]

    def weights(its, nav):
        """Daily share of NAV per stock (positions drift with price), returned as (max name weight, invested)."""
        W = np.zeros((T, P.shape[1]))
        navv = np.full(T, np.nan)
        navv[t0:] = nav
        for e, x, sc, _, w in its:
            end = min(x, T)
            W[e:end, sc] += navv[e] * w * P[e:end, sc] / P[e, sc]
        W = W[t0:] / nav[:, None]
        return W.max(axis=1), W.sum(axis=1)

    res, yearly = {}, {}
    for no_repeat in (False, True):
        bk = baskets(no_repeat)
        for k in CAPS:
            its = items(bk, k)
            for cash_lab, dc in (("T-bills", dcs.values), ("no interest", np.zeros(T))):
                nav = mt.run(P, its, dc, t0, rate)
                r = pd.Series(nav, index=idx).pct_change().fillna(0.0)
                name = f"cap 1/{k} of basket{' (full)' if k == 1 else ' (fixed)' if k == 10 else ''}" \
                       f"{', no repeat' if no_repeat else ''} | cash {cash_lab}"
                s = mn.describe(r, dcs, spy)
                mx, inv = weights(its, nav)
                s.update({"avg invested": float(inv.mean()), "avg largest name": float(mx.mean()),
                          "peak largest name": float(mx.max()), "days a name > 10%": float((mx > 0.10).mean())})
                res[name] = s
                if cash_lab == "T-bills":
                    yearly[name] = ((1 + r).groupby(r.index.year).prod() - 1).round(4).to_dict()
    res["SPY buy & hold"] = mn.describe(spy.reindex(idx).fillna(0.0), dcs, spy)
    out = pd.DataFrame(res).T
    pd.set_option("display.width", 260)
    keep = ["CAGR", "Vol", "Sharpe", "MaxDD", "beta", "alpha vs SPY (yr)", "alpha t-stat", "IS Sharpe", "OOS Sharpe",
            "avg invested", "avg largest name", "peak largest name", "days a name > 10%"]
    print(f"window {idx[0].date()}..{idx[-1].date()}")
    print(out[keep].round(3).to_string())
    print(pd.DataFrame(yearly).T.round(3).to_string())
    json.dump({"window": [str(idx[0].date()), str(idx[-1].date())], "results": out.reset_index().to_dict("records"),
               "yearly": yearly}, open(os.path.join(bt.OUT, "meanrev_sizing.json"), "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
