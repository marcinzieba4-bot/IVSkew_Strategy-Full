"""Build the public site pages for IV Skew Reversal: mean-reversion rule C as unhedged longs, full-basket
sizing (meanrev_nohedge.py), on the point-in-time SPY top 100, through the latest close. The pages describe
the method but not its thresholds.

Outputs (under output/site/, mirroring the site root; same URLs as the earlier Long/Short IV Skew pages):
  Strategies/LongShortIVSkew/index.html          tear sheet: returns, risk, P&L, monthly table
  Strategies/LongShortIVSkew/signals/index.html  article: current model book, MTD, YTD, closed baskets
  desk_entry.json, desk_card.json                feed entry and home-card lines (deploy_site.py)
and output/pnl_rulec.json (daily NAV, stats, monthly and yearly returns of the book and SPY).
Run restore_from_s3.py and pit_refresh.py first.
"""
import json
import os
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import backtest as bt
import meanrev_nohedge as mn
import meanrev_test as mt
import pit_test as pt
import pnl_daily as pdl
from site_ivskew import HERE, OUT, SECTOR_NAMES, risk_stats

NAME = "IV Skew Reversal"
CAP = 5    # no stock gets more than 1/CAP of its basket (meanrev_sizing.py)
SECTORS = {**SECTOR_NAMES, "XLF": "Financials", "XLRE": "Real Estate", "SPY": "Other"}


def model():
    px, skew, u, dcs = pt.load(extend=True)
    cols = {c: k for k, c in enumerate(px.columns)}
    P, dc = px.values.astype(float), dcs.values
    rate = np.array([pdl.ETF_COST if c in pdl.ETFS or c in ("XLF", "XLRE") else pdl.STOCK_COST for c in px.columns])
    start = int(np.searchsorted(px.index, pd.Timestamp(bt.START)))
    sig = list(range(start, len(px.index) - 1, bt.STEP))
    t0 = sig[0] + 1
    f = mt.features(px, skew, bt.HIGH_LB)
    fc = {c: k for k, c in enumerate(f["skew"].columns)}
    L = mt.candidates(px, f, u, sig)
    sec = {(i, t): s for i, t, s, un in zip(L.i, L.ticker, L.sector, L.uni) if un == "spx"}
    pk = {i: [(t, None) for t, _ in v] for i, v in mt.picks(L, mn.UNI, mn.THR, mn.PB, mn.KEY).items()}
    its = mt.items(pk, sig, mn.HOLD, "none", P, cols, f["dd"].values, fc, 10, full=True, cap=CAP)
    meta = [(i, t) for i in sig for t, _ in pk.get(i, ())]
    nav = pd.Series(mt.run(P, its, dc, t0, rate), index=px.index[t0:])
    return px, P, cols, sig, its, meta, sec, nav, dcs


def pnl_json(daily, dcs):
    nav = (1 + daily).cumprod()
    monthly = (1 + daily).groupby([daily.index.year, daily.index.month]).prod() - 1
    yearly = (1 + daily).groupby(daily.index.year).prod() - 1
    stats = {}
    for c in daily:
        r, eq = daily[c], nav[c]
        dd = eq / eq.cummax() - 1
        mo = monthly[c]
        stats[c] = {"total": eq.iloc[-1] - 1, "cagr": eq.iloc[-1] ** (252 / len(r)) - 1, "vol": r.std() * np.sqrt(252),
                    "sharpe": (r - dcs.reindex(r.index)).mean() / r.std() * np.sqrt(252), "maxdd": dd.min(),
                    "maxdd_date": str(dd.idxmin().date()), "pos_months": float((mo > 0).mean()),
                    "best_month": mo.max(), "worst_month": mo.min()}
    return {"names": {"A": NAME, "SPY": "SPY buy & hold"}, "asof": str(daily.index[-1].date()),
            "start": str(daily.index[0].date()), "capital": pdl.CAPITAL, "hold": mn.HOLD, "step": bt.STEP, "stats": stats,
            "dates": [str(x.date()) for x in nav.index],
            "nav": {c: list(np.round(nav[c].values, 5)) for c in nav},
            "dd": {c: list(np.round((nav[c] / nav[c].cummax() - 1).values, 5)) for c in nav},
            "monthly": {c: {f"{y}-{m:02d}": round(float(v), 5) for (y, m), v in monthly[c].items()} for c in monthly},
            "yearly": {c: {str(y): round(float(v), 5) for y, v in yearly[c].items()} for c in yearly}}


def book(px, P, cols, sig, its, meta, sec, nav):
    T = len(px.index)
    last = T - 1
    sp = cols["SPY"]
    agg = defaultdict(lambda: {"usd": 0.0, "val": 0.0, "spy": 0.0, "entries": []})
    hist = defaultdict(list)
    for (e, x, sc, _, w), (i, t) in zip(its, meta):
        usd = nav.loc[px.index[e]] * w
        if e <= last < x:
            a = agg[t]
            a["usd"] += usd
            a["val"] += usd * P[last, sc] / P[e, sc]
            a["spy"] += usd * P[last, sp] / P[e, sp]
            a["entries"].append(e)
            a["sector"] = sec.get((i, t), "SPY")
        elif x <= last:
            hist[(e, x)].append(P[x, sc] / P[e, sc] - 1 - 2 * pdl.STOCK_COST)
    nav_last = nav.iloc[-1]
    rows = [{"ticker": t, "sector": a["sector"], "sector_name": SECTORS.get(a["sector"], "Other"),
             "baskets": len(a["entries"]), "first_entry": str(px.index[min(a["entries"])].date()),
             "last_entry": str(px.index[max(a["entries"])].date()), "weight": float(a["val"] / nav_last),
             "ret": float(a["val"] / a["usd"] - 1), "spy_ret": float(a["spy"] / a["usd"] - 1),
             "rel": float((a["val"] - a["spy"]) / a["usd"])} for t, a in agg.items()]
    open_e = [s + 1 for s in sig[-(mn.HOLD // bt.STEP):]]
    newest, oldest = open_e[-1], open_e[0]
    added = sorted(t for (e, *_), (i, t) in zip(its, meta) if e == newest)
    leaving = sorted(t for (e, *_), (i, t) in zip(its, meta) if e == oldest)
    baskets = len({e for t, a in agg.items() for e in a["entries"]})
    history = [{"entry": str(px.index[e].date()), "exit": str(px.index[x].date()), "n": len(v), "ret": float(np.mean(v)),
                "spy": float(P[x, sp] / P[e, sp] - 1)} for (e, x), v in sorted(hist.items())[-8:]][::-1]
    cbd = pd.offsets.CustomBusinessDay(holidays=pdl.HOLIDAYS)
    next_entry = (px.index[sig[-1]] + (bt.STEP + 1) * cbd).date()
    return rows, px.index[newest], px.index[last], next_entry, added, leaving, baskets, history


def main():
    os.makedirs(os.path.join(OUT, "Strategies", "LongShortIVSkew", "signals"), exist_ok=True)
    px, P, cols, sig, its, meta, sec, nav, dcs = model()
    daily = pd.DataFrame({"A": nav.pct_change().fillna(0.0)})
    daily["SPY"] = px["SPY"].pct_change().reindex(daily.index).fillna(0.0)
    pnl = pnl_json(daily, dcs)
    json.dump(pnl, open(os.path.join(bt.OUT, "pnl_rulec.json"), "w"), default=float)
    cash = dcs.reindex(daily.index)
    risk = {k: risk_stats(daily[k], cash, daily["SPY"]) for k in ("A", "SPY")}

    rows, e, last, next_rebal, added, leaving, n_b, hist = book(px, P, cols, sig, its, meta, sec, nav)
    eq = nav / nav.iloc[0]
    spy = (1 + daily["SPY"]).cumprod()
    y0 = lambda s: s[s.index < f"{last.year}-01-01"].iloc[-1]  # noqa: E731
    m0 = eq[eq.index < f"{last.year}-{last.month:02d}-01"].iloc[-1]
    perf = {"basket": eq.loc[last] / eq.loc[e] - 1, "basket_spy": spy.loc[last] / spy.loc[e] - 1,
            "mtd": eq.loc[last] / m0 - 1, "ytd": eq.loc[last] / y0(eq) - 1, "ytd_spy": spy.loc[last] / y0(spy) - 1,
            "inception": eq.loc[last] - 1, "inception_spy": spy.loc[last] - 1,
            "l12m": eq.loc[last] / eq[eq.index <= last - pd.DateOffset(years=1)].iloc[-1] - 1}
    data = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "asof": str(last.date()),
            "entry_date": str(e.date()), "next_rebalance": str(next_rebal), "baskets": n_b,
            "hold": mn.HOLD, "step": bt.STEP, "added": added, "leaving": leaving,
            "positions": rows, "perf": perf, "history": hist, "risk": risk,
            "inception": pnl["start"], "pnl": pnl}
    blob = json.dumps(data, default=float).replace("NaN", "null").replace("</", "<\\/")
    for tpl, dest in (("site_rulec_tearsheet.html", ("Strategies", "LongShortIVSkew", "index.html")),
                      ("site_rulec_signals.html", ("Strategies", "LongShortIVSkew", "signals", "index.html"))):
        page = open(os.path.join(HERE, tpl)).read().replace("__DATA__", blob)
        open(os.path.join(OUT, *dest), "w").write(page)
    invested = sum(r["weight"] for r in rows)
    text = (f"{len(rows)} longs in {n_b} weekly baskets · {invested:.0%} invested · unhedged" if rows
            else "No open positions · capital in T-bills")
    entry = {"status": "awaiting", "signal": {"text": text, "as_of": f"{last.date()}T21:00:00+00:00"}}
    json.dump(entry, open(os.path.join(OUT, "desk_entry.json"), "w"), indent=1)
    json.dump({"lines": [[f"Month to date · {last.strftime('%b')}", perf["mtd"]], [f"Year to date · {last.year}", perf["ytd"]]]},
              open(os.path.join(OUT, "desk_card.json"), "w"), indent=1)
    st = pnl["stats"]["A"]
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in perf.items()}))
    print(f"backtest {pnl['start']}..{pnl['asof']}: CAGR {st['cagr']:.1%}, Sharpe {st['sharpe']:.2f}, MaxDD {st['maxdd']:.1%}")
    print("book at", last.date(), "| newest basket entered", e.date(), "| next entry", next_rebal, "| positions", len(rows),
          "| added", added, "| leaving next", leaving)
    print(text)


if __name__ == "__main__":
    main()
