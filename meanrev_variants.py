"""Two variants of mean-reversion rule C (see meanrev_nohedge.py) as unhedged longs:

1. Trend gate: a weekly basket is bought only if SPY closed above its N-day average on the signal day
   (N = 100, with 50 / 150 / 200 as a check). "gate+exit" also sells open names at the next close after
   SPY closes below the average. Random large caps under the same gate show whether the gate helps the
   rule or only cuts market exposure.
2. The dispersion sleeve of DispersionForRetail's DefensiveBook as the hedge (the option book alone at 3.75x,
   no TLT; output/dispersion_sleeve_daily.csv from dispersion_sleeve.py), either as a capital split rebalanced
   monthly, or stacked on top of the full C book (its return over cash added at scale h; needs margin
   for both books in one account).

All rows are on the window both books cover.
Writes output/meanrev_variants.json.
"""
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

import backtest as bt
import meanrev_nohedge as mn
import meanrev_test as mt
import pit_test as pt
import pnl_daily as pdl

SMAS = (50, 100, 150, 200)
EPISODES = (("Q4 2018", "2018-09-20", "2018-12-24"), ("Covid", "2020-02-19", "2020-03-23"),
            ("2022 bear", "2022-01-03", "2022-10-12"), ("2025 tariffs", "2025-02-19", "2025-04-08"))


def blend(parts, weights):
    """Capital split rebalanced at each month start."""
    df = pd.concat(parts, axis=1).fillna(0.0)
    out = []
    for _, g in df.groupby([df.index.year, df.index.month]):
        eq = ((1 + g).cumprod() * weights).sum(axis=1)
        out.append(eq.pct_change().fillna(eq.iloc[0] - 1))
    return pd.concat(out)


def main():
    rng = np.random.default_rng(11)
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
    hedged = mt.picks(L, mn.UNI, mn.THR, mn.PB, mn.KEY)
    longs = {i: [(t, None) for t, _ in v] for i, v in hedged.items()}
    above = {n: (px["SPY"] > px["SPY"].rolling(n).mean()).values for n in SMAS}

    def series(pk, full=True, exit_below=None, rule="none"):
        its = mt.items(pk, sig, mn.HOLD, rule, P, cols, DD, fc, 10, full=full)
        if exit_below is not None:
            ab = above[exit_below]
            moved = []
            for e, x, sc, hc, w in its:
                below = np.flatnonzero(~ab[e + 1:min(x, len(ab))])
                moved.append((e, e + 2 + int(below[0]) if len(below) and e + 2 + below[0] < x else x, sc, hc, w))
            its = moved
        nav = mt.run(P, its, dc, t0, rate)
        return pd.Series(nav, index=idx).pct_change().fillna(0.0)

    def gate(pk, n, keep=True):
        return {i: v for i, v in pk.items() if above[n][i] == keep}

    d = pd.read_csv(os.path.join(bt.OUT, "dispersion_sleeve_daily.csv"), index_col=0, parse_dates=True)
    end = min(idx[-1], d.index[-1])
    win = idx[idx <= end]
    rf = dcs
    defx = d["excess"].reindex(win).fillna(0.0)
    dfn = rf.reindex(win) + defx                     # the sleeve on this project's T-bill cash

    rets = {}
    rets["C unhedged, full basket (always)"] = series(longs)
    rets["C unhedged, fixed 1/10 (always)"] = series(longs, full=False)
    for n in SMAS:
        rets[f"C unhedged full, SPY > SMA{n} gate"] = series(gate(longs, n))
    rets["C unhedged full, only when SPY < SMA100"] = series(gate(longs, 100, False))
    rets["C unhedged full, SPY > SMA100 gate+exit"] = series(gate(longs, 100), exit_below=100)
    rets["C unhedged fixed, SPY > SMA100 gate"] = series(gate(longs, 100), full=False)
    rets["C unhedged full, SMA100 gate, stop -20%"] = series(gate(longs, 100), rule="stop20")
    rets["C hedged (sector ETF), fixed (always)"] = series(hedged, full=False)
    rets = {k: v.reindex(win) for k, v in rets.items()}
    c_full, c_gate = rets["C unhedged, full basket (always)"], rets["C unhedged full, SPY > SMA100 gate"]
    rets["Dispersion sleeve alone (3.75x)"] = dfn
    for wc in (0.7, 0.5, 0.3):
        rets[f"split {wc:.0%} C full / {1 - wc:.0%} dispersion"] = blend([c_full, dfn], [wc, 1 - wc])
    rets["split 50% C fixed / 50% dispersion"] = blend([rets["C unhedged, fixed 1/10 (always)"], dfn], [0.5, 0.5])
    for h in (0.5, 1.0):
        rets[f"C full + dispersion stacked at {h * 3.75:.2f}x"] = c_full + h * defx
    rets["SPY buy & hold"] = spy.reindex(win).fillna(0.0)

    res = {k: mn.describe(v, rf, spy) for k, v in rets.items()}

    # random names from the same top 100, same weeks and counts, with and without the SMA100 gate
    by_i = {i: g.ticker.values for i, g in mt.pool(L, mn.UNI).groupby("i")}
    rnd = {"always": [], "gated": [], "only below SMA100": [], "50% / 50% dispersion sleeve": []}
    for _ in range(mn.N_RANDOM):
        rp = defaultdict(list)
        for i, v in longs.items():
            c = by_i.get(i, np.array([]))
            if len(v) and len(c):
                rp[i] = [(t, None) for t in rng.choice(c, size=min(len(v), len(c)), replace=False)]
        r_rnd = series(rp).reindex(win)
        rnd["always"].append(mn.describe(r_rnd, rf, spy))
        rnd["50% / 50% dispersion sleeve"].append(mn.describe(blend([r_rnd, dfn], [0.5, 0.5]), rf, spy))
        rnd["gated"].append(mn.describe(series(gate(rp, 100)).reindex(win), rf, spy))
        rnd["only below SMA100"].append(mn.describe(series(gate(rp, 100, False)).reindex(win), rf, spy))
    for lab, rows in rnd.items():
        res[f"random top-100, full, {lab} (median of {mn.N_RANDOM})"] = pd.DataFrame(rows).median().to_dict()

    yearly = {k: ((1 + v).groupby(v.index.year).prod() - 1).round(4).to_dict() for k, v in rets.items()}
    episodes = {}
    for name, a, b in EPISODES:
        episodes[name] = {k: float((1 + v.loc[a:b]).prod() - 1) for k, v in rets.items()}
    corr = {"daily": float(np.corrcoef(c_full, dfn)[0, 1]),
            "monthly": float(np.corrcoef((1 + c_full).resample("ME").prod() - 1, (1 + dfn).resample("ME").prod() - 1)[0, 1])}
    weeks = {f"SMA{n}": float(np.mean([above[n][i] for i in sig if longs.get(i)])) for n in SMAS}

    out = pd.DataFrame(res).T
    pd.set_option("display.width", 260)
    keep = ["CAGR", "Vol", "Sharpe", "MaxDD", "beta", "alpha vs SPY (yr)", "alpha t-stat", "IS Sharpe", "OOS Sharpe"]
    print(f"window {win[0].date()}..{win[-1].date()}")
    print(out[keep].round(3).to_string())
    print(pd.DataFrame(episodes).round(3).to_string())
    print(pd.DataFrame(yearly).T.round(3).to_string())
    print("corr C full vs dispersion sleeve:", {k: round(v, 2) for k, v in corr.items()},
          "| share of weeks with names that pass the gate:", {k: round(v, 2) for k, v in weeks.items()})
    json.dump({"window": [str(win[0].date()), str(win[-1].date())], "results": out.reset_index().to_dict("records"),
               "yearly": yearly, "episodes": episodes, "corr_c_dispersion": corr, "weeks_passing_gate": weeks},
              open(os.path.join(bt.OUT, "meanrev_variants.json"), "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
